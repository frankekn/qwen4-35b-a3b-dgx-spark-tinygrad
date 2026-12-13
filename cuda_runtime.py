"""Standalone upstream-TinyGrad CUDA compilation helpers and single-cuGraphLaunch runners.

Provides CUDA Graph capture and execution runners for prefill, B=1 decode, compact multi-way batch,
Batched MTP, and DFlash2 verification using standard upstream tinygrad APIs only.
"""

from __future__ import annotations

import ctypes
import functools
import inspect
import os
import shutil
import time

import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import prod
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.runtime.autogen import nvrtc
from tinygrad.runtime.support.compiler_cuda import NVRTCCompiler, nvrtc_check
from tinygrad.uop.ops import Ops


@functools.cache
def _cuda_target_cached(device: str | tuple[str, ...] | None) -> str | None:
  if not isinstance(device, str) or device.split(":")[0] != "CUDA":
    return None
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    return dev.arch if isinstance(dev.renderer, CUDARenderer) else None


def _as_contig(x: Tensor, dt: DType | None = None) -> Tensor:
  """Zero-copy view for already-contiguous BUFFER/AFTER/PARAM/ALLOC tensors to avoid redundant copy kernels."""
  if dt is not None and x.dtype != dt:
    x = x.cast(dt)
  u = x.uop
  while u.op is Ops.RESHAPE:
    u = u.src[0]
  if u.op in (Ops.BUFFER, Ops.AFTER, Ops.PARAM, Ops.ALLOC):
    if all(isinstance(d, int) for d in u.shape) and all(isinstance(d, int) for d in x.shape):
      if int(prod(u.shape)) == int(prod(x.shape)):
        return x
  return x.contiguous()


@functools.cache
def _compile_cuda(device: str, name: str, src: str) -> bytes:
  with Context(ALLOW_DEVICE_USAGE=1):
    return Device[device].renderer.compiler.compile_cached(src)


def _supports_hw_fp4(device: str) -> bool:
  t = _cuda_target_cached(device)
  return t is not None and t.startswith(("sm_100", "sm_120", "sm_121"))


def _supports_sm12x_block_scaled_mma(device: str) -> bool:
  """Return True only on SM12x (sm_120/sm_121) targets that support warp-level mma.sync...block_scale."""
  t = _cuda_target_cached(device)
  return t is not None and t.startswith(("sm_120", "sm_121"))


@functools.cache
def _cuda_arch_a_compiler_cached(device: str, arch_override: str):
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    raw = (arch_override or str(dev.arch)).strip()
    arch_a = f"{raw.rstrip('af')}a"
    c = dev.renderer.compiler
    c_cls = type(c)
    params = inspect.signature(c_cls.__init__).parameters
    kwargs: dict[str, object] = {}
    if "ptx" in params and hasattr(c, "ptx"):
      kwargs["ptx"] = c.ptx
    if "cache_key" in params:
      if hasattr(c, "cache_key"):
        kwargs["cache_key"] = c.cache_key
      elif hasattr(dev.renderer, "target") and hasattr(dev.renderer.target, "device"):
        kwargs["cache_key"] = str(dev.renderer.target.device).lower()
      else:
        kwargs["cache_key"] = device.split(":")[0].lower()
      # The same source can select different pragmas under different NVRTC versions.
      if isinstance(c, NVRTCCompiler):
        major, minor = ctypes.c_int(), ctypes.c_int()
        nvrtc_check(nvrtc.nvrtcVersion(major, minor))
        kwargs["cache_key"] = f"{kwargs['cache_key']}_nvrtc_{major.value}_{minor.value}"
    if "extra_options" in params and hasattr(c, "extra_options"):
      kwargs["extra_options"] = list(c.extra_options)
    return c_cls(arch_a, **kwargs)


def _cuda_arch_a_compiler(device: str):
  override = os.environ.get("QWEN4_NVCC_ARCH", "").strip()
  return _cuda_arch_a_compiler_cached(device, override)


def validate_cuda_runtime_env(device: str) -> None:
  """Verify DEV=CUDA with CUDARenderer and check clang availability when HCQ_RUNTIME_DEV uses CLANG."""
  if not isinstance(device, str) or device.split(":")[0] != "CUDA":
    raise RuntimeError(
      f"Unsupported device {device!r}: custom CUDA C kernels and CUDA Graph runners require DEV=CUDA "
      "(DEV=NV and non-CUDA backends are not supported)."
    )
  with Context(ALLOW_DEVICE_USAGE=1):
    renderer = Device[device].renderer
  if not isinstance(renderer, CUDARenderer):
    raise RuntimeError(
      f"Unsupported CUDA renderer {type(renderer).__name__} on {device!r}: "
      "requires CUDARenderer (use DEV=CUDA, not CUDA:PTX or DEV=NV)."
    )
  hcq_dev = os.environ.get("HCQ_RUNTIME_DEV", "")
  if "CLANG" in hcq_dev.upper() and shutil.which("clang") is None:
    raise RuntimeError(
      f"HCQ_RUNTIME_DEV={hcq_dev!r} requests CLANG, but 'clang' was not found in PATH."
    )


@functools.cache
def _compile_cuda_fp4(device: str, name: str, src: str) -> bytes:
  if _supports_hw_fp4(device):
    with Context(ALLOW_DEVICE_USAGE=1):
      return _cuda_arch_a_compiler(device).compile_cached(src)
  return _compile_cuda(device, name, src)


_HW_FP4_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ float2 hw_fp4x2_to_f2(unsigned int byte_val) {
  unsigned int h2_bits;
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2_bits) : "h"((unsigned short)byte_val));
  return __half22float2(*reinterpret_cast<__half2*>(&h2_bits));
}
"""


def _capture_strip_and_instantiate(dev, stream, launch_cb) -> tuple[object, int, int]:
  """Capture a CUDA Graph on stream, preserve/restore timeline state, strip BATCH_MEM_OP/EMPTY nodes, and rewire dependencies."""
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check

  dev.synchronize()
  check(cuda.cuCtxSetCurrent(dev.context))
  has_tl = hasattr(dev, "timeline")
  saved_tl = b""
  tl_view = None
  if has_tl:
    tl_view = dev.timeline.host.view(fmt="B")
    saved_tl = bytes(tl_view[:16])

  graph = cuda.CUgraph()
  gexec = cuda.CUgraphExec()
  capturing = False
  try:
    check(cuda.cuStreamBeginCapture_v2(stream, cuda.CU_STREAM_CAPTURE_MODE_RELAXED))
    capturing = True
    with Context(DEBUG=0, PROFILE=0):
      launch_cb()
    capturing = False
    check(cuda.cuStreamEndCapture(stream, ctypes.byref(graph)))
  except BaseException:
    if capturing:
      tmp_graph = cuda.CUgraph()
      try:
        cuda.cuStreamEndCapture(stream, ctypes.byref(tmp_graph))
      except Exception:
        pass
      if bool(tmp_graph):
        try:
          cuda.cuGraphDestroy(tmp_graph)
        except Exception:
          pass
    elif bool(graph):
      try:
        cuda.cuGraphDestroy(graph)
      except Exception:
        pass
    raise
  finally:
    if has_tl and tl_view is not None and saved_tl:
      tl_view[:len(saved_tl)] = saved_tl

  def _node_ptr(node) -> int:
    val = ctypes.cast(node, ctypes.c_void_p).value
    return int(val) if val is not None else 0

  get_deps_fn = cuda.cuGraphNodeGetDependencies
  get_deps_4 = len(getattr(get_deps_fn, "argtypes", ()) or ()) >= 4

  def _get_deps(node, arr, count_ref) -> None:
    if get_deps_4:
      check(get_deps_fn(node, arr, None, count_ref))
    else:
      check(get_deps_fn(node, arr, count_ref))

  get_dnts_fn = cuda.cuGraphNodeGetDependentNodes
  get_dnts_4 = len(getattr(get_dnts_fn, "argtypes", ()) or ()) >= 4

  def _get_dependents(node, arr, count_ref) -> None:
    if get_dnts_4:
      check(get_dnts_fn(node, arr, None, count_ref))
    else:
      check(get_dnts_fn(node, arr, count_ref))

  add_deps_fn = cuda.cuGraphAddDependencies
  add_deps_5 = len(getattr(add_deps_fn, "argtypes", ()) or ()) >= 5

  def _add_deps(from_arr, to_arr, count: int) -> None:
    if add_deps_5:
      check(add_deps_fn(graph, from_arr, to_arr, None, count))
    else:
      check(add_deps_fn(graph, from_arr, to_arr, count))

  try:
    num = ctypes.c_size_t(0)
    check(cuda.cuGraphGetNodes(graph, None, ctypes.byref(num)))
    nodes = (cuda.CUgraphNode * num.value)()
    check(cuda.cuGraphGetNodes(graph, nodes, ctypes.byref(num)))
    keep_types = (cuda.CU_GRAPH_NODE_TYPE_KERNEL, cuda.CU_GRAPH_NODE_TYPE_MEMCPY, cuda.CU_GRAPH_NODE_TYPE_MEMSET)
    strip_types_list = [cuda.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP]
    if hasattr(cuda, "CU_GRAPH_NODE_TYPE_EMPTY"):
      strip_types_list.append(cuda.CU_GRAPH_NODE_TYPE_EMPTY)
    strip_types = tuple(strip_types_list)

    kept = 0
    strip_nodes = []
    for i in range(num.value):
      node = nodes[i]
      nt = cuda.CUgraphNodeType()
      check(cuda.cuGraphNodeGetType(node, ctypes.byref(nt)))
      if nt.value in keep_types:
        kept += 1
      elif nt.value in strip_types:
        strip_nodes.append(node)
      else:
        raise RuntimeError(
          f"Unexpected CUDA graph node type {nt.value} during capture; "
          "refusing to silently strip non-BATCH_MEM_OP/EMPTY node"
        )

    stripped = len(strip_nodes)
    if strip_nodes:
      seen_edges: set[tuple[int, int]] = set()
      for i in range(num.value):
        src_node = nodes[i]
        src_ptr = _node_ptr(src_node)
        n_dep = ctypes.c_size_t(0)
        _get_dependents(src_node, None, ctypes.byref(n_dep))
        if n_dep.value > 0:
          dep_arr = (cuda.CUgraphNode * n_dep.value)()
          _get_dependents(src_node, dep_arr, ctypes.byref(n_dep))
          for j in range(n_dep.value):
            seen_edges.add((src_ptr, _node_ptr(dep_arr[j])))

      for sn in strip_nodes:
        n_in, n_out = ctypes.c_size_t(0), ctypes.c_size_t(0)
        _get_deps(sn, None, ctypes.byref(n_in))
        _get_dependents(sn, None, ctypes.byref(n_out))
        if n_in.value > 0 and n_out.value > 0:
          in_arr = (cuda.CUgraphNode * n_in.value)()
          out_arr = (cuda.CUgraphNode * n_out.value)()
          _get_deps(sn, in_arr, ctypes.byref(n_in))
          _get_dependents(sn, out_arr, ctypes.byref(n_out))
          new_pairs = []
          for a in range(n_in.value):
            p_node = in_arr[a]
            p_ptr = _node_ptr(p_node)
            for b in range(n_out.value):
              c_node = out_arr[b]
              c_ptr = _node_ptr(c_node)
              if p_ptr == c_ptr:
                continue
              edge = (p_ptr, c_ptr)
              if edge not in seen_edges:
                seen_edges.add(edge)
                new_pairs.append((p_node, c_node))
          if new_pairs:
            pairs_from = (cuda.CUgraphNode * len(new_pairs))()
            pairs_to = (cuda.CUgraphNode * len(new_pairs))()
            for p_idx, (p_node, c_node) in enumerate(new_pairs):
              pairs_from[p_idx] = p_node
              pairs_to[p_idx] = c_node
            _add_deps(pairs_from, pairs_to, len(new_pairs))
        check(cuda.cuGraphDestroyNode(sn))

    if hasattr(cuda, "cuGraphInstantiateWithFlags"):
      check(cuda.cuGraphInstantiateWithFlags(ctypes.byref(gexec), graph, 0))
    else:
      check(cuda.cuGraphInstantiate_v2(ctypes.byref(gexec), graph, None, None, 0))
  finally:
    if bool(graph):
      try:
        cuda.cuGraphDestroy(graph)
      except Exception:
        pass

  return gexec, kept, stripped


def _alloc_pinned_np(dev, shape: tuple[int, ...], dtype) -> tuple[np.ndarray, ctypes.c_void_p]:
  """Allocate a page-locked host buffer via cuMemHostAlloc wrapped as a NumPy view for true async H2D/D2H transfers."""
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check

  dt = np.dtype(dtype)
  count = int(prod(shape))
  nbytes = max(count * dt.itemsize, 16)
  check(cuda.cuCtxSetCurrent(dev.context))
  ptr = ctypes.c_void_p()
  check(cuda.cuMemHostAlloc(ctypes.byref(ptr), nbytes, 0))
  buf = (ctypes.c_uint8 * nbytes).from_address(ptr.value)
  arr = np.frombuffer(buf, dtype=dt, count=count).reshape(shape)
  arr.fill(0)
  return arr, ptr


def _sync_stream_safe(dev, stream) -> None:
  """Synchronize stream before destroying graphs/events or freeing pinned memory, safely guarded for teardown."""
  if dev is None or stream is None:
    return
  try:
    from tinygrad.runtime.autogen import cuda
    cuda.cuCtxSetCurrent(dev.context)
    cuda.cuStreamSynchronize(stream)
  except Exception:
    pass


def _free_pinned_ptr(dev, ptr: ctypes.c_void_p | None) -> None:
  if dev is None or ptr is None:
    return
  try:
    val = ptr.value
  except Exception:
    return
  if not val:
    return
  try:
    from tinygrad.runtime.autogen import cuda
    cuda.cuCtxSetCurrent(dev.context)
    cuda.cuMemFreeHost(ptr)
  except Exception:
    pass
  try:
    ptr.value = 0
  except Exception:
    pass


class Qwen4DecodeGraphRunner:
  """Capture a static B=1 T=1 TinyJit decode step as a single or dual-stage overlapped CUDA Graph (Layer 0 overlapped with NVMe PLE)."""

  def __init__(self, device: str, hidden_size: int, vocab_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, top_k_out: int = 64,
               ple_n_prev: int = 0):
    self.device = device
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.top_k_out = int(top_k_out)
    self.ple_n_prev = int(ple_n_prev)
    self.dev = None
    self.stream = None
    self.emb_buf = None
    self.mid_hx_buf = None
    self.ple_raw_buf = None
    self.tok_buf = None
    self.ple_prev_buf = None
    self.pos_buf = None
    self.logits_buf = None
    self.out_tok_buf = None
    self.top_vals_buf = None
    self.top_idx_buf = None
    self._h_emb = None
    self._h_ple = None
    self._h_tok = None
    self._h_ple_prev = None
    self._h_pos = None
    self._h_out = None
    self._h_topv = None
    self._h_topi = None
    self._p_emb = None
    self._p_ple = None
    self._p_tok = None
    self._p_ple_prev = None
    self._p_pos = None
    self._p_out = None
    self._p_topv = None
    self._p_topi = None
    self.gexec = None
    self.gexec_pre = None
    self.gexec_post = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.warmup_calls_overlapped = 0
    self.num_graph_nodes = 0
    self.num_graph_nodes_pre = 0
    self.num_graph_nodes_post = 0
    self.num_stripped_nodes = 0

    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]

      ple_rows = max(self.num_ple_heads, 1)
      self.emb_buf = Tensor.zeros((1, 1, self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.mid_hx_buf = Tensor.zeros((1, 1, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
      self.pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
      self.logits_buf = Tensor.zeros((1, self.vocab_size), dtype=dtypes.float32, device=device).realize()
      self.out_tok_buf = Tensor.zeros((1,), dtype=dtypes.int32, device=device).realize()
      self.top_vals_buf = Tensor.zeros((1, self.top_k_out), dtype=dtypes.float32, device=device).realize()
      self.top_idx_buf = Tensor.zeros((1, self.top_k_out), dtype=dtypes.int32, device=device).realize()

      self._h_emb, self._p_emb = _alloc_pinned_np(self.dev, (1, 1, self.hidden_size), np.float32)
      self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
      self._h_pos, self._p_pos = _alloc_pinned_np(self.dev, (4,), np.int32)
      self._h_out, self._p_out = _alloc_pinned_np(self.dev, (1,), np.int32)
      self._h_topv, self._p_topv = _alloc_pinned_np(self.dev, (1, self.top_k_out), np.float32)
      self._h_topi, self._p_topi = _alloc_pinned_np(self.dev, (1, self.top_k_out), np.int32)
      if self.ple_n_prev > 0:
        self.tok_buf = Tensor.zeros((1, 1), dtype=dtypes.int32, device=device).realize()
        self.ple_prev_buf = Tensor.zeros((1, self.ple_n_prev), dtype=dtypes.int64, device=device).realize()
        self._h_tok, self._p_tok = _alloc_pinned_np(self.dev, (1, 1), np.int32)
        self._h_ple_prev, self._p_ple_prev = _alloc_pinned_np(self.dev, (1, self.ple_n_prev), np.int64)
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return (self.gexec is not None) or (self.gexec_pre is not None and self.gexec_post is not None)

  def _upload_emb_pos(self, emb_f32_np: np.ndarray, seq_pos: int, slot_id: int = 0) -> None:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    check(cuda.cuCtxSetCurrent(self.dev.context))
    np.copyto(self._h_emb, emb_f32_np.reshape(1, 1, self.hidden_size))
    check(cuda.cuMemcpyHtoDAsync_v2(self.emb_buf.uop.buffer._buf, self._h_emb.ctypes.data, self._h_emb.nbytes, self.stream))
    self._h_pos[0] = int(seq_pos)
    self._h_pos[1] = 1
    self._h_pos[2] = int(slot_id)
    self._h_pos[3] = 0
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, self._h_pos.ctypes.data, 16, self.stream))

  def _upload_ple(self, ple_raw_u8_np: np.ndarray | None) -> None:
    if ple_raw_u8_np is None or self.num_ple_heads <= 0:
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    np.copyto(self._h_ple, ple_raw_u8_np.reshape(self.num_ple_heads, self.ple_row_bytes))
    check(cuda.cuMemcpyHtoDAsync_v2(self.ple_raw_buf.uop.buffer._buf, self._h_ple.ctypes.data, self._h_ple.nbytes, self.stream))

  def step(self, jit_fn, emb_f32_np: np.ndarray, ple_raw_u8_np: np.ndarray | None,
           seq_pos: int, return_logits: bool = False, slot_id: int = 0) -> tuple[int, np.ndarray | None]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, seq_pos, slot_id=slot_id)
    self._upload_ple(ple_raw_u8_np)
    if self.gexec is None:
      if self.warmup_calls < 2:
        jit_fn(self.emb_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec, self.num_graph_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_fn(self.emb_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf),
        )
        self._captured_jits.append(jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    tok_id = int(self._h_topi[0, 0])
    if return_logits:
      return tok_id, self.logits_buf.numpy()
    return tok_id, None

  def step_resident(
    self, jit_fn, emb_f32_np: np.ndarray, tok_id: int, ple_prev_np: np.ndarray,
    seq_pos: int, return_logits: bool = False, slot_id: int = 0,
  ) -> tuple[int, np.ndarray | None]:
    """Single-graph decode step using GPU-resident PLE table gather (no mid-step CPU PLE sync)."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert self.ple_n_prev > 0 and self.tok_buf is not None and self.ple_prev_buf is not None
    assert self._h_tok is not None and self._h_ple_prev is not None
    self._upload_emb_pos(emb_f32_np, seq_pos, slot_id=slot_id)
    self._h_tok[0, 0] = int(tok_id)
    self._h_ple_prev[:] = ple_prev_np.reshape(1, self.ple_n_prev)
    check(cuda.cuMemcpyHtoDAsync_v2(self.tok_buf.uop.buffer._buf, self._h_tok.ctypes.data, 4, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(
      self.ple_prev_buf.uop.buffer._buf, self._h_ple_prev.ctypes.data, self._h_ple_prev.nbytes, self.stream,
    ))
    args = (
      self.emb_buf, self.tok_buf, self.ple_prev_buf, self.pos_buf,
      self.logits_buf, self.top_vals_buf, self.top_idx_buf,
    )
    if self.gexec is None:
      if self.warmup_calls < 2:
        jit_fn(*args)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec, self.num_graph_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: jit_fn(*args),
        )
        self._captured_jits.append(jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    out_tok = int(self._h_topi[0, 0])
    if return_logits:
      return out_tok, self.logits_buf.numpy()
    return out_tok, None

  def read_topk(self) -> tuple[np.ndarray, np.ndarray]:
    """Return latest GPU-extracted sorted top-K (vals [K], idx [K]) without extra GPU sync."""
    return self._h_topv[0].copy(), self._h_topi[0].copy()

  def read_logits(self) -> np.ndarray:
    """Copy full [1, vocab_size] decode logits lazily when top-K certification falls back."""
    return self.logits_buf.numpy()

  def step_overlapped(self, jit_pre, jit_post, emb_f32_np: np.ndarray, ple_fetch_cb,
                      seq_pos: int, return_logits: bool = False, slot_id: int = 0) -> tuple[int, np.ndarray | None, float, float]:
    """Dual-stage overlapped decode: launch Graph A (Layer 0) and flush doorbell, run io_uring NVMe PLE on CPU in parallel, then launch Graph B."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, seq_pos, slot_id=slot_id)
    if self.gexec_pre is None or self.gexec_post is None:
      if self.warmup_calls_overlapped < 2:
        jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls_overlapped += 1
      else:
        self.gexec_pre, n_pre, s_pre = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf),
        )
        self._captured_jits.append(jit_pre)
        check(cuda.cuGraphLaunch(self.gexec_pre, self.stream))
        cuda.cuStreamQuery(self.stream)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        self.gexec_post, n_post, s_post = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf),
        )
        self._captured_jits.append(jit_post)
        self.num_graph_nodes_pre = n_pre
        self.num_graph_nodes_post = n_post
        self.num_graph_nodes = n_pre + n_post
        self.num_stripped_nodes = s_pre + s_post
        check(cuda.cuGraphLaunch(self.gexec_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_pre, self.stream))
      cuda.cuStreamQuery(self.stream)
      t_p0 = time.perf_counter()
      ple_raw_np = ple_fetch_cb()
      t_p1 = time.perf_counter()
      self._upload_ple(ple_raw_np)
      check(cuda.cuGraphLaunch(self.gexec_post, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t_end = time.perf_counter()
    tok_id = int(self._h_topi[0, 0])
    if return_logits:
      return tok_id, self.logits_buf.numpy(), (t_p1 - t_p0), (t_end - t_p1)
    return tok_id, None, (t_p1 - t_p0), (t_end - t_p1)

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    from tinygrad.runtime.autogen import cuda
    for attr in ("gexec", "gexec_pre", "gexec_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          cuda.cuCtxSetCurrent(self.dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()
    self._h_emb = None
    self._h_ple = None
    self._h_tok = None
    self._h_ple_prev = None
    self._h_pos = None
    self._h_out = None
    self._h_topv = None
    self._h_topi = None
    dev = getattr(self, "dev", None)
    for attr in ("_p_emb", "_p_ple", "_p_tok", "_p_ple_prev", "_p_pos", "_p_out", "_p_topv", "_p_topi"):
      _free_pinned_ptr(dev, getattr(self, attr, None))
      setattr(self, attr, None)

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


class Qwen4PrefillGraphRunner:
  """Capture a static B=1 T=T_CHUNK TinyJit prefill chunk as a single CUDA Graph with a dual-slot pinned async pipeline."""

  def __init__(self, device: str, t_chunk: int, hidden_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, save_chunk_hx: bool = False,
               num_dflash2_taps: int = 0, ple_n_prev: int = 0):
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self.device = device
    self.t_chunk = int(t_chunk)
    self.hidden_size = int(hidden_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.save_chunk_hx = bool(save_chunk_hx)
    self.num_dflash2_taps = int(num_dflash2_taps)
    self.ple_n_prev = int(ple_n_prev)
    self.dev = None
    self.stream = None
    self.emb_buf = None
    self.ple_raw_buf = None
    self.toks_buf = None
    self.ple_prev_buf = None
    self.pos_buf = None
    self.last_hx_buf = None
    self.chunk_hx_buf = None
    self.chunk_taps_bf16_buf = None
    self._h_emb: list[np.ndarray] = []
    self._p_emb: list[ctypes.c_void_p | None] = []
    self._h_ple: list[np.ndarray] = []
    self._p_ple: list[ctypes.c_void_p | None] = []
    self._h_toks: list[np.ndarray] = []
    self._p_toks: list[ctypes.c_void_p | None] = []
    self._h_ple_prev: list[np.ndarray] = []
    self._p_ple_prev: list[ctypes.c_void_p | None] = []
    self._h_pos: list[np.ndarray] = []
    self._p_pos: list[ctypes.c_void_p | None] = []
    self._slot_has_ple: list[bool] = [False, False]
    self._slot_resident: list[bool] = [False, False]
    self._slot_n_valid: list[int] = [0, 0]
    self._slot_in_use: list[bool] = [False, False]
    self._slot_events: list[object] = []
    self._in_flight = False
    self.gexec = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.num_graph_nodes = 0
    self.num_stripped_nodes = 0

    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]

      ple_rows = self.t_chunk * max(self.num_ple_heads, 1)
      self.emb_buf = Tensor.zeros((1, self.t_chunk, self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
      if self.ple_n_prev > 0:
        self.toks_buf = Tensor.zeros((1, self.t_chunk), dtype=dtypes.int32, device=device).realize()
        self.ple_prev_buf = Tensor.zeros((1, self.ple_n_prev), dtype=dtypes.int64, device=device).realize()
      self.pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
      self.last_hx_buf = Tensor.zeros((1, 1, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.chunk_hx_buf = (
        Tensor.zeros((1, self.t_chunk, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
        if self.save_chunk_hx else None
      )
      self.chunk_taps_bf16_buf = (
        Tensor.zeros((1, self.t_chunk, self.num_dflash2_taps, self.hidden_size), dtype=dtypes.bfloat16, device=device).realize()
        if self.num_dflash2_taps > 0 else None
      )

      check(cuda.cuCtxSetCurrent(self.dev.context))
      for _ in range(2):
        he, pe = _alloc_pinned_np(self.dev, (1, self.t_chunk, self.hidden_size), np.float32)
        self._h_emb.append(he)
        self._p_emb.append(pe)
        hp, pp = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
        self._h_ple.append(hp)
        self._p_ple.append(pp)
        if self.ple_n_prev > 0:
          ht, pt = _alloc_pinned_np(self.dev, (1, self.t_chunk), np.int32)
          self._h_toks.append(ht)
          self._p_toks.append(pt)
          hpp, ppp = _alloc_pinned_np(self.dev, (1, self.ple_n_prev), np.int64)
          self._h_ple_prev.append(hpp)
          self._p_ple_prev.append(ppp)
        hpos, ppos = _alloc_pinned_np(self.dev, (4,), np.int32)
        self._h_pos.append(hpos)
        self._p_pos.append(ppos)
        ev = cuda.CUevent()
        check(cuda.cuEventCreate(ctypes.byref(ev), cuda.CU_EVENT_DISABLE_TIMING))
        self._slot_events.append(ev)
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return self.gexec is not None

  def stage_slot(self, slot: int, emb_f32_np: np.ndarray, ple_raw_u8_np: np.ndarray | None,
                 start_pos: int, n_valid: int, slot_id: int = 0) -> None:
    """Populate the specified pinned host slot (synchronizing its event first if a prior H2D on that slot is still in flight)."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert 0 <= slot < 2 and 1 <= n_valid <= self.t_chunk
    if self._slot_in_use[slot]:
      check(cuda.cuCtxSetCurrent(self.dev.context))
      check(cuda.cuEventSynchronize(self._slot_events[slot]))
      self._slot_in_use[slot] = False

    he = self._h_emb[slot]
    he[0, :n_valid, :] = emb_f32_np.reshape(n_valid, self.hidden_size)
    self._slot_n_valid[slot] = int(n_valid)

    if ple_raw_u8_np is not None and self.num_ple_heads > 0:
      hp = self._h_ple[slot]
      n_ple = n_valid * self.num_ple_heads
      hp[:n_ple, :] = ple_raw_u8_np.reshape(n_ple, self.ple_row_bytes)
      self._slot_has_ple[slot] = True
    else:
      self._slot_has_ple[slot] = False
    self._slot_resident[slot] = False

    hpos = self._h_pos[slot]
    hpos[0] = int(start_pos)
    hpos[1] = int(n_valid)
    hpos[2] = int(slot_id)
    hpos[3] = 0

  def stage_slot_resident(self, slot: int, emb_f32_np: np.ndarray, toks_i32_np: np.ndarray,
                          ple_prev_i64_np: np.ndarray, start_pos: int, n_valid: int, slot_id: int = 0) -> None:
    """Populate pinned buffers for GPU-resident PLE prefill (uploads compact token IDs instead of PLE rows)."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert self.ple_n_prev > 0 and self.toks_buf is not None and self.ple_prev_buf is not None
    assert 0 <= slot < 2 and 1 <= n_valid <= self.t_chunk
    if self._slot_in_use[slot]:
      check(cuda.cuCtxSetCurrent(self.dev.context))
      check(cuda.cuEventSynchronize(self._slot_events[slot]))
      self._slot_in_use[slot] = False

    he = self._h_emb[slot]
    he[0, :n_valid, :] = emb_f32_np.reshape(n_valid, self.hidden_size)
    ht = self._h_toks[slot]
    ht[0, :n_valid] = toks_i32_np.reshape(n_valid)
    hpp = self._h_ple_prev[slot]
    hpp[:] = ple_prev_i64_np.reshape(1, self.ple_n_prev)
    self._slot_n_valid[slot] = int(n_valid)
    self._slot_has_ple[slot] = False
    self._slot_resident[slot] = True

    hpos = self._h_pos[slot]
    hpos[0] = int(start_pos)
    hpos[1] = int(n_valid)
    hpos[2] = int(slot_id)
    hpos[3] = 0

  def launch_slot(self, jit_fn, slot: int) -> None:
    """Launch a staged slot asynchronously on the GPU stream (synchronous during warmup, fully overlapped after capture; copies only n_valid rows)."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    n_valid = self._slot_n_valid[slot]
    he = self._h_emb[slot]
    hpos = self._h_pos[slot]
    emb_bytes = n_valid * self.hidden_size * 4
    check(cuda.cuMemcpyHtoDAsync_v2(self.emb_buf.uop.buffer._buf, he.ctypes.data, emb_bytes, self.stream))
    if self._slot_resident[slot]:
      assert self.toks_buf is not None and self.ple_prev_buf is not None
      ht = self._h_toks[slot]
      hpp = self._h_ple_prev[slot]
      check(cuda.cuMemcpyHtoDAsync_v2(self.toks_buf.uop.buffer._buf, ht.ctypes.data, n_valid * 4, self.stream))
      check(cuda.cuMemcpyHtoDAsync_v2(self.ple_prev_buf.uop.buffer._buf, hpp.ctypes.data, hpp.nbytes, self.stream))
    elif self._slot_has_ple[slot]:
      hp = self._h_ple[slot]
      ple_bytes = n_valid * self.num_ple_heads * self.ple_row_bytes
      check(cuda.cuMemcpyHtoDAsync_v2(self.ple_raw_buf.uop.buffer._buf, hp.ctypes.data, ple_bytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, hpos.ctypes.data, 16, self.stream))

    ple_args = (self.toks_buf, self.ple_prev_buf) if self._slot_resident[slot] else (self.ple_raw_buf,)
    if self.chunk_taps_bf16_buf is not None:
      args = (
        (self.emb_buf, *ple_args, self.pos_buf, self.last_hx_buf, self.chunk_taps_bf16_buf)
        if self.chunk_hx_buf is None
        else (self.emb_buf, *ple_args, self.pos_buf, self.last_hx_buf, self.chunk_hx_buf, self.chunk_taps_bf16_buf)
      )
    elif self.chunk_hx_buf is not None:
      args = (self.emb_buf, *ple_args, self.pos_buf, self.last_hx_buf, self.chunk_hx_buf)
    else:
      args = (self.emb_buf, *ple_args, self.pos_buf, self.last_hx_buf)
    if self.gexec is None:
      if self.warmup_calls < 2:
        jit_fn(*args)
        self.dev.synchronize()
        self.warmup_calls += 1
        self._slot_in_use[slot] = False
        self._in_flight = False
      else:
        self.gexec, self.num_graph_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_fn(*args),
        )
        self._captured_jits.append(jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
        check(cuda.cuStreamSynchronize(self.stream))
        self._slot_in_use[slot] = False
        self._in_flight = False
    else:
      check(cuda.cuEventRecord(self._slot_events[slot], self.stream))
      self._slot_in_use[slot] = True
      check(cuda.cuGraphLaunch(self.gexec, self.stream))
      cuda.cuStreamQuery(self.stream)
      self._in_flight = True

  def sync(self) -> Tensor:
    """Wait for all in-flight async prefill chunks to complete and return last_hx_buf."""
    if self._in_flight:
      from tinygrad.runtime.autogen import cuda
      from tinygrad.runtime.ops_cuda import check
      check(cuda.cuCtxSetCurrent(self.dev.context))
      check(cuda.cuStreamSynchronize(self.stream))
      self._in_flight = False
    self._slot_in_use[0] = False
    self._slot_in_use[1] = False
    return self.last_hx_buf

  def run_chunk(self, jit_fn, emb_f32_np: np.ndarray, ple_raw_u8_np: np.ndarray | None,
                start_pos: int, n_valid: int, slot_id: int = 0) -> Tensor:
    self.stage_slot(0, emb_f32_np, ple_raw_u8_np, start_pos, n_valid, slot_id=slot_id)
    self.launch_slot(jit_fn, 0)
    return self.sync()

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    self._in_flight = False
    if hasattr(self, "_slot_in_use"):
      self._slot_in_use = [False, False]
    from tinygrad.runtime.autogen import cuda
    dev = getattr(self, "dev", None)
    if getattr(self, "gexec", None) is not None:
      try:
        if dev is not None:
          cuda.cuCtxSetCurrent(dev.context)
        cuda.cuGraphExecDestroy(self.gexec)
      except Exception:
        pass
      self.gexec = None
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()
    for ev in getattr(self, "_slot_events", ()):
      try:
        if dev is not None:
          cuda.cuCtxSetCurrent(dev.context)
        cuda.cuEventDestroy_v2(ev)
      except Exception:
        pass
    if hasattr(self, "_slot_events"):
      self._slot_events.clear()
    if hasattr(self, "_h_emb"):
      self._h_emb.clear()
    if hasattr(self, "_h_ple"):
      self._h_ple.clear()
    if hasattr(self, "_h_toks"):
      self._h_toks.clear()
    if hasattr(self, "_h_ple_prev"):
      self._h_ple_prev.clear()
    if hasattr(self, "_h_pos"):
      self._h_pos.clear()
    for plist in (
      getattr(self, "_p_emb", ()), getattr(self, "_p_ple", ()),
      getattr(self, "_p_toks", ()), getattr(self, "_p_ple_prev", ()), getattr(self, "_p_pos", ()),
    ):
      for p in plist:
        _free_pinned_ptr(dev, p)
      if isinstance(plist, list):
        plist.clear()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


class Qwen4BatchDecodeGraphRunner:
  """Capture a static B>=1 T=1 multi-way heterogeneous-position decode step as a single or dual-stage overlapped CUDA Graph (supports dynamic batch_meta slot mapping and GPU Top-K)."""

  def __init__(self, device: str, batch_size: int, hidden_size: int, vocab_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, batch_meta: bool = True, top_k_out: int = 64,
               ple_n_prev: int = 0):
    self.device = device
    self.batch_size = int(batch_size)
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.batch_meta = True
    self.top_k_out = int(top_k_out)
    self.ple_n_prev = int(ple_n_prev)
    self.dev = None
    self.stream = None
    self.emb_buf = None
    self.mid_hx_buf = None
    self.ple_raw_buf = None
    self.toks_buf = None
    self.ple_prev_buf = None
    self.pos_buf = None
    self.logits_buf = None
    self.top_vals_buf = None
    self.top_idx_buf = None
    self._h_emb = None
    self._h_ple = None
    self._h_toks = None
    self._h_ple_prev = None
    self._h_pos = None
    self._h_topv = None
    self._h_topi = None
    self._p_emb = None
    self._p_ple = None
    self._p_toks = None
    self._p_ple_prev = None
    self._p_pos = None
    self._p_topv = None
    self._p_topi = None
    self.gexec = None
    self.gexec_pre = None
    self.gexec_post = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.warmup_calls_overlapped = 0
    self.num_graph_nodes = 0
    self.num_graph_nodes_pre = 0
    self.num_graph_nodes_post = 0
    self.num_stripped_nodes = 0

    assert self.batch_size >= 1
    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]

      ple_rows = self.batch_size * max(self.num_ple_heads, 1)
      pos_shape = (self.batch_size, 4)
      self.emb_buf = Tensor.zeros((self.batch_size, 1, self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.mid_hx_buf = Tensor.zeros((self.batch_size, 1, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
      self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
      self.pos_buf = Tensor.zeros(pos_shape, dtype=dtypes.int32, device=device).realize()
      self.logits_buf = Tensor.zeros((self.batch_size, self.vocab_size), dtype=dtypes.float32, device=device).realize()
      self.top_vals_buf = Tensor.zeros((self.batch_size, self.top_k_out), dtype=dtypes.float32, device=device).realize()
      self.top_idx_buf = Tensor.zeros((self.batch_size, self.top_k_out), dtype=dtypes.int32, device=device).realize()

      self._h_emb, self._p_emb = _alloc_pinned_np(self.dev, (self.batch_size, 1, self.hidden_size), np.float32)
      self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
      self._h_pos, self._p_pos = _alloc_pinned_np(self.dev, pos_shape, np.int32)
      self._h_topv, self._p_topv = _alloc_pinned_np(self.dev, (self.batch_size, self.top_k_out), np.float32)
      self._h_topi, self._p_topi = _alloc_pinned_np(self.dev, (self.batch_size, self.top_k_out), np.int32)
      if self.ple_n_prev > 0:
        self.toks_buf = Tensor.zeros((self.batch_size, 1), dtype=dtypes.int32, device=device).realize()
        self.ple_prev_buf = Tensor.zeros((self.batch_size, self.ple_n_prev), dtype=dtypes.int64, device=device).realize()
        self._h_toks, self._p_toks = _alloc_pinned_np(self.dev, (self.batch_size, 1), np.int32)
        self._h_ple_prev, self._p_ple_prev = _alloc_pinned_np(self.dev, (self.batch_size, self.ple_n_prev), np.int64)
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return (self.gexec is not None) or (self.gexec_pre is not None and self.gexec_post is not None)

  def _upload_emb_pos(self, emb_f32_np: np.ndarray, slot_positions: list[int],
                      slot_ids: list[int] | None = None) -> None:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    assert len(slot_positions) == self.batch_size
    check(cuda.cuCtxSetCurrent(self.dev.context))
    np.copyto(self._h_emb, emb_f32_np.reshape(self.batch_size, 1, self.hidden_size))
    check(cuda.cuMemcpyHtoDAsync_v2(self.emb_buf.uop.buffer._buf, self._h_emb.ctypes.data, self._h_emb.nbytes, self.stream))
    self._h_pos.fill(0)
    sids = list(range(self.batch_size)) if slot_ids is None else slot_ids
    assert len(sids) == self.batch_size
    for b in range(self.batch_size):
      p = int(slot_positions[b])
      self._h_pos[b, 0] = p
      self._h_pos[b, 1] = 1 if p >= 0 else 0
      self._h_pos[b, 2] = int(sids[b])
      self._h_pos[b, 3] = 0
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, self._h_pos.ctypes.data, self._h_pos.nbytes, self.stream))

  def _upload_ple(self, ple_raw_u8_np: np.ndarray | None) -> None:
    if ple_raw_u8_np is None or self.num_ple_heads <= 0:
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    np.copyto(self._h_ple, ple_raw_u8_np.reshape(self.batch_size * self.num_ple_heads, self.ple_row_bytes))
    check(cuda.cuMemcpyHtoDAsync_v2(self.ple_raw_buf.uop.buffer._buf, self._h_ple.ctypes.data, self._h_ple.nbytes, self.stream))

  def read_topk(self) -> tuple[np.ndarray, np.ndarray]:
    """Return latest GPU-extracted sorted top-K (vals [B, K], idx [B, K]) without extra GPU sync."""
    return self._h_topv.copy(), self._h_topi.copy()

  def read_logits(self) -> np.ndarray:
    """Copy full [B, vocab_size] decode logits lazily when top-K certification falls back."""
    return self.logits_buf.numpy()

  def step(self, jit_fn, emb_f32_np: np.ndarray, ple_raw_u8_np: np.ndarray | None,
           slot_positions: list[int], return_logits: bool = False,
           slot_ids: list[int] | None = None) -> tuple[list[int], np.ndarray | None]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, slot_positions, slot_ids=slot_ids)
    self._upload_ple(ple_raw_u8_np)
    if self.gexec is None:
      if self.warmup_calls < 2:
        jit_fn(self.emb_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec, self.num_graph_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_fn(self.emb_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf),
        )
        self._captured_jits.append(jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    toks = [int(self._h_topi[b, 0]) for b in range(self.batch_size)]
    if return_logits:
      return toks, self.logits_buf.numpy()
    return toks, None

  def step_resident(
    self, jit_fn, emb_f32_np: np.ndarray, toks_i32_np: np.ndarray, ple_prev_np: np.ndarray,
    slot_positions: list[int], return_logits: bool = False, slot_ids: list[int] | None = None,
  ) -> tuple[list[int], np.ndarray | None]:
    """Single-graph multi-way decode step using GPU-resident PLE table gather."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert self.ple_n_prev > 0 and self.toks_buf is not None and self.ple_prev_buf is not None
    assert self._h_toks is not None and self._h_ple_prev is not None
    self._upload_emb_pos(emb_f32_np, slot_positions, slot_ids=slot_ids)
    self._h_toks[:] = toks_i32_np.reshape(self.batch_size, 1)
    self._h_ple_prev[:] = ple_prev_np.reshape(self.batch_size, self.ple_n_prev)
    check(cuda.cuMemcpyHtoDAsync_v2(self.toks_buf.uop.buffer._buf, self._h_toks.ctypes.data, self._h_toks.nbytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(
      self.ple_prev_buf.uop.buffer._buf, self._h_ple_prev.ctypes.data, self._h_ple_prev.nbytes, self.stream,
    ))
    args = (
      self.emb_buf, self.toks_buf, self.ple_prev_buf, self.pos_buf,
      self.logits_buf, self.top_vals_buf, self.top_idx_buf,
    )
    if self.gexec is None:
      if self.warmup_calls < 2:
        jit_fn(*args)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec, self.num_graph_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: jit_fn(*args),
        )
        self._captured_jits.append(jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    toks = [int(self._h_topi[b, 0]) for b in range(self.batch_size)]
    if return_logits:
      return toks, self.logits_buf.numpy()
    return toks, None

  def step_overlapped(self, jit_pre, jit_post, emb_f32_np: np.ndarray, ple_fetch_cb,
                      slot_positions: list[int], return_logits: bool = False,
                      slot_ids: list[int] | None = None) -> tuple[list[int], np.ndarray | None, float, float]:
    """Dual-stage overlapped multi-way decode: launch Graph A (Layer 0) and flush doorbell, run multi-way io_uring NVMe PLE on CPU in parallel, then launch Graph B."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, slot_positions, slot_ids=slot_ids)
    if self.gexec_pre is None or self.gexec_post is None:
      if self.warmup_calls_overlapped < 2:
        jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls_overlapped += 1
      else:
        self.gexec_pre, n_pre, s_pre = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf),
        )
        self._captured_jits.append(jit_pre)
        check(cuda.cuGraphLaunch(self.gexec_pre, self.stream))
        cuda.cuStreamQuery(self.stream)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        self.gexec_post, n_post, s_post = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf),
        )
        self._captured_jits.append(jit_post)
        self.num_graph_nodes_pre = n_pre
        self.num_graph_nodes_post = n_post
        self.num_graph_nodes = n_pre + n_post
        self.num_stripped_nodes = s_pre + s_post
        check(cuda.cuGraphLaunch(self.gexec_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_pre, self.stream))
      cuda.cuStreamQuery(self.stream)
      t_p0 = time.perf_counter()
      ple_raw_np = ple_fetch_cb()
      t_p1 = time.perf_counter()
      self._upload_ple(ple_raw_np)
      check(cuda.cuGraphLaunch(self.gexec_post, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topv.ctypes.data, self.top_vals_buf.uop.buffer._buf, self._h_topv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_topi.ctypes.data, self.top_idx_buf.uop.buffer._buf, self._h_topi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t_end = time.perf_counter()
    toks = [int(self._h_topi[b, 0]) for b in range(self.batch_size)]
    if return_logits:
      return toks, self.logits_buf.numpy(), (t_p1 - t_p0), (t_end - t_p1)
    return toks, None, (t_p1 - t_p0), (t_end - t_p1)

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    from tinygrad.runtime.autogen import cuda
    dev = getattr(self, "dev", None)
    for attr in ("gexec", "gexec_pre", "gexec_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          if dev is not None:
            cuda.cuCtxSetCurrent(dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()
    self._h_emb = None
    self._h_ple = None
    self._h_toks = None
    self._h_ple_prev = None
    self._h_pos = None
    self._h_topv = None
    self._h_topi = None
    for attr in ("_p_emb", "_p_ple", "_p_toks", "_p_ple_prev", "_p_pos", "_p_topv", "_p_topi"):
      _free_pinned_ptr(dev, getattr(self, attr, None))
      setattr(self, attr, None)

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


class Qwen4BatchMTPGraphRunner:
  """3-graph overlapped CUDA Graph runner for Multi-Way Batched MTP (B_eff x T_v) + GPU Top-K."""

  def __init__(
    self,
    device: str,
    batch_size: int,
    hidden_size: int,
    vocab_size: int,
    hc_count: int = 4,
    k_draft: int = 2,
    num_ple_heads: int = 16,
    ple_row_bytes: int = 132,
    top_k_out: int = 64,
    ple_n_prev: int = 0,
  ):
    self.device = device
    self.batch_size = int(batch_size)
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.hyper_dim = self.hc_count * self.hidden_size
    self.k_draft = int(k_draft)
    self.t_v = self.k_draft + 1
    self.bt = self.batch_size * self.t_v
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.top_k_out = int(top_k_out)
    self.dev = None
    self.stream = None
    self.v_hyper_x_buf = None
    self.mtp_in_toks_buf = None
    self.cand_toks_buf = None
    self.mid_hx_buf = None
    self.ple_raw_buf = None
    self.ple_prev_buf = None
    self._h_ple_prev = self._p_ple_prev = None
    self.v_topv_buf = None
    self.v_topi_buf = None
    self.v_logits_buf = None
    self.verify_meta_buf = None
    self.mtp_sync_meta_buf = None
    self.mtp_step_meta_bufs: list[Tensor] = []
    self._h_mtp_in = None
    self._h_cand = None
    self._h_vtopv = None
    self._h_vtopi = None
    self._h_vlogits = None
    self._h_ple = None
    self._h_vmeta = None
    self._h_smeta = None
    self._p_mtp_in = None
    self._p_cand = None
    self._p_vtopv = None
    self._p_vtopi = None
    self._p_vlogits = None
    self._p_ple = None
    self._p_vmeta = None
    self._p_smeta = None
    self._h_step_meta: list[tuple[np.ndarray, ctypes.c_void_p]] = []
    self.gexec_draft = None
    self.gexec_verify_pre = None
    self.gexec_verify_post = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.num_nodes_draft = 0
    self.num_nodes_vpre = 0
    self.num_nodes_vpost = 0
    self.num_stripped_nodes = 0

    assert batch_size >= 1 and k_draft >= 1
    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]

      ple_rows = self.bt * max(self.num_ple_heads, 1)
      self.v_hyper_x_buf = Tensor.zeros((self.batch_size, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
      self.mtp_in_toks_buf = Tensor.zeros((self.batch_size, self.t_v), dtype=dtypes.int32, device=device).realize()
      self.cand_toks_buf = Tensor.zeros((self.batch_size, self.t_v), dtype=dtypes.int32, device=device).realize()
      self.mid_hx_buf = Tensor.zeros((self.batch_size, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
      if ple_n_prev:
        shape = (self.batch_size, ple_n_prev)
        self.ple_prev_buf = Tensor.zeros(shape, dtype=dtypes.int64, device=device).realize()
        self._h_ple_prev, self._p_ple_prev = _alloc_pinned_np(self.dev, shape, np.int64)
      else:
        self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
        self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
      self.v_topv_buf = Tensor.zeros((self.bt, self.top_k_out), dtype=dtypes.float32, device=device).realize()
      self.v_topi_buf = Tensor.zeros((self.bt, self.top_k_out), dtype=dtypes.int32, device=device).realize()
      self.v_logits_buf = Tensor.zeros((self.bt, self.vocab_size), dtype=dtypes.float32, device=device).realize()
      self.verify_meta_buf = Tensor.zeros((self.batch_size, 4), dtype=dtypes.int32, device=device).realize()
      self.mtp_sync_meta_buf = Tensor.zeros((self.batch_size, 4), dtype=dtypes.int32, device=device).realize()
      self.mtp_step_meta_bufs = [
        Tensor.zeros((self.batch_size, 4), dtype=dtypes.int32, device=device).realize()
        for _ in range(self.k_draft - 1)
      ]

      self._h_mtp_in, self._p_mtp_in = _alloc_pinned_np(self.dev, (self.batch_size, self.t_v), np.int32)
      self._h_cand, self._p_cand = _alloc_pinned_np(self.dev, (self.batch_size, self.t_v), np.int32)
      self._h_vtopv, self._p_vtopv = _alloc_pinned_np(self.dev, (self.bt, self.top_k_out), np.float32)
      self._h_vtopi, self._p_vtopi = _alloc_pinned_np(self.dev, (self.bt, self.top_k_out), np.int32)
      self._h_vmeta, self._p_vmeta = _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32)
      self._h_smeta, self._p_smeta = _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32)
      for _ in range(self.k_draft - 1):
        self._h_step_meta.append(_alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32))
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return (
      self.gexec_draft is not None
      and self.gexec_verify_pre is not None
      and self.gexec_verify_post is not None
    )

  def step(
    self,
    draft_jit,
    verify_pre_jit,
    verify_post_jit,
    vhx_slots_gpu: Tensor,
    slot_ids: list[int],
    seq_positions: list[int],
    prev_slots: list[int],
    mtp_base_positions: list[int],
    prev_emitted_list: list[list[int]],
    ple_lookup_fn,
    copy_outputs: bool = True,
    ple_prev_arr: np.ndarray | None = None,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Run one 3-graph overlapped batched MTP step across B_eff rows.

    Returns (cand [B, T_v], top_vals [B, T_v, K], top_idx [B, T_v, K], timing_dict).
    Inactive rows use seq_positions[r] = -1.
    """
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    B = self.batch_size
    assert len(slot_ids) == B and len(seq_positions) == B
    check(cuda.cuCtxSetCurrent(self.dev.context))

    row_bytes = self.t_v * self.hyper_dim * 4
    slots_base = int(vhx_slots_gpu.uop.buffer._buf)
    buf_base = int(self.v_hyper_x_buf.uop.buffer._buf)

    self._h_mtp_in.fill(0)
    self._h_smeta.fill(0)
    self._h_vmeta.fill(0)
    for idx_k in range(self.k_draft - 1):
      self._h_step_meta[idx_k][0].fill(0)

    for r in range(B):
      sid = int(slot_ids[r])
      pos_r = int(seq_positions[r])
      if pos_r < 0:
        self._h_smeta[r, 0] = -1
        self._h_smeta[r, 1] = 0
        self._h_smeta[r, 2] = 0
        self._h_smeta[r, 3] = 0
        self._h_vmeta[r, 0] = -1
        self._h_vmeta[r, 1] = 0
        self._h_vmeta[r, 2] = 0
        self._h_vmeta[r, 3] = 0
        for idx_k in range(self.k_draft - 1):
          self._h_step_meta[idx_k][0][r, 0] = -1
        continue
      pe = prev_emitted_list[r]
      n_emit = len(pe)
      assert 1 <= n_emit <= self.t_v
      for j, tid in enumerate(pe):
        self._h_mtp_in[r, j] = int(tid)
      self._h_smeta[r, 0] = int(mtp_base_positions[r])
      self._h_smeta[r, 1] = n_emit
      self._h_smeta[r, 2] = sid
      self._h_smeta[r, 3] = 0
      self._h_vmeta[r, 0] = pos_r
      self._h_vmeta[r, 1] = self.t_v
      self._h_vmeta[r, 2] = sid
      self._h_vmeta[r, 3] = int(prev_slots[r])
      for idx_k in range(self.k_draft - 1):
        arr_sm = self._h_step_meta[idx_k][0]
        arr_sm[r, 0] = int(mtp_base_positions[r]) + n_emit + idx_k
        arr_sm[r, 1] = 1
        arr_sm[r, 2] = sid
        arr_sm[r, 3] = 0
      # Copy persisted v_hyper_x slice for active slot into runner's contiguous row r
      check(cuda.cuMemcpyDtoDAsync_v2(buf_base + r * row_bytes, slots_base + sid * row_bytes, row_bytes, self.stream))

    check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_in_toks_buf.uop.buffer._buf, self._h_mtp_in.ctypes.data, self._h_mtp_in.nbytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_sync_meta_buf.uop.buffer._buf, self._h_smeta.ctypes.data, self._h_smeta.nbytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.verify_meta_buf.uop.buffer._buf, self._h_vmeta.ctypes.data, self._h_vmeta.nbytes, self.stream))
    for idx_k in range(self.k_draft - 1):
      arr_sm, _ = self._h_step_meta[idx_k]
      check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_step_meta_bufs[idx_k].uop.buffer._buf, arr_sm.ctypes.data, arr_sm.nbytes, self.stream))

    draft_args = (self.v_hyper_x_buf, self.mtp_in_toks_buf, self.cand_toks_buf, self.mtp_sync_meta_buf, *self.mtp_step_meta_bufs)
    vpre_args = (self.cand_toks_buf, self.verify_meta_buf, self.mid_hx_buf)
    if self.ple_prev_buf is not None:
      assert ple_lookup_fn is None and ple_prev_arr is not None and ple_prev_arr.shape == self._h_ple_prev.shape
      self._h_ple_prev[:] = ple_prev_arr
      check(cuda.cuMemcpyHtoDAsync_v2(self.ple_prev_buf.uop.buffer._buf, self._h_ple_prev.ctypes.data, self._h_ple_prev.nbytes, self.stream))
      ple_args = (self.cand_toks_buf, self.ple_prev_buf)
    else:
      assert ple_lookup_fn is not None
      ple_args = (self.ple_raw_buf,)
    vpost_args = (self.mid_hx_buf, *ple_args, self.verify_meta_buf, self.v_hyper_x_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf)

    t0 = time.perf_counter()
    if self.gexec_draft is None:
      if self.warmup_calls < 2:
        draft_jit(*draft_args)
        self.dev.synchronize()
      else:
        self.gexec_draft, self.num_nodes_draft, s_d = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: draft_jit(*draft_args),
        )
        self._captured_jits.append(draft_jit)
        self.num_stripped_nodes = s_d
        check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))

    if ple_lookup_fn is not None:
      check(cuda.cuMemcpyDtoHAsync_v2(self._h_cand.ctypes.data, self.cand_toks_buf.uop.buffer._buf, self._h_cand.nbytes, self.stream))
      check(cuda.cuStreamSynchronize(self.stream))
    t1 = time.perf_counter()

    # Overlap Layer 0 verify_pre on GPU with multi-slot O_DIRECT PLE lookup on CPU
    if self.gexec_verify_pre is None:
      if self.warmup_calls < 2:
        verify_pre_jit(*vpre_args)
      else:
        self.gexec_verify_pre, self.num_nodes_vpre, s_vp = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: verify_pre_jit(*vpre_args),
        )
        self._captured_jits.append(verify_pre_jit)
        self.num_stripped_nodes += s_vp
        check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
    if ple_lookup_fn is not None and self.gexec_verify_pre is not None:
      cuda.cuStreamQuery(self.stream)
    ple_raw_np = ple_lookup_fn(self._h_cand) if ple_lookup_fn is not None else None
    if self.gexec_verify_pre is None:
      self.dev.synchronize()
    t2 = time.perf_counter()

    if ple_raw_np is not None and self.num_ple_heads > 0:
      if ple_raw_np.ctypes.data != self._h_ple.ctypes.data:
        self._h_ple[:] = ple_raw_np.reshape(self._h_ple.shape)
      check(cuda.cuMemcpyHtoDAsync_v2(self.ple_raw_buf.uop.buffer._buf, self._h_ple.ctypes.data, self._h_ple.nbytes, self.stream))

    if self.gexec_verify_post is None:
      if self.warmup_calls < 2:
        verify_post_jit(*vpost_args)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec_verify_post, self.num_nodes_vpost, s_vo = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: verify_post_jit(*vpost_args),
        )
        self._captured_jits.append(verify_post_jit)
        self.num_stripped_nodes += s_vo
        check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))

    # Persist updated v_hyper_x back to each active slot's persistent buffer
    for r in range(B):
      if int(seq_positions[r]) >= 0:
        sid = int(slot_ids[r])
        check(cuda.cuMemcpyDtoDAsync_v2(slots_base + sid * row_bytes, buf_base + r * row_bytes, row_bytes, self.stream))

    if ple_lookup_fn is None:
      check(cuda.cuMemcpyDtoHAsync_v2(self._h_cand.ctypes.data, self.cand_toks_buf.uop.buffer._buf, self._h_cand.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_vtopv.ctypes.data, self.v_topv_buf.uop.buffer._buf, self._h_vtopv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_vtopi.ctypes.data, self.v_topi_buf.uop.buffer._buf, self._h_vtopi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t3 = time.perf_counter()

    if copy_outputs:
      topv = self._h_vtopv.reshape(B, self.t_v, self.top_k_out).copy()
      topi = self._h_vtopi.reshape(B, self.t_v, self.top_k_out).copy()
    else:
      topv = self._h_vtopv.reshape(B, self.t_v, self.top_k_out)
      topi = self._h_vtopi.reshape(B, self.t_v, self.top_k_out)
    return self._h_cand.copy(), topv, topi, {
      "draft_s": t1 - t0,
      "ple_overlap_s": t2 - t1,
      "verify_post_s": t3 - t2,
      "step_s": t3 - t0,
    }

  def read_vlogits(self) -> np.ndarray:
    """Copy full [B, T_v, vocab_size] verify logits only when fallback beyond top-64 or penalties is needed."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    if self._h_vlogits is None:
      self._h_vlogits, self._p_vlogits = _alloc_pinned_np(self.dev, (self.bt, self.vocab_size), np.float32)
    check(cuda.cuMemcpyDtoHAsync_v2(
      self._h_vlogits.ctypes.data, self.v_logits_buf.uop.buffer._buf, self._h_vlogits.nbytes, self.stream,
    ))
    check(cuda.cuStreamSynchronize(self.stream))
    return self._h_vlogits.reshape(self.batch_size, self.t_v, self.vocab_size).copy()

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    from tinygrad.runtime.autogen import cuda
    dev = getattr(self, "dev", None)
    for attr in ("gexec_draft", "gexec_verify_pre", "gexec_verify_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          if dev is not None:
            cuda.cuCtxSetCurrent(dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()
    self._h_mtp_in = None
    self._h_cand = None
    self._h_vtopv = None
    self._h_vtopi = None
    self._h_vlogits = None
    self._h_ple = None
    self._h_ple_prev = None
    self._h_vmeta = None
    self._h_smeta = None
    step_meta = getattr(self, "_h_step_meta", [])
    step_ptrs = [p for _, p in step_meta]
    if isinstance(step_meta, list):
      step_meta.clear()
    for p_attr in ("_p_mtp_in", "_p_cand", "_p_vtopv", "_p_vtopi", "_p_vlogits", "_p_ple", "_p_ple_prev", "_p_vmeta", "_p_smeta"):
      _free_pinned_ptr(dev, getattr(self, p_attr, None))
      setattr(self, p_attr, None)
    for p in step_ptrs:
      _free_pinned_ptr(dev, p)

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


class SimpleCUDAGraph:
  """Minimal standalone CUDA Graph wrapper for zero-arg TinyJit bodies (warmups 2x then captures)."""

  def __init__(self, device: str, jit_fn):
    self.device = device
    self.dev = None
    self.stream = None
    self.jit_fn = jit_fn
    self.gexec = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.num_nodes = 0
    self.num_stripped_nodes = 0
    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return self.gexec is not None

  def run(self) -> None:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    if self.gexec is None:
      if self.warmup_calls < 2:
        self.jit_fn()
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec, self.num_nodes, self.num_stripped_nodes = _capture_strip_and_instantiate(
          self.dev, self.stream, self.jit_fn,
        )
        self._captured_jits.append(self.jit_fn)
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    from tinygrad.runtime.autogen import cuda
    dev = getattr(self, "dev", None)
    if getattr(self, "gexec", None) is not None:
      try:
        if dev is not None:
          cuda.cuCtxSetCurrent(dev.context)
        cuda.cuGraphExecDestroy(self.gexec)
      except Exception:
        pass
      self.gexec = None
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


class Qwen4DFlash2VerifyGraphRunner:
  """2-graph PLE-overlapped CUDA Graph runner for DFlash2 target verification (B x T_v) + tap capture."""

  def __init__(
    self,
    device: str,
    batch_size: int,
    hidden_size: int,
    vocab_size: int,
    hc_count: int = 4,
    t_v: int = 8,
    num_taps: int = 5,
    num_ple_heads: int = 16,
    ple_row_bytes: int = 132,
    top_k_out: int = 64,
    tree_mode: bool = False,
    ple_n_prev: int = 0,
  ):
    self.device = device
    self.batch_size = int(batch_size)
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.hyper_dim = self.hc_count * self.hidden_size
    self.t_v = int(t_v)
    self.bt = self.batch_size * self.t_v
    self.num_taps = int(num_taps)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.top_k_out = int(top_k_out)
    self.tree_mode = bool(tree_mode)
    self.ple_n_prev = int(ple_n_prev)
    self.dev = None
    self.stream = None
    self.cand_toks_buf = None
    self.verify_meta_buf = None
    self.gdn_prev_meta_buf = None
    self.tree_meta_buf = None
    self.mid_hx_buf = None
    self.ple_raw_buf = None
    self.ple_prev_buf = None
    self.v_taps_bf16_buf = None
    self.v_topv_buf = None
    self.v_topi_buf = None
    self.v_logits_buf = None
    self._h_cand = None
    self._h_vmeta = None
    self._h_gpmeta = None
    self._h_tmeta = None
    self._h_ple = None
    self._h_ple_prev = None
    self._h_vtopv = None
    self._h_vtopi = None
    self._h_vlogits = None
    self._h_acc_params = None
    self._h_acc_packed = None
    self._p_cand = None
    self._p_vmeta = None
    self._p_gpmeta = None
    self._p_tmeta = None
    self._p_ple = None
    self._p_ple_prev = None
    self._p_vtopv = None
    self._p_vtopi = None
    self._p_vlogits = None
    self._p_acc_params = None
    self._p_acc_packed = None
    self.accept_params_buf = None
    self.accept_packed_buf = None
    self.accept_cmeta_buf = None
    self._ev_accept_done = None
    self.gexec_verify_pre = None
    self.gexec_verify_post = None
    self._captured_jits: list[object] = []
    self.warmup_calls = 0
    self.num_nodes_vpre = 0
    self.num_nodes_vpost = 0
    self.num_stripped_nodes = 0

    assert batch_size >= 1 and t_v >= 2 and num_taps >= 1
    try:
      self.dev = Device[device]
      self.stream = self.dev.streams[0]

      ple_rows = self.bt * max(self.num_ple_heads, 1)
      self.cand_toks_buf = Tensor.zeros((self.batch_size, self.t_v), dtype=dtypes.int32, device=device).realize()
      self.verify_meta_buf = Tensor.zeros((self.batch_size, 4), dtype=dtypes.int32, device=device).realize()
      self.gdn_prev_meta_buf = Tensor.zeros((self.batch_size, 5), dtype=dtypes.int32, device=device).realize()
      if self.tree_mode:
        self.tree_meta_buf = Tensor.zeros((self.batch_size, self.t_v, 4), dtype=dtypes.int32, device=device).realize()
      self.mid_hx_buf = Tensor.zeros((self.batch_size, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
      self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
      self.v_taps_bf16_buf = Tensor.zeros((self.batch_size, self.t_v, self.num_taps, self.hidden_size), dtype=dtypes.bfloat16, device=device).realize()
      self.v_topv_buf = Tensor.zeros((self.bt, self.top_k_out), dtype=dtypes.float32, device=device).realize()
      self.v_topi_buf = Tensor.zeros((self.bt, self.top_k_out), dtype=dtypes.int32, device=device).realize()
      self.v_logits_buf = Tensor.zeros((self.bt, self.vocab_size), dtype=dtypes.float32, device=device).realize()

      self._h_cand, self._p_cand = _alloc_pinned_np(self.dev, (self.batch_size, self.t_v), np.int32)
      self._h_vmeta, self._p_vmeta = _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32)
      self._h_gpmeta, self._p_gpmeta = _alloc_pinned_np(self.dev, (self.batch_size, 5), np.int32)
      if self.tree_mode and self.tree_meta_buf is not None:
        self._h_tmeta, self._p_tmeta = _alloc_pinned_np(self.dev, (self.batch_size, self.t_v, 4), np.int32)
        self._d_tmeta = self.tree_meta_buf.uop.buffer._buf
        self._ht_ptr, self._ht_nb = self._h_tmeta.ctypes.data, self._h_tmeta.nbytes
      self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
      if self.ple_n_prev > 0:
        self.ple_prev_buf = Tensor.zeros((self.batch_size, self.ple_n_prev), dtype=dtypes.int64, device=device).realize()
        self._h_ple_prev, self._p_ple_prev = _alloc_pinned_np(self.dev, (self.batch_size, self.ple_n_prev), np.int64)
        self._d_ple_prev = self.ple_prev_buf.uop.buffer._buf
        self._hpp_ptr, self._hpp_nb = self._h_ple_prev.ctypes.data, self._h_ple_prev.nbytes
      self._h_vtopv, self._p_vtopv = _alloc_pinned_np(self.dev, (self.bt, self.top_k_out), np.float32)
      self._h_vtopi, self._p_vtopi = _alloc_pinned_np(self.dev, (self.bt, self.top_k_out), np.int32)
      self._d_cand = self.cand_toks_buf.uop.buffer._buf
      self._d_vmeta = self.verify_meta_buf.uop.buffer._buf
      self._d_gpmeta = self.gdn_prev_meta_buf.uop.buffer._buf
      self._d_ple = self.ple_raw_buf.uop.buffer._buf
      self._d_vtopv = self.v_topv_buf.uop.buffer._buf
      self._d_vtopi = self.v_topi_buf.uop.buffer._buf
      self._hc_ptr, self._hc_nb = self._h_cand.ctypes.data, self._h_cand.nbytes
      self._hv_ptr, self._hv_nb = self._h_vmeta.ctypes.data, self._h_vmeta.nbytes
      self._hg_ptr, self._hg_nb = self._h_gpmeta.ctypes.data, self._h_gpmeta.nbytes
      self._hp_ptr, self._hp_nb = self._h_ple.ctypes.data, self._h_ple.nbytes
      self._htv_ptr, self._htv_nb = self._h_vtopv.ctypes.data, self._h_vtopv.nbytes
      self._hti_ptr, self._hti_nb = self._h_vtopi.ctypes.data, self._h_vtopi.nbytes
    except BaseException:
      self.close()
      raise

  @property
  def is_captured(self) -> bool:
    return self.gexec_verify_pre is not None and self.gexec_verify_post is not None

  def prepare_meta(
    self,
    slot_ids: list[int],
    seq_positions: list[int],
    prev_slots: list[int],
    gdn_prev_meta: np.ndarray | None = None,
    tree_meta: np.ndarray | None = None,
  ) -> None:
    """Fill and enqueue verify_meta_buf, gdn_prev_meta_buf & optional tree_meta_buf HtoD (safe while dgraph runs)."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    B = self.batch_size
    assert len(slot_ids) == B and len(seq_positions) == B and len(prev_slots) == B
    for r in range(B):
      pos_r = int(seq_positions[r])
      if pos_r < 0:
        self._h_vmeta[r, 0] = -1
        self._h_vmeta[r, 1] = 0
        self._h_vmeta[r, 2] = int(slot_ids[r])
        self._h_vmeta[r, 3] = 0
      else:
        self._h_vmeta[r, 0] = pos_r
        self._h_vmeta[r, 1] = self.t_v
        self._h_vmeta[r, 2] = int(slot_ids[r])
        self._h_vmeta[r, 3] = int(prev_slots[r])
    if gdn_prev_meta is not None:
      if gdn_prev_meta.shape == (B, 4):
        self._h_gpmeta[:, :4] = gdn_prev_meta.astype(np.int32, copy=False)
        self._h_gpmeta[:, 4] = -1
      else:
        assert gdn_prev_meta.shape == (B, 5)
        self._h_gpmeta[:] = gdn_prev_meta.astype(np.int32, copy=False)
    else:
      self._h_gpmeta[:, 0] = -1
      self._h_gpmeta[:, 1:4] = 0
      self._h_gpmeta[:, 4] = -1
    check(cuda.cuMemcpyHtoDAsync_v2(self._d_vmeta, self._hv_ptr, self._hv_nb, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self._d_gpmeta, self._hg_ptr, self._hg_nb, self.stream))
    if self.tree_mode and tree_meta is not None and self._h_tmeta is not None:
      assert tree_meta.shape == (B, self.t_v, 4)
      self._h_tmeta[:] = tree_meta if tree_meta.dtype == np.int32 else tree_meta.astype(np.int32, copy=False)
      check(cuda.cuMemcpyHtoDAsync_v2(self._d_tmeta, self._ht_ptr, self._ht_nb, self.stream))

  def ensure_accept_buffers(self) -> tuple[Tensor, Tensor]:
    if self.accept_params_buf is None:
      from tinygrad.runtime.autogen import cuda
      from tinygrad.runtime.ops_cuda import check

      packed_cols = (self.t_v + 3) if self.tree_mode else (self.t_v + 1)
      self.accept_params_buf = Tensor.zeros((self.batch_size, 13), dtype=dtypes.int32, device=self.device).realize()
      self.accept_packed_buf = Tensor.zeros((self.batch_size, packed_cols), dtype=dtypes.int32, device=self.device).realize()
      if self.tree_mode:
        self.accept_cmeta_buf = Tensor.zeros((self.batch_size, 4), dtype=dtypes.int32, device=self.device).realize()
      self._h_acc_params, self._p_acc_params = _alloc_pinned_np(self.dev, (self.batch_size, 13), np.int32)
      self._h_acc_packed, self._p_acc_packed = _alloc_pinned_np(self.dev, (self.batch_size, packed_cols), np.int32)
      self._d_acc_params = self.accept_params_buf.uop.buffer._buf
      self._d_acc_packed = self.accept_packed_buf.uop.buffer._buf
      self._hap_ptr, self._hap_nb = self._h_acc_params.ctypes.data, self._h_acc_params.nbytes
      self._hpak_ptr, self._hpak_nb = self._h_acc_packed.ctypes.data, self._h_acc_packed.nbytes
      ev = cuda.CUevent()
      check(cuda.cuCtxSetCurrent(self.dev.context))
      check(cuda.cuEventCreate(ctypes.byref(ev), getattr(cuda, "CU_EVENT_DISABLE_TIMING", 2)))
      self._ev_accept_done = ev
    assert self.accept_packed_buf is not None
    return self.accept_params_buf, self.accept_packed_buf

  def prepare_ple_prev(self, ple_prev_np: np.ndarray) -> None:
    """Enqueue ple_prev_buf HtoD on stream for GPU-resident PLE gather."""
    if self.ple_prev_buf is None or self._h_ple_prev is None:
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    self._h_ple_prev[:] = ple_prev_np.reshape(self.batch_size, self.ple_n_prev)
    check(cuda.cuMemcpyHtoDAsync_v2(self._d_ple_prev, self._hpp_ptr, self._hpp_nb, self.stream))

  def prepare_accept_params(self, accept_params_np: np.ndarray) -> None:
    """Populate and enqueue accept_params_buf HtoD before dgraph when zero-sync chaining."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self.ensure_accept_buffers()
    assert self._h_acc_params is not None
    check(cuda.cuCtxSetCurrent(self.dev.context))
    self._h_acc_params[:] = accept_params_np
    check(cuda.cuMemcpyHtoDAsync_v2(self._d_acc_params, self._hap_ptr, self._hap_nb, self.stream))

  def _launch_verify_graphs(
    self,
    verify_pre_jit,
    verify_post_jit,
    slot_ids: list[int],
    cand_toks_arr: np.ndarray | None,
    seq_positions: list[int],
    prev_slots: list[int],
    ple_lookup_fn,
    gdn_prev_meta: np.ndarray | None = None,
    ple_lookup_into_fn=None,
    meta_preloaded: bool = False,
    tree_meta: np.ndarray | None = None,
    vpre_already_launched: bool = False,
    resident_ple: bool = False,
    ple_prev_arr: np.ndarray | None = None,
    copy_cand_back: bool = False,
  ) -> tuple[float, float]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    B = self.batch_size
    assert len(slot_ids) == B and len(seq_positions) == B and len(prev_slots) == B
    if not (vpre_already_launched and copy_cand_back):
      assert cand_toks_arr is not None and cand_toks_arr.shape == (B, self.t_v)
    use_res_ple = bool(resident_ple and self.ple_n_prev > 0 and self.ple_prev_buf is not None)
    if self.tree_mode:
      assert self.tree_meta_buf is not None
      vpre_args = (self.cand_toks_buf, self.verify_meta_buf, self.gdn_prev_meta_buf, self.tree_meta_buf, self.mid_hx_buf)
      if use_res_ple:
        vpost_args = (
          self.mid_hx_buf, self.cand_toks_buf, self.ple_prev_buf, self.verify_meta_buf,
          self.gdn_prev_meta_buf, self.tree_meta_buf,
          self.v_taps_bf16_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf,
        )
      else:
        vpost_args = (
          self.mid_hx_buf, self.ple_raw_buf, self.verify_meta_buf, self.gdn_prev_meta_buf, self.tree_meta_buf,
          self.v_taps_bf16_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf,
        )
    else:
      vpre_args = (self.cand_toks_buf, self.verify_meta_buf, self.gdn_prev_meta_buf, self.mid_hx_buf)
      if use_res_ple:
        vpost_args = (
          self.mid_hx_buf, self.cand_toks_buf, self.ple_prev_buf, self.verify_meta_buf,
          self.gdn_prev_meta_buf,
          self.v_taps_bf16_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf,
        )
      else:
        vpost_args = (
          self.mid_hx_buf, self.ple_raw_buf, self.verify_meta_buf, self.gdn_prev_meta_buf,
          self.v_taps_bf16_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf,
        )
    if vpre_already_launched:
      assert self.gexec_verify_pre is not None
      t0 = time.perf_counter()
      ple_in_place = False
      ple_raw_np = None
      if not copy_cand_back and cand_toks_arr is not None:
        self._h_cand[:] = cand_toks_arr if cand_toks_arr.dtype == np.int32 else cand_toks_arr.astype(np.int32, copy=False)
      if not use_res_ple:
        if ple_lookup_into_fn is not None:
          ple_in_place = bool(ple_lookup_into_fn(self._h_cand, self._h_ple))
        else:
          ple_raw_np = ple_lookup_fn(self._h_cand)
      t1 = time.perf_counter()
    else:
      if not meta_preloaded:
        check(cuda.cuCtxSetCurrent(self.dev.context))
        self.prepare_meta(slot_ids, seq_positions, prev_slots, gdn_prev_meta=gdn_prev_meta, tree_meta=tree_meta)
        if use_res_ple and ple_prev_arr is not None:
          self.prepare_ple_prev(ple_prev_arr)
      else:
        if self.tree_mode and tree_meta is not None and self._h_tmeta is not None:
          assert tree_meta.shape == (B, self.t_v, 4)
          self._h_tmeta[:] = tree_meta if tree_meta.dtype == np.int32 else tree_meta.astype(np.int32, copy=False)
          check(cuda.cuMemcpyHtoDAsync_v2(self._d_tmeta, self._ht_ptr, self._ht_nb, self.stream))
        if use_res_ple and ple_prev_arr is not None:
          self.prepare_ple_prev(ple_prev_arr)

      assert cand_toks_arr is not None
      self._h_cand[:] = cand_toks_arr if cand_toks_arr.dtype == np.int32 else cand_toks_arr.astype(np.int32, copy=False)

      t0 = time.perf_counter()
      check(cuda.cuMemcpyHtoDAsync_v2(self._d_cand, self._hc_ptr, self._hc_nb, self.stream))

      ple_in_place = False
      ple_raw_np = None
      if self.gexec_verify_pre is None:
        if self.warmup_calls < 2:
          verify_pre_jit(*vpre_args)
          self.dev.synchronize()
          if not use_res_ple:
            if ple_lookup_into_fn is not None:
              ple_in_place = bool(ple_lookup_into_fn(self._h_cand, self._h_ple))
            else:
              ple_raw_np = ple_lookup_fn(self._h_cand)
        else:
          self.gexec_verify_pre, self.num_nodes_vpre, s_vp = _capture_strip_and_instantiate(
            self.dev, self.stream, lambda: verify_pre_jit(*vpre_args),
          )
          self._captured_jits.append(verify_pre_jit)
          self.num_stripped_nodes += s_vp
          check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
          if not use_res_ple:
            cuda.cuStreamQuery(self.stream)
            if ple_lookup_into_fn is not None:
              ple_in_place = bool(ple_lookup_into_fn(self._h_cand, self._h_ple))
            else:
              ple_raw_np = ple_lookup_fn(self._h_cand)
      else:
        check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
        if not use_res_ple:
          cuda.cuStreamQuery(self.stream)
          if ple_lookup_into_fn is not None:
            ple_in_place = bool(ple_lookup_into_fn(self._h_cand, self._h_ple))
          else:
            ple_raw_np = ple_lookup_fn(self._h_cand)
      t1 = time.perf_counter()

    if (not use_res_ple) and self.num_ple_heads > 0:
      if ple_in_place:
        check(cuda.cuMemcpyHtoDAsync_v2(self._d_ple, self._hp_ptr, self._hp_nb, self.stream))
      elif ple_raw_np is not None:
        if ple_raw_np.ctypes.data != self._hp_ptr:
          self._h_ple[:] = ple_raw_np.reshape(self._h_ple.shape)
        check(cuda.cuMemcpyHtoDAsync_v2(self._d_ple, self._hp_ptr, self._hp_nb, self.stream))

    if self.gexec_verify_post is None:
      if self.warmup_calls < 2:
        verify_post_jit(*vpost_args)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec_verify_post, self.num_nodes_vpost, s_vo = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: verify_post_jit(*vpost_args),
        )
        self._captured_jits.append(verify_post_jit)
        self.num_stripped_nodes += s_vo
        check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))
    return t0, t1

  def step(
    self,
    verify_pre_jit,
    verify_post_jit,
    slot_ids: list[int],
    cand_toks_arr: np.ndarray,
    seq_positions: list[int],
    prev_slots: list[int],
    ple_lookup_fn,
    gdn_prev_meta: np.ndarray | None = None,
    ple_lookup_into_fn=None,
    copy_outputs: bool = True,
    meta_preloaded: bool = False,
    on_vpost_launched=None,
    tree_meta: np.ndarray | None = None,
    resident_ple: bool = False,
    ple_prev_arr: np.ndarray | None = None,
  ) -> tuple[np.ndarray, np.ndarray, Tensor, dict[str, float]]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    B = self.batch_size
    t0, t1 = self._launch_verify_graphs(
      verify_pre_jit, verify_post_jit, slot_ids, cand_toks_arr, seq_positions, prev_slots, ple_lookup_fn,
      gdn_prev_meta=gdn_prev_meta, ple_lookup_into_fn=ple_lookup_into_fn, meta_preloaded=meta_preloaded,
      tree_meta=tree_meta, resident_ple=resident_ple, ple_prev_arr=ple_prev_arr,
    )

    check(cuda.cuMemcpyDtoHAsync_v2(self._htv_ptr, self._d_vtopv, self._htv_nb, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._hti_ptr, self._d_vtopi, self._hti_nb, self.stream))
    if on_vpost_launched is not None:
      cuda.cuStreamQuery(self.stream)
      on_vpost_launched()
    check(cuda.cuStreamSynchronize(self.stream))
    t2 = time.perf_counter()

    if copy_outputs:
      topv = self._h_vtopv.reshape(B, self.t_v, self.top_k_out).copy()
      topi = self._h_vtopi.reshape(B, self.t_v, self.top_k_out).copy()
    else:
      topv = self._h_vtopv.reshape(B, self.t_v, self.top_k_out)
      topi = self._h_vtopi.reshape(B, self.t_v, self.top_k_out)
    return topv, topi, self.v_taps_bf16_buf, {
      "ple_overlap_s": t1 - t0,
      "verify_post_s": t2 - t1,
      "verify_s": t2 - t0,
    }

  def step_device_accept(
    self,
    verify_pre_jit,
    verify_post_jit,
    accept_graph,
    slot_ids: list[int],
    cand_toks_arr: np.ndarray | None,
    seq_positions: list[int],
    prev_slots: list[int],
    accept_params_np: np.ndarray,
    ple_lookup_fn,
    run_ingest_dev_fn,
    gdn_prev_meta: np.ndarray | None = None,
    ple_lookup_into_fn=None,
    meta_preloaded: bool = False,
    on_vpost_launched=None,
    tree_meta: np.ndarray | None = None,
    run_tree_commit_dev_fn=None,
    vpre_already_launched: bool = False,
    resident_ple: bool = False,
    ple_prev_arr: np.ndarray | None = None,
    copy_cand_back: bool = False,
    acc_params_preloaded: bool = False,
  ) -> tuple[np.ndarray, Tensor, dict[str, float]]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self.ensure_accept_buffers()
    t0, t1 = self._launch_verify_graphs(
      verify_pre_jit, verify_post_jit, slot_ids, cand_toks_arr, seq_positions, prev_slots, ple_lookup_fn,
      gdn_prev_meta=gdn_prev_meta, ple_lookup_into_fn=ple_lookup_into_fn, meta_preloaded=meta_preloaded,
      tree_meta=tree_meta, vpre_already_launched=vpre_already_launched,
      resident_ple=resident_ple, ple_prev_arr=ple_prev_arr, copy_cand_back=copy_cand_back,
    )
    assert self._h_acc_params is not None and self._h_acc_packed is not None and self._ev_accept_done is not None
    if not acc_params_preloaded:
      self._h_acc_params[:] = accept_params_np
      check(cuda.cuMemcpyHtoDAsync_v2(self._d_acc_params, self._hap_ptr, self._hap_nb, self.stream))
    accept_graph.run()
    check(cuda.cuMemcpyDtoHAsync_v2(self._hpak_ptr, self._d_acc_packed, self._hpak_nb, self.stream))
    if copy_cand_back:
      check(cuda.cuMemcpyDtoHAsync_v2(self._hc_ptr, self._d_cand, self._hc_nb, self.stream))
    check(cuda.cuEventRecord(self._ev_accept_done, self.stream))
    if run_tree_commit_dev_fn is not None:
      run_tree_commit_dev_fn()
    run_ingest_dev_fn()
    cuda.cuStreamQuery(self.stream)
    if on_vpost_launched is not None:
      on_vpost_launched()
    check(cuda.cuEventSynchronize(self._ev_accept_done))
    t2 = time.perf_counter()
    return self._h_acc_packed, self.v_taps_bf16_buf, {
      "ple_overlap_s": t1 - t0,
      "verify_post_s": t2 - t1,
      "verify_s": t2 - t0,
    }

  def read_vlogits(self) -> np.ndarray:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    if self._h_vlogits is None:
      self._h_vlogits, self._p_vlogits = _alloc_pinned_np(self.dev, (self.bt, self.vocab_size), np.float32)
    check(cuda.cuMemcpyDtoHAsync_v2(
      self._h_vlogits.ctypes.data, self.v_logits_buf.uop.buffer._buf, self._h_vlogits.nbytes, self.stream,
    ))
    check(cuda.cuStreamSynchronize(self.stream))
    return self._h_vlogits.reshape(self.batch_size, self.t_v, self.vocab_size).copy()

  def close(self) -> None:
    _sync_stream_safe(getattr(self, "dev", None), getattr(self, "stream", None))
    from tinygrad.runtime.autogen import cuda
    dev = getattr(self, "dev", None)
    for attr in ("gexec_verify_pre", "gexec_verify_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          if dev is not None:
            cuda.cuCtxSetCurrent(dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    if hasattr(self, "_captured_jits"):
      self._captured_jits.clear()
    if getattr(self, "_ev_accept_done", None) is not None:
      try:
        if dev is not None:
          cuda.cuCtxSetCurrent(dev.context)
        cuda.cuEventDestroy_v2(self._ev_accept_done)
      except Exception:
        pass
      self._ev_accept_done = None
    self._h_cand = None
    self._h_vmeta = None
    self._h_gpmeta = None
    self._h_tmeta = None
    self._h_ple = None
    self._h_ple_prev = None
    self._h_vtopv = None
    self._h_vtopi = None
    self._h_vlogits = None
    self._h_acc_params = None
    self._h_acc_packed = None
    self.accept_cmeta_buf = None
    self.ple_prev_buf = None
    for p_attr in (
      "_p_cand", "_p_vmeta", "_p_gpmeta", "_p_tmeta", "_p_ple", "_p_ple_prev", "_p_vtopv", "_p_vtopi", "_p_vlogits",
      "_p_acc_params", "_p_acc_packed",
    ):
      _free_pinned_ptr(dev, getattr(self, p_attr, None))
      setattr(self, p_attr, None)

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass
