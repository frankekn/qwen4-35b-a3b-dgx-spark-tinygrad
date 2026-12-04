"""獨立的 tinygrad CUDA 編譯輔助與單次 cuGraphLaunch 解碼／Prefill 圖執行器。

僅依賴標準 upstream tinygrad API，不匯入 tinygrad.llm.* 私有分支模組。
"""

from __future__ import annotations

import ctypes
import functools
import time

import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import prod
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.uop.ops import Ops


@functools.cache
def _cuda_target_cached(device: str | tuple[str, ...] | None) -> str | None:
  if not isinstance(device, str) or device.split(":")[0] != "CUDA":
    return None
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    return dev.arch if isinstance(dev.renderer, CUDARenderer) else None


def _as_contig(x: Tensor, dt: DType | None = None) -> Tensor:
  """對已連續的 BUFFER/AFTER/PARAM/ALLOC 張量做零複製檢視，避免多餘 copy kernel。"""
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


@functools.cache
def _cuda_arch_a_compiler(device: str):
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    return type(dev.renderer.compiler)(f"{dev.arch}a")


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
  """在 stream 上捕獲 CUDA Graph，保存並還原 timeline，剝除 MEM_OP 節點並重連依賴邊。"""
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
  check(cuda.cuStreamBeginCapture_v2(stream, cuda.CU_STREAM_CAPTURE_MODE_RELAXED))
  launch_cb()
  check(cuda.cuStreamEndCapture(stream, ctypes.byref(graph)))
  if has_tl and tl_view is not None:
    for idx_b, bv in enumerate(saved_tl):
      tl_view[idx_b] = bv

  num = ctypes.c_size_t(0)
  check(cuda.cuGraphGetNodes(graph, None, ctypes.byref(num)))
  nodes = (cuda.CUgraphNode * num.value)()
  check(cuda.cuGraphGetNodes(graph, nodes, ctypes.byref(num)))
  keep_types = (cuda.CU_GRAPH_NODE_TYPE_KERNEL, cuda.CU_GRAPH_NODE_TYPE_MEMCPY, cuda.CU_GRAPH_NODE_TYPE_MEMSET)
  kept = 0
  stripped = 0
  for i in range(num.value):
    nt = cuda.CUgraphNodeType()
    check(cuda.cuGraphNodeGetType(nodes[i], ctypes.byref(nt)))
    if nt.value in keep_types:
      kept += 1
    else:
      stripped += 1
      n_in, n_out = ctypes.c_size_t(0), ctypes.c_size_t(0)
      check(cuda.cuGraphNodeGetDependencies(nodes[i], None, ctypes.byref(n_in)))
      check(cuda.cuGraphNodeGetDependentNodes(nodes[i], None, ctypes.byref(n_out)))
      if n_in.value > 0 and n_out.value > 0:
        in_arr = (cuda.CUgraphNode * n_in.value)()
        out_arr = (cuda.CUgraphNode * n_out.value)()
        check(cuda.cuGraphNodeGetDependencies(nodes[i], in_arr, ctypes.byref(n_in)))
        check(cuda.cuGraphNodeGetDependentNodes(nodes[i], out_arr, ctypes.byref(n_out)))
        pairs_from = (cuda.CUgraphNode * (n_in.value * n_out.value))()
        pairs_to = (cuda.CUgraphNode * (n_in.value * n_out.value))()
        p_idx = 0
        for a in range(n_in.value):
          for b in range(n_out.value):
            pairs_from[p_idx] = in_arr[a]
            pairs_to[p_idx] = out_arr[b]
            p_idx += 1
        check(cuda.cuGraphAddDependencies(graph, pairs_from, pairs_to, p_idx))
      check(cuda.cuGraphDestroyNode(nodes[i]))

  check(cuda.cuGraphInstantiate_v2(ctypes.byref(gexec), graph, None, None, 0))
  check(cuda.cuGraphDestroy(graph))
  return gexec, kept, stripped


def _alloc_pinned_np(dev, shape: tuple[int, ...], dtype) -> tuple[np.ndarray, ctypes.c_void_p]:
  """以 cuMemHostAlloc 配置頁鎖定主機緩衝並包成 NumPy 檢視，確保 H2D/D2H 真非同步。"""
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


def _free_pinned_ptr(dev, ptr: ctypes.c_void_p | None) -> None:
  if ptr is None or not ptr.value:
    return
  try:
    from tinygrad.runtime.autogen import cuda
    cuda.cuCtxSetCurrent(dev.context)
    cuda.cuMemFreeHost(ptr)
  except Exception:
    pass


class Qwen4DecodeGraphRunner:
  """捕獲靜態 B=1 T=1 TinyJit 解碼步為單一或雙段重疊 CUDA Graph（Layer 0 與 NVMe PLE 平行）。"""

  def __init__(self, device: str, hidden_size: int, vocab_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, top_k_out: int = 64):
    self.device = device
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.top_k_out = int(top_k_out)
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

    self.gexec = None
    self.gexec_pre = None
    self.gexec_post = None
    self.warmup_calls = 0
    self.num_graph_nodes = 0
    self.num_graph_nodes_pre = 0
    self.num_graph_nodes_post = 0
    self.num_stripped_nodes = 0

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

  def read_topk(self) -> tuple[np.ndarray, np.ndarray]:
    """Return latest GPU-extracted sorted top-K (vals [K], idx [K]) without extra GPU sync."""
    return self._h_topv[0].copy(), self._h_topi[0].copy()

  def step_overlapped(self, jit_pre, jit_post, emb_f32_np: np.ndarray, ple_fetch_cb,
                      seq_pos: int, return_logits: bool = False, slot_id: int = 0) -> tuple[int, np.ndarray | None, float, float]:
    """雙段重疊解碼：先送出 Graph A (Layer 0) 並立即刷 doorbell，同時於 CPU 跑 io_uring NVMe PLE，再送 Graph B。"""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, seq_pos, slot_id=slot_id)
    if self.gexec_pre is None or self.gexec_post is None:
      if self.warmup_calls < 2:
        jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec_pre, n_pre, s_pre = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf),
        )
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
    self._h_emb = None
    self._h_ple = None
    self._h_pos = None
    self._h_out = None
    self._h_topv = None
    self._h_topi = None
    for attr in ("_p_emb", "_p_ple", "_p_pos", "_p_out", "_p_topv", "_p_topi"):
      _free_pinned_ptr(self.dev, getattr(self, attr, None))
      setattr(self, attr, None)


class Qwen4PrefillGraphRunner:
  """捕獲靜態 B=1 T=T_CHUNK TinyJit Prefill 分塊為單一 CUDA Graph，支援雙槽頁鎖定非同步管線。"""

  def __init__(self, device: str, t_chunk: int, hidden_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, save_chunk_hx: bool = False):
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self.device = device
    self.t_chunk = int(t_chunk)
    self.hidden_size = int(hidden_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.save_chunk_hx = bool(save_chunk_hx)
    self.dev = Device[device]
    self.stream = self.dev.streams[0]

    ple_rows = self.t_chunk * max(self.num_ple_heads, 1)
    self.emb_buf = Tensor.zeros((1, self.t_chunk, self.hidden_size), dtype=dtypes.float32, device=device).realize()
    self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
    self.pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
    self.last_hx_buf = Tensor.zeros((1, 1, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
    self.chunk_hx_buf = (
      Tensor.zeros((1, self.t_chunk, self.hc_count * self.hidden_size), dtype=dtypes.float32, device=device).realize()
      if self.save_chunk_hx else None
    )

    self._h_emb: list[np.ndarray] = []
    self._p_emb: list[ctypes.c_void_p | None] = []
    self._h_ple: list[np.ndarray] = []
    self._p_ple: list[ctypes.c_void_p | None] = []
    self._h_pos: list[np.ndarray] = []
    self._p_pos: list[ctypes.c_void_p | None] = []
    self._slot_has_ple: list[bool] = [False, False]
    self._slot_n_valid: list[int] = [0, 0]
    self._slot_in_use: list[bool] = [False, False]
    self._slot_events: list[object] = []

    check(cuda.cuCtxSetCurrent(self.dev.context))
    for _ in range(2):
      he, pe = _alloc_pinned_np(self.dev, (1, self.t_chunk, self.hidden_size), np.float32)
      hp, pp = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
      hpos, ppos = _alloc_pinned_np(self.dev, (4,), np.int32)
      ev = cuda.CUevent()
      check(cuda.cuEventCreate(ctypes.byref(ev), cuda.CU_EVENT_DISABLE_TIMING))
      self._h_emb.append(he)
      self._p_emb.append(pe)
      self._h_ple.append(hp)
      self._p_ple.append(pp)
      self._h_pos.append(hpos)
      self._p_pos.append(ppos)
      self._slot_events.append(ev)

    self._in_flight = False
    self.gexec = None
    self.warmup_calls = 0
    self.num_graph_nodes = 0
    self.num_stripped_nodes = 0

  @property
  def is_captured(self) -> bool:
    return self.gexec is not None

  def stage_slot(self, slot: int, emb_f32_np: np.ndarray, ple_raw_u8_np: np.ndarray | None,
                 start_pos: int, n_valid: int, slot_id: int = 0) -> None:
    """填入指定的頁鎖定槽位（若該槽位前次 H2D 尚未完成，先同步該槽位事件）。"""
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

    hpos = self._h_pos[slot]
    hpos[0] = int(start_pos)
    hpos[1] = int(n_valid)
    hpos[2] = int(slot_id)
    hpos[3] = 0

  def launch_slot(self, jit_fn, slot: int) -> None:
    """將已備妥的槽位非同步送入 GPU stream（暖身階段同步執行，圖捕獲後全非同步重疊；僅拷貝 n_valid 有效列）。"""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    n_valid = self._slot_n_valid[slot]
    he = self._h_emb[slot]
    hpos = self._h_pos[slot]
    emb_bytes = n_valid * self.hidden_size * 4
    check(cuda.cuMemcpyHtoDAsync_v2(self.emb_buf.uop.buffer._buf, he.ctypes.data, emb_bytes, self.stream))
    if self._slot_has_ple[slot]:
      hp = self._h_ple[slot]
      ple_bytes = n_valid * self.num_ple_heads * self.ple_row_bytes
      check(cuda.cuMemcpyHtoDAsync_v2(self.ple_raw_buf.uop.buffer._buf, hp.ctypes.data, ple_bytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, hpos.ctypes.data, 16, self.stream))

    args = (
      (self.emb_buf, self.ple_raw_buf, self.pos_buf, self.last_hx_buf, self.chunk_hx_buf)
      if self.chunk_hx_buf is not None
      else (self.emb_buf, self.ple_raw_buf, self.pos_buf, self.last_hx_buf)
    )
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
    """等待所有非同步 Prefill 分塊完成並回傳 last_hx_buf。"""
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
    from tinygrad.runtime.autogen import cuda
    if self.gexec is not None:
      try:
        cuda.cuCtxSetCurrent(self.dev.context)
        cuda.cuGraphExecDestroy(self.gexec)
      except Exception:
        pass
      self.gexec = None
    for ev in self._slot_events:
      try:
        cuda.cuCtxSetCurrent(self.dev.context)
        cuda.cuEventDestroy_v2(ev)
      except Exception:
        pass
    self._slot_events.clear()
    self._h_emb.clear()
    self._h_ple.clear()
    self._h_pos.clear()
    for plist in (self._p_emb, self._p_ple, self._p_pos):
      for p in plist:
        _free_pinned_ptr(self.dev, p)
      plist.clear()


class Qwen4MTPGraphRunner:
  """3-graph overlapped CUDA Graph runner for Qwen4-35B-A3B 1-layer Hybrid MTP speculative decoding.

  Graph 1 (gexec_draft): MTP KV sync (n_valid=1..T_v true main_hyper_x) + K-step draft -> cand_toks[0..K].
  Graph 2 (gexec_verify_pre): Target Layer 0 on T_v tokens, overlapped with CPU O_DIRECT PLE lookup.
  Graph 3 (gexec_verify_post): Target Layers 1..N-1 + final_hc + lossless bf16x LM Head + batch argmax.
  """

  def __init__(self, device: str, hidden_size: int, hc_count: int = 4, k_draft: int = 3,
               num_ple_heads: int = 16, ple_row_bytes: int = 132, vocab_size: int = 0):
    assert k_draft >= 1
    self.device = device
    self.hidden_size = int(hidden_size)
    self.hc_count = int(hc_count)
    self.hyper_dim = self.hc_count * self.hidden_size
    self.k_draft = int(k_draft)
    self.t_v = self.k_draft + 1
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.vocab_size = int(vocab_size)
    self.dev = Device[device]
    self.stream = self.dev.streams[0]

    ple_rows = self.t_v * max(self.num_ple_heads, 1)
    self.v_hyper_x_buf = Tensor.zeros((self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
    self.mtp_in_toks_buf = Tensor.zeros((self.t_v,), dtype=dtypes.int32, device=device).realize()
    self.cand_toks_buf = Tensor.zeros((self.t_v,), dtype=dtypes.int32, device=device).realize()
    self.mid_hx_buf = Tensor.zeros((1, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
    self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
    self.v_toks_buf = Tensor.zeros((self.t_v,), dtype=dtypes.int32, device=device).realize()
    self.v_logits_buf = (
      Tensor.zeros((self.t_v, self.vocab_size), dtype=dtypes.float32, device=device).realize()
      if self.vocab_size > 0 else None
    )
    self.pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
    self.mtp_sync_pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
    self.mtp_step_pos_bufs = [
      Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
      for _ in range(self.k_draft - 1)
    ]

    self._h_seed_hx, self._p_seed_hx = _alloc_pinned_np(self.dev, (self.hyper_dim,), np.float32)
    self._h_mtp_in, self._p_mtp_in = _alloc_pinned_np(self.dev, (self.t_v,), np.int32)
    self._h_cand, self._p_cand = _alloc_pinned_np(self.dev, (self.t_v,), np.int32)
    self._h_vtoks, self._p_vtoks = _alloc_pinned_np(self.dev, (self.t_v,), np.int32)
    self._h_vlogits: np.ndarray | None = None
    self._p_vlogits: ctypes.c_void_p | None = None
    if self.vocab_size > 0:
      self._h_vlogits, self._p_vlogits = _alloc_pinned_np(self.dev, (self.t_v, self.vocab_size), np.float32)
    self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
    self._h_pos, self._p_pos = _alloc_pinned_np(self.dev, (4,), np.int32)
    self._h_sync_pos, self._p_sync_pos = _alloc_pinned_np(self.dev, (4,), np.int32)
    self._h_step_pos: list[tuple[np.ndarray, ctypes.c_void_p]] = [
      _alloc_pinned_np(self.dev, (4,), np.int32) for _ in range(self.k_draft - 1)
    ]

    self.gexec_draft = None
    self.gexec_verify_pre = None
    self.gexec_verify_post = None
    self.warmup_calls = 0
    self.num_nodes_draft = 0
    self.num_nodes_vpre = 0
    self.num_nodes_vpost = 0
    self.num_stripped_nodes = 0

  @property
  def is_captured(self) -> bool:
    return (
      self.gexec_draft is not None
      and self.gexec_verify_pre is not None
      and self.gexec_verify_post is not None
    )

  def seed(self, last_hyper_x_np: np.ndarray) -> None:
    """Copy prefill last token's 4-stream hyper_x [8192] into v_hyper_x_buf[0]."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    check(cuda.cuCtxSetCurrent(self.dev.context))
    self._h_seed_hx[:] = last_hyper_x_np.reshape(self.hyper_dim)
    check(cuda.cuMemcpyHtoDAsync_v2(
      self.v_hyper_x_buf.uop.buffer._buf, self._h_seed_hx.ctypes.data, self._h_seed_hx.nbytes, self.stream,
    ))
    check(cuda.cuStreamSynchronize(self.stream))

  def step(
    self,
    draft_jit,
    verify_pre_jit,
    verify_post_jit,
    seq_pos: int,
    prev_slot: int,
    mtp_base_pos: int,
    prev_emitted: list[int],
    ple_lookup_fn,
  ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run one 3-graph overlapped MTP draft + PLE + T_v verify step."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    n_emit = len(prev_emitted)
    assert 1 <= n_emit <= self.t_v
    check(cuda.cuCtxSetCurrent(self.dev.context))

    # 1. Stage H2D inputs for g_draft & verify pos_buf
    self._h_mtp_in.fill(0)
    for j, tid in enumerate(prev_emitted):
      self._h_mtp_in[j] = int(tid)
    self._h_sync_pos[0] = int(mtp_base_pos)
    self._h_sync_pos[1] = int(n_emit)
    self._h_sync_pos[2] = 0
    self._h_sync_pos[3] = 0
    self._h_pos[0] = int(seq_pos)
    self._h_pos[1] = self.t_v
    self._h_pos[2] = int(prev_slot)
    self._h_pos[3] = 0

    check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_in_toks_buf.uop.buffer._buf, self._h_mtp_in.ctypes.data, self._h_mtp_in.nbytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_sync_pos_buf.uop.buffer._buf, self._h_sync_pos.ctypes.data, 16, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, self._h_pos.ctypes.data, 16, self.stream))
    for idx_k in range(self.k_draft - 1):
      arr_sp, _ = self._h_step_pos[idx_k]
      arr_sp[0] = int(mtp_base_pos) + n_emit + idx_k
      arr_sp[1] = 1
      arr_sp[2] = 0
      arr_sp[3] = 0
      check(cuda.cuMemcpyHtoDAsync_v2(self.mtp_step_pos_bufs[idx_k].uop.buffer._buf, arr_sp.ctypes.data, 16, self.stream))

    draft_args = (self.v_hyper_x_buf, self.mtp_in_toks_buf, self.cand_toks_buf, self.mtp_sync_pos_buf, *self.mtp_step_pos_bufs)
    vpre_args = (self.cand_toks_buf, self.pos_buf, self.mid_hx_buf)
    if self.v_logits_buf is not None:
      vpost_args = (self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.v_hyper_x_buf, self.v_toks_buf, self.v_logits_buf)
    else:
      vpost_args = (self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.v_hyper_x_buf, self.v_toks_buf)

    t0 = time.perf_counter()
    if self.gexec_draft is None:
      if self.warmup_calls < 2:
        draft_jit(*draft_args)
        self.dev.synchronize()
      else:
        self.gexec_draft, self.num_nodes_draft, s_d = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: draft_jit(*draft_args),
        )
        self.num_stripped_nodes = s_d
        check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_cand.ctypes.data, self.cand_toks_buf.uop.buffer._buf, self._h_cand.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t1 = time.perf_counter()
    cand = self._h_cand.copy()

    # 2. Launch Layer 0 (verify_pre) on GPU overlapped with O_DIRECT PLE lookup on CPU
    if self.gexec_verify_pre is None:
      if self.warmup_calls < 2:
        verify_pre_jit(*vpre_args)
        ple_raw_np = ple_lookup_fn(cand.tolist())
        self.dev.synchronize()
      else:
        self.gexec_verify_pre, self.num_nodes_vpre, s_vp = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: verify_pre_jit(*vpre_args),
        )
        self.num_stripped_nodes += s_vp
        check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
        cuda.cuStreamQuery(self.stream)
        ple_raw_np = ple_lookup_fn(cand.tolist())
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
      cuda.cuStreamQuery(self.stream)
      ple_raw_np = ple_lookup_fn(cand.tolist())
    t2 = time.perf_counter()

    # 3. H2D copy PLE rows and launch Layers 1..N-1 + LM head (verify_post)
    if ple_raw_np is not None and self.num_ple_heads > 0:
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
        self.num_stripped_nodes += s_vo
        check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_vtoks.ctypes.data, self.v_toks_buf.uop.buffer._buf, self._h_vtoks.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t3 = time.perf_counter()

    return cand, self._h_vtoks.copy(), {
      "draft_s": t1 - t0,
      "ple_overlap_s": t2 - t1,
      "verify_post_s": t3 - t2,
      "step_s": t3 - t0,
    }

  def read_vlogits(self) -> np.ndarray:
    """Copy target verify logits [T_v, vocab_size] from GPU for lossless speculative sampling."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert self.v_logits_buf is not None and self._h_vlogits is not None
    check(cuda.cuCtxSetCurrent(self.dev.context))
    check(cuda.cuMemcpyDtoHAsync_v2(
      self._h_vlogits.ctypes.data, self.v_logits_buf.uop.buffer._buf, self._h_vlogits.nbytes, self.stream,
    ))
    check(cuda.cuStreamSynchronize(self.stream))
    return self._h_vlogits.copy()

  def close(self) -> None:
    from tinygrad.runtime.autogen import cuda
    for attr in ("gexec_draft", "gexec_verify_pre", "gexec_verify_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          cuda.cuCtxSetCurrent(self.dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    for p_attr in ("_p_seed_hx", "_p_mtp_in", "_p_cand", "_p_vtoks", "_p_vlogits", "_p_ple", "_p_pos", "_p_sync_pos"):
      _free_pinned_ptr(self.dev, getattr(self, p_attr, None))
      setattr(self, p_attr, None)
    for _, p in self._h_step_pos:
      _free_pinned_ptr(self.dev, p)
    self._h_step_pos.clear()


class Qwen4BatchDecodeGraphRunner:
  """捕獲靜態 B>=1 T=1 多路異質位置解碼步為單一或雙段重疊 CUDA Graph（支援 batch_meta 動態槽位映射與 GPU Top-K）。"""

  def __init__(self, device: str, batch_size: int, hidden_size: int, vocab_size: int, hc_count: int = 4,
               num_ple_heads: int = 16, ple_row_bytes: int = 72, batch_meta: bool = False, top_k_out: int = 64):
    self.device = device
    self.batch_size = int(batch_size)
    assert self.batch_size >= 1
    self.hidden_size = int(hidden_size)
    self.vocab_size = int(vocab_size)
    self.hc_count = int(hc_count)
    self.num_ple_heads = int(num_ple_heads)
    self.ple_row_bytes = int(ple_row_bytes)
    self.batch_meta = bool(batch_meta)
    self.top_k_out = int(top_k_out)
    self.dev = Device[device]
    self.stream = self.dev.streams[0]

    ple_rows = self.batch_size * max(self.num_ple_heads, 1)
    pos_shape = (self.batch_size, 4) if self.batch_meta else (max(self.batch_size, 4),)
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

    self.gexec = None
    self.gexec_pre = None
    self.gexec_post = None
    self.warmup_calls = 0
    self.num_graph_nodes = 0
    self.num_graph_nodes_pre = 0
    self.num_graph_nodes_post = 0
    self.num_stripped_nodes = 0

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
    if self.batch_meta:
      sids = list(range(self.batch_size)) if slot_ids is None else slot_ids
      assert len(sids) == self.batch_size
      for b in range(self.batch_size):
        p = int(slot_positions[b])
        self._h_pos[b, 0] = p
        self._h_pos[b, 1] = 1 if p >= 0 else 0
        self._h_pos[b, 2] = int(sids[b])
        self._h_pos[b, 3] = 0
    else:
      for b, p in enumerate(slot_positions):
        self._h_pos[b] = int(p)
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
    """雙段重疊多路解碼：先送出 Graph A (Layer 0) 並立即刷 doorbell，同時於 CPU 跑多路 io_uring NVMe PLE，再送 Graph B。"""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self._upload_emb_pos(emb_f32_np, slot_positions, slot_ids=slot_ids)
    if self.gexec_pre is None or self.gexec_post is None:
      if self.warmup_calls < 2:
        jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf)
        t_p0 = time.perf_counter()
        ple_raw_np = ple_fetch_cb()
        t_p1 = time.perf_counter()
        self._upload_ple(ple_raw_np)
        jit_post(self.mid_hx_buf, self.ple_raw_buf, self.pos_buf, self.logits_buf, self.top_vals_buf, self.top_idx_buf)
        self.dev.synchronize()
        self.warmup_calls += 1
      else:
        self.gexec_pre, n_pre, s_pre = _capture_strip_and_instantiate(
          self.dev, self.stream,
          lambda: jit_pre(self.emb_buf, self.pos_buf, self.mid_hx_buf),
        )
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
    self._h_emb = None
    self._h_ple = None
    self._h_pos = None
    self._h_topv = None
    self._h_topi = None
    for attr in ("_p_emb", "_p_ple", "_p_pos", "_p_topv", "_p_topi"):
      _free_pinned_ptr(self.dev, getattr(self, attr, None))
      setattr(self, attr, None)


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
  ):
    assert batch_size >= 1 and k_draft >= 1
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
    self.dev = Device[device]
    self.stream = self.dev.streams[0]

    ple_rows = self.bt * max(self.num_ple_heads, 1)
    self.v_hyper_x_buf = Tensor.zeros((self.batch_size, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
    self.mtp_in_toks_buf = Tensor.zeros((self.batch_size, self.t_v), dtype=dtypes.int32, device=device).realize()
    self.cand_toks_buf = Tensor.zeros((self.batch_size, self.t_v), dtype=dtypes.int32, device=device).realize()
    self.mid_hx_buf = Tensor.zeros((self.batch_size, self.t_v, self.hyper_dim), dtype=dtypes.float32, device=device).realize()
    self.ple_raw_buf = Tensor.zeros((ple_rows, self.ple_row_bytes), dtype=dtypes.uint8, device=device).realize()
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
    self._h_vlogits, self._p_vlogits = _alloc_pinned_np(self.dev, (self.bt, self.vocab_size), np.float32)
    self._h_ple, self._p_ple = _alloc_pinned_np(self.dev, (ple_rows, self.ple_row_bytes), np.uint8)
    self._h_vmeta, self._p_vmeta = _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32)
    self._h_smeta, self._p_smeta = _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32)
    self._h_step_meta: list[tuple[np.ndarray, ctypes.c_void_p]] = [
      _alloc_pinned_np(self.dev, (self.batch_size, 4), np.int32) for _ in range(self.k_draft - 1)
    ]

    self.gexec_draft = None
    self.gexec_verify_pre = None
    self.gexec_verify_post = None
    self.warmup_calls = 0
    self.num_nodes_draft = 0
    self.num_nodes_vpre = 0
    self.num_nodes_vpost = 0
    self.num_stripped_nodes = 0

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
    vpost_args = (self.mid_hx_buf, self.ple_raw_buf, self.verify_meta_buf, self.v_hyper_x_buf, self.v_topv_buf, self.v_topi_buf, self.v_logits_buf)

    t0 = time.perf_counter()
    if self.gexec_draft is None:
      if self.warmup_calls < 2:
        draft_jit(*draft_args)
        self.dev.synchronize()
      else:
        self.gexec_draft, self.num_nodes_draft, s_d = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: draft_jit(*draft_args),
        )
        self.num_stripped_nodes = s_d
        check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_draft, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_cand.ctypes.data, self.cand_toks_buf.uop.buffer._buf, self._h_cand.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t1 = time.perf_counter()
    cand = self._h_cand.copy()

    # Overlap Layer 0 verify_pre on GPU with multi-slot O_DIRECT PLE lookup on CPU
    if self.gexec_verify_pre is None:
      if self.warmup_calls < 2:
        verify_pre_jit(*vpre_args)
        ple_raw_np = ple_lookup_fn(cand)
        self.dev.synchronize()
      else:
        self.gexec_verify_pre, self.num_nodes_vpre, s_vp = _capture_strip_and_instantiate(
          self.dev, self.stream, lambda: verify_pre_jit(*vpre_args),
        )
        self.num_stripped_nodes += s_vp
        check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
        cuda.cuStreamQuery(self.stream)
        ple_raw_np = ple_lookup_fn(cand)
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_pre, self.stream))
      cuda.cuStreamQuery(self.stream)
      ple_raw_np = ple_lookup_fn(cand)
    t2 = time.perf_counter()

    if ple_raw_np is not None and self.num_ple_heads > 0:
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
        self.num_stripped_nodes += s_vo
        check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec_verify_post, self.stream))

    # Persist updated v_hyper_x back to each active slot's persistent buffer
    for r in range(B):
      if int(seq_positions[r]) >= 0:
        sid = int(slot_ids[r])
        check(cuda.cuMemcpyDtoDAsync_v2(slots_base + sid * row_bytes, buf_base + r * row_bytes, row_bytes, self.stream))

    check(cuda.cuMemcpyDtoHAsync_v2(self._h_vtopv.ctypes.data, self.v_topv_buf.uop.buffer._buf, self._h_vtopv.nbytes, self.stream))
    check(cuda.cuMemcpyDtoHAsync_v2(self._h_vtopi.ctypes.data, self.v_topi_buf.uop.buffer._buf, self._h_vtopi.nbytes, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    t3 = time.perf_counter()

    topv = self._h_vtopv.reshape(B, self.t_v, self.top_k_out).copy()
    topi = self._h_vtopi.reshape(B, self.t_v, self.top_k_out).copy()
    return cand, topv, topi, {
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
    check(cuda.cuMemcpyDtoHAsync_v2(
      self._h_vlogits.ctypes.data, self.v_logits_buf.uop.buffer._buf, self._h_vlogits.nbytes, self.stream,
    ))
    check(cuda.cuStreamSynchronize(self.stream))
    return self._h_vlogits.reshape(self.batch_size, self.t_v, self.vocab_size).copy()

  def close(self) -> None:
    from tinygrad.runtime.autogen import cuda
    for attr in ("gexec_draft", "gexec_verify_pre", "gexec_verify_post"):
      g = getattr(self, attr, None)
      if g is not None:
        try:
          cuda.cuCtxSetCurrent(self.dev.context)
          cuda.cuGraphExecDestroy(g)
        except Exception:
          pass
        setattr(self, attr, None)
    for p_attr in ("_p_mtp_in", "_p_cand", "_p_vtopv", "_p_vtopi", "_p_vlogits", "_p_ple", "_p_vmeta", "_p_smeta"):
      _free_pinned_ptr(self.dev, getattr(self, p_attr, None))
      setattr(self, p_attr, None)
    for _, p in self._h_step_meta:
      _free_pinned_ptr(self.dev, p)
    self._h_step_meta.clear()
