"""Pure-tinygrad DFlash2 block-diffusion speculative drafter for Qwen4-35B-A3B on GB10 (sm_121a).

Zero PyTorch / SGLang / tinygrad.llm.* dependencies: uses only standard upstream tinygrad,
our sm_121a CUDA kernels (cuda_kernels_qwen4.py), MXFP8 quantizer (quant_sm121.py), and
CUDA Graph capture (cuda_runtime.py).
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

from cuda_kernels_qwen4 import (
  _supports_sm12x_block_scaled_mma,
  cuda_bf16_linear,
  cuda_dflash2_attn,
  cuda_dflash2_block_qkv,
  cuda_dflash2_conv,
  cuda_dflash2_ctx_kv,
  cuda_dflash2_ctx_kv_batch,
  cuda_dflash2_swiglu,
  cuda_dflash2_top16_select,
  cuda_dflash2_top16_tree_select,
  cuda_embed_lookup,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_dense_gemm_128x128_hw,
  cuda_rmsnorm_1d,
)
from cuda_runtime import SimpleCUDAGraph, _alloc_pinned_np, _free_pinned_ptr
from quant_sm121 import quantize_mxfp8_cuda
from spec_scheduler import (
  ConfidenceSpecScheduler,
  OnlineAcceptanceCalibrator,
  expected_tokens_from_probs,
)

_VALID_DFLASH2_SCHEDS = ("adaptive", "conf")
_VALID_CONF_TVS = (4, 6, 8)


def _extract_draft_margins_milli(
  cand_i32_np: np.ndarray | None,
  chances_f32_np: np.ndarray | None,
  temps: list[float],
  anchors: list[int],
  depth: int,
  *,
  cap: float = 0.0,
) -> list[list[int]]:
  """Convert pre-draw top-16 unary draft logits to integer milli-nat margins (independent of drawn tokens)."""
  _ = chances_f32_np  # Unused: conditioning on drawn token probabilities biases sampled verification.
  d_i = int(depth)
  out: list[list[int]] = []
  for si, (tp, anc) in enumerate(zip(temps, anchors)):
    if int(anc) < 0:
      out.append([])
      continue
    tp_f = float(tp)
    is_sampled = tp_f > 1e-6
    row_margins: list[int] = []
    for j in range(d_i):
      r_idx = si * d_i + j
      if cand_i32_np is None or r_idx >= cand_i32_np.shape[0] or cand_i32_np.shape[1] < 18:
        row_margins.append(0)
      else:
        vals = np.ascontiguousarray(cand_i32_np[r_idx, 16:32], dtype=np.int32).view(np.float32)
        finite = vals[np.isfinite(vals)]
        if finite.size >= 2:
          top2 = np.partition(finite, finite.size - 2)[-2:]
          u0 = float(max(top2[0], top2[1]))
          u1 = float(min(top2[0], top2[1]))
          if cap > 0.0:
            u0 = cap * math.tanh(u0 / cap)
            u1 = cap * math.tanh(u1 / cap)
          diff = max(0.0, u0 - u1)
          if is_sampled:
            diff = diff / tp_f
          m = int(round(max(0.0, min(10000.0, 1000.0 * diff))))
        else:
          m = 0
        row_margins.append(m)
    out.append(row_margins)
  return out


class DFlash2ConfidenceController:
  """Per-step confidence-scheduled T_v selector in {4, 6, 8} backed by canonical spec_scheduler.py."""

  def __init__(self, mode: str = "adaptive") -> None:
    if mode not in _VALID_DFLASH2_SCHEDS:
      raise ValueError(f"Unsupported dflash2_sched={mode!r}; expected one of {_VALID_DFLASH2_SCHEDS}")
    if mode == "adaptive" and os.environ.get("QWEN4_DFLASH2_SCHED", "").strip().lower() in ("conf", "deepinfer"):
      mode = "conf"
    self.mode = mode
    self.last_tv: int = 8
    self.total_blocks: int = 0
    self.total_proposed: int = 0
    self.total_accepted: int = 0
    self._tv_hist: dict[int, int] = {}
    self._sched_by_batch: dict[int, ConfidenceSpecScheduler] = {}
    self._bucket_proposed: dict[int, int] = {}
    self._bucket_accepted: dict[int, int] = {}

  @property
  def is_confidence_mode(self) -> bool:
    return self.mode == "conf"

  @staticmethod
  def _batch_bucket(batch_size: int) -> int:
    bs = max(1, int(batch_size))
    return 1 if bs <= 1 else (2 if bs <= 2 else (3 if bs <= 3 else 4))

  def _get_sched(self, batch_size: int) -> ConfidenceSpecScheduler:
    bk = self._batch_bucket(batch_size)
    sc = self._sched_by_batch.get(bk)
    if sc is None:
      scale = 1.0 + 0.15 * (bk - 1)
      sc = ConfidenceSpecScheduler(
        perf_curve=((4, 24.0 * scale), (6, 29.0 * scale), (8, 34.0 * scale)),
        draft_step0_ms=2.0 * (1.0 + 0.10 * (bk - 1)),
        draft_spec_ms=0.0,
        max_k=7,
        calibrator=OnlineAcceptanceCalibrator(max_depth=4),
      )
      self._sched_by_batch[bk] = sc
    return sc

  def choose_tv(
    self,
    margins_per_slot: list[list[int]] | None,
    slot_modes: list[str],
    *,
    max_tv: int = 8,
    batch_size: int = 1,
    max_context: int = 0,
  ) -> int:
    candidates = [tv for tv in _VALID_CONF_TVS if tv <= int(max_tv)]
    if not candidates:
      self.last_tv = 4
      return 4
    if not self.is_confidence_mode or not margins_per_slot or len(margins_per_slot) != len(slot_modes):
      chosen = candidates[-1]
      self.last_tv = chosen
      return chosen
    sched = self._get_sched(batch_size)
    probs_per_slot = [
      [sched.calibrator.p_accept(str(slot_modes[i]), j, int(m)) for j, m in enumerate(row[:7])]
      for i, row in enumerate(margins_per_slot)
    ]
    sampler_ms = sched.sampler_est.get() or 0.0
    draft_ms = sched.est_draft_step0_ms()
    best_tv = candidates[0]
    best_tps = -1.0
    for tv in candidates:
      exp_toks = sum(expected_tokens_from_probs(p[: tv - 1]) for p in probs_per_slot)
      est_ms = draft_ms + sched.est_verify_ms(tv, max_context) + sampler_ms
      tps = exp_toks / max(est_ms, 1e-6)
      if tps > best_tps:
        best_tps = tps
        best_tv = tv
    self.last_tv = best_tv
    return best_tv

  def record_step(
    self,
    *,
    slot_modes: list[str],
    pos: int,
    batch_size: int,
    T_v: int,
    margins_per_slot: list[list[int]] | None,
    accepted_counts: list[int],
    all_accepted_flags: list[bool] | None = None,
    draft_ms: float = 0.0,
    verify_ms: float = 0.0,
    sampler_ms: float = 0.0,
  ) -> None:
    tv_i = int(T_v)
    self.last_tv = tv_i
    self._tv_hist[tv_i] = self._tv_hist.get(tv_i, 0) + 1
    if accepted_counts:
      n = len(accepted_counts)
      self.total_blocks += n
      self.total_proposed += n * max(0, tv_i - 1)
      self.total_accepted += sum(int(x) for x in accepted_counts)
    if not self.is_confidence_mode:
      return
    sched = self._get_sched(batch_size)
    if draft_ms > 0.0:
      sched.observe_draft(step0_ms=draft_ms)
    if not margins_per_slot or not accepted_counts:
      return
    n_pairs = min(len(margins_per_slot), len(accepted_counts), len(slot_modes))
    bk = self._batch_bucket(batch_size)
    prop_per_slot = max(0, tv_i - 1)
    if n_pairs > 0:
      self._bucket_proposed[bk] = self._bucket_proposed.get(bk, 0) + n_pairs * prop_per_slot
      self._bucket_accepted[bk] = self._bucket_accepted.get(bk, 0) + sum(int(accepted_counts[i]) for i in range(n_pairs))
    for idx in range(n_pairs):
      m_key = str(slot_modes[idx])
      m_slice = margins_per_slot[idx][: max(0, tv_i - 1)]
      acc_i = int(accepted_counts[idx])
      all_i = bool(all_accepted_flags[idx]) if (all_accepted_flags is not None and idx < len(all_accepted_flags)) else False
      if idx == 0:
        sched.observe_verify(m_key, pos, m_slice, acc_i, verify_ms, sampler_ms=sampler_ms, all_accepted_prefix=all_i)
      else:
        sched.calibrator.observe(m_key, m_slice, acc_i, all_accepted_prefix=all_i)

  def stats(self) -> dict[str, Any]:
    spec_conf: dict[str, Any] = {}
    for bk, sc in sorted(self._sched_by_batch.items()):
      d = dict(sc.stats())
      bp = self._bucket_proposed.get(bk, 0)
      if bp > 0:
        ba = self._bucket_accepted.get(bk, 0)
        d["drafted"] = bp
        d["accepted"] = ba
        d["acc_rate"] = ba / float(bp)
      spec_conf[str(bk)] = d
    return {
      "dflash2_sched": self.mode,
      "last_tv": self.last_tv,
      "total_blocks": self.total_blocks,
      "total_proposed": self.total_proposed,
      "total_accepted": self.total_accepted,
      "tv_hist": dict(sorted(self._tv_hist.items())),
      "spec_conf": spec_conf,
    }


_F32_I32_CACHE: dict[float, int] = {}


def _f32_to_i32(x: float) -> int:
  fx = float(x)
  v = _F32_I32_CACHE.get(fx)
  if v is None:
    v = struct.unpack("<i", struct.pack("<f", fx))[0]
    if len(_F32_I32_CACHE) < 256:
      _F32_I32_CACHE[fx] = v
  return v


def _u64_to_i32_pair(v: int) -> tuple[int, int]:
  u = int(v) & 0xFFFFFFFFFFFFFFFF
  lo = u & 0xFFFFFFFF
  hi = (u >> 32) & 0xFFFFFFFF
  return (
    lo if lo < 0x80000000 else lo - 0x100000000,
    hi if hi < 0x80000000 else hi - 0x100000000,
  )


def _bf16_raw_to_f32_np(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()


def _bf16_raw_to_tensor(raw: bytes, shape: tuple[int, ...], device: str) -> Tensor:
  u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
  return Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).contiguous().realize()


def _load_safetensors_raw(st_path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
  out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
  with open(st_path, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    for k, meta in hdr.items():
      if k == "__metadata__":
        continue
      o0, o1 = meta["data_offsets"]
      f.seek(base + o0)
      out[k] = (str(meta["dtype"]), tuple(int(d) for d in meta["shape"]), f.read(o1 - o0))
  return out


@dataclass
class _LinearWeight:
  fmt: str  # "mxfp8" or "bf16"
  w: Tensor
  s: Tensor | None = None


@dataclass
class _DFlash2Layer:
  qkv: _LinearWeight
  kv: _LinearWeight
  o: _LinearWeight
  gu: _LinearWeight
  down: _LinearWeight
  a_proj: _LinearWeight
  m_proj: _LinearWeight
  in_norm: Tensor
  post_norm: Tensor
  q_norm: Tensor
  k_norm: Tensor
  a_base: Tensor
  m_base: Tensor


class DFlash2Qwen4Drafter:
  """Lossless-target DFlash2 block-diffusion drafter for Qwen4-35B-A3B on CUDA (sm_121a)."""

  def __init__(self, target, model_dir: str | Path, weight_fmt: str = "mxfp8"):
    self.device: str = ""
    self._p_ingest_meta: ctypes.c_void_p | None = None
    self._p_pf_meta: ctypes.c_void_p | None = None
    self._p_pf_pb: ctypes.c_void_p | None = None
    self._h_ingest_meta: np.ndarray | None = None
    self._h_pf_meta: np.ndarray | None = None
    self._h_pf_pb: np.ndarray | None = None
    self._blk_ingest_events: list[object] = []
    self._blk_ingest_in_use: list[bool] = [False] * 4
    self._blk_ingest_idx: int = 0
    self._pf_ingest_events: list[object] = []
    self._pf_ingest_in_use: list[bool] = [False] * 4
    self._pf_ingest_idx: int = 0
    self._ingest_blk_graph: SimpleCUDAGraph | None = None
    self._draft_states: dict[int, tuple] = {}
    self._draft_states_short: dict[tuple[int, int], tuple] = {}
    self._draft_cand_states: dict[tuple[int, int], tuple[Tensor, np.ndarray, ctypes.c_void_p]] = {}
    self.last_draft_margins: list[list[int]] | None = None
    self._draft_tree_states: dict[tuple[int, int], tuple] = {}
    self._ingest_batch_states: dict[tuple[int, int], tuple] = {}
    self._draft_dev_ptrs: dict[tuple[int, int], tuple[object, ...]] = {}
    self._draft_tree_dev_ptrs: dict[tuple[int, int], tuple[object, ...]] = {}
    self._ingest_dev_ptrs: dict[tuple[int, int], tuple[int, object, int, int]] = {}
    self._ev_draft_done: object | None = None

    assert weight_fmt in ("mxfp8", "bf16"), f"Unsupported DFlash2 weight_fmt={weight_fmt}"
    self.target = target
    self.device = str(target.device)
    self.max_batch: int = max(int(target.batch_size), 1)
    self.weight_fmt: str = weight_fmt

    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    dcfg = cfg["dflash_config"]
    self.cfg = cfg
    self.dcfg = dcfg

    self.n_layers: int = int(cfg["num_hidden_layers"])
    self.hidden_size: int = int(cfg["hidden_size"])
    self.inter_size: int = int(cfg["intermediate_size"])
    self.q_heads: int = int(cfg["num_attention_heads"])
    self.kv_heads: int = int(cfg["num_key_value_heads"])
    self.head_dim: int = int(cfg["head_dim"])
    self.win: int = int(cfg.get("sliding_window", 2048))
    self.block_size: int = int(dcfg.get("block_size", 8))
    self.depth: int = self.block_size - 1
    self._bpos_offsets: np.ndarray = np.arange(self.block_size, dtype=np.int32)
    self.mask_token_id: int = int(dcfg["mask_token_id"])
    self.target_layer_ids: tuple[int, ...] = tuple(int(x) for x in dcfg["target_layer_ids"])
    # Verified empirically on 40L Qwen4-35B-A3B: target_layer_ids k captures the
    # post-next-HC-mix (`layers[k+1].attn_hc` output `mixed`).
    self.tap_capture_layers: tuple[int, ...] = tuple(k + 1 for k in self.target_layer_ids)
    self.tap_layer_map: dict[int, int] = {cap_l: idx for idx, cap_l in enumerate(self.tap_capture_layers)}
    self.num_taps: int = len(self.target_layer_ids)
    self.conv_group_size: int = int(dcfg.get("conv_group_size", 16))
    self.rank: int = int(dcfg.get("selector_rank", 256))
    self.top_k: int = int(dcfg.get("selector_top_k", 16))
    self.is_causal: bool = bool(cfg.get("is_causal", True))
    self.eps: float = float(cfg.get("rms_norm_eps", 1e-6))
    rope_p = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    self.theta: float = float(rope_p.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
    softcap = dcfg.get("final_logit_softcapping")
    self.cap: float = float(softcap) if softcap is not None else 0.0
    self.vocab_size: int = int(target.cfg.vocab_size)

    assert self.hidden_size == int(target.cfg.hidden_size)
    assert self.head_dim == 128 and self.block_size == 8 and self.rank == 256 and self.top_k == 16
    assert self.q_heads % (self.kv_heads * 4) == 0

    raw_st = _load_safetensors_raw(mdir / "model.safetensors")
    dev = self.device

    def _to_f32_np(name: str) -> np.ndarray:
      dt, sh, raw = raw_st[name]
      if dt == "BF16":
        return _bf16_raw_to_f32_np(raw, sh)
      if dt == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
      raise ValueError(f"Unsupported tensor dtype {dt} for {name}")

    def _to_f32(name: str) -> Tensor:
      return Tensor(_to_f32_np(name), dtype=dtypes.float32, device=dev).contiguous().realize()

    def _to_bf16(name: str, max_rows: int | None = None) -> Tensor:
      dt, sh, raw = raw_st[name]
      if dt == "BF16":
        t = _bf16_raw_to_tensor(raw, sh, dev)
        if max_rows is not None and int(t.shape[0]) > max_rows:
          t = t[:max_rows].contiguous().realize()
        return t
      arr = _to_f32_np(name)
      if max_rows is not None and arr.shape[0] > max_rows:
        arr = arr[:max_rows]
      return Tensor(arr, dtype=dtypes.float32, device=dev).cast(dtypes.bfloat16).contiguous().realize()

    def _pack_lin(*names: str) -> _LinearWeight:
      if len(names) == 1:
        arr = _to_f32_np(names[0])
      else:
        arr = np.concatenate([_to_f32_np(n) for n in names], axis=0)
      if self.weight_fmt == "mxfp8":
        w_f32 = Tensor(arr, dtype=dtypes.float32, device=dev).contiguous().realize()
        w_u8, s_u8 = quantize_mxfp8_cuda(w_f32)
        Tensor.realize(w_u8, s_u8)
        del w_f32
        return _LinearWeight("mxfp8", w_u8, s_u8)
      w_bf16 = Tensor(arr, dtype=dtypes.float32, device=dev).cast(dtypes.bfloat16).contiguous().realize()
      return _LinearWeight("bf16", w_bf16, None)

    self.layers: list[_DFlash2Layer] = []
    q_dim = self.q_heads * self.head_dim
    kv_dim = self.kv_heads * self.head_dim
    for i in range(self.n_layers):
      pfx = f"layers.{i}."
      qkv_w = _pack_lin(pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight")
      if self.weight_fmt == "mxfp8":
        assert qkv_w.s is not None
        kv_w = _LinearWeight(
          "mxfp8",
          qkv_w.w[q_dim:q_dim + 2 * kv_dim].contiguous().realize(),
          qkv_w.s[q_dim:q_dim + 2 * kv_dim].contiguous().realize(),
        )
      else:
        kv_w = _LinearWeight("bf16", qkv_w.w[q_dim:q_dim + 2 * kv_dim].contiguous().realize(), None)
      self.layers.append(_DFlash2Layer(
        qkv=qkv_w,
        kv=kv_w,
        o=_pack_lin(pfx + "self_attn.o_proj.weight"),
        gu=_pack_lin(pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight"),
        down=_pack_lin(pfx + "mlp.down_proj.weight"),
        a_proj=_pack_lin(pfx + "attention_conv.kernel_projection.weight"),
        m_proj=_pack_lin(pfx + "mlp_conv.kernel_projection.weight"),
        in_norm=_to_f32(pfx + "input_layernorm.weight"),
        post_norm=_to_f32(pfx + "post_attention_layernorm.weight"),
        q_norm=_to_f32(pfx + "self_attn.q_norm.weight"),
        k_norm=_to_f32(pfx + "self_attn.k_norm.weight"),
        a_base=_to_f32(pfx + "attention_conv.base_kernel"),
        m_base=_to_f32(pfx + "mlp_conv.base_kernel"),
      ))

    self.fc = _pack_lin("fc.weight")
    self.hproj = _pack_lin("candidate_selector.hidden_projection.weight")
    self.hnorm = _to_f32("hidden_norm.weight")
    self.norm = _to_f32("norm.weight")
    self.pred_bf16 = _to_bf16("candidate_selector.predecessor_codebook", max_rows=self.vocab_size)
    self.succ_bf16 = _to_bf16("candidate_selector.successor_codebook", max_rows=self.vocab_size)
    del raw_st
    gc.collect()
    dev_obj = Device[dev]
    if hasattr(dev_obj.allocator, "free_cache"):
      dev_obj.allocator.free_cache()

    try:
      # Per-slot BF16 context KV ring: (max_batch, n_layers, 2, win, kv_heads, head_dim)
      self.ring_bf16 = Tensor.zeros(
        self.max_batch, self.n_layers, 2, self.win, self.kv_heads, self.head_dim,
        dtype=dtypes.bfloat16, device=dev,
      ).realize()
      self.ring_from: list[int] = [0] * self.max_batch
      self.ring_end: list[int] = [0] * self.max_batch

      from tinygrad.runtime.autogen import cuda
      from tinygrad.runtime.ops_cuda import check

      check(cuda.cuCtxSetCurrent(dev_obj.context))
      # Ingest state for N <= block_size (CUDAGraph captured; 4-slot event-guarded meta ring for sync=False)
      self._ingest_taps_buf = Tensor.zeros(
        self.block_size, self.num_taps, self.hidden_size, dtype=dtypes.bfloat16, device=dev,
      ).realize()
      self._ingest_meta_buf = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
      self._h_ingest_meta, self._p_ingest_meta = _alloc_pinned_np(dev_obj, (4, 4), np.int32)
      for _ in range(4):
        ev_b = cuda.CUevent()
        check(cuda.cuEventCreate(ctypes.byref(ev_b), cuda.CU_EVENT_DISABLE_TIMING))
        self._blk_ingest_events.append(ev_b)

      self._ingest_blk_graph = self._build_ingest_blk_graph()

      # Prefill chunk ingest state (TinyJit keyed by chunk buffer length N_buf; 4-slot event-guarded meta ring)
      self._ingest_pf_meta = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
      self._ingest_pf_pb = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
      self._h_pf_meta, self._p_pf_meta = _alloc_pinned_np(dev_obj, (4, 4), np.int32)
      self._h_pf_pb, self._p_pf_pb = _alloc_pinned_np(dev_obj, (4, 4), np.int32)
      for _ in range(4):
        ev_p = cuda.CUevent()
        check(cuda.cuEventCreate(ctypes.byref(ev_p), cuda.CU_EVENT_DISABLE_TIMING))
        self._pf_ingest_events.append(ev_p)
      self._ingest_pf_jits: dict[int, TinyJit] = {}
    except BaseException:
      self.close()
      raise

  def _build_ingest_blk_graph(self) -> SimpleCUDAGraph:
    @TinyJit
    def _jit_ingest_blk():
      x = self._ingest_taps_buf.reshape(self.block_size, self.num_taps * self.hidden_size).cast(dtypes.float32)
      ctx = cuda_rmsnorm_1d(self._lin(self.fc, x), self.hnorm, eps=self.eps)
      ring = self.ring_bf16
      for li, layer in enumerate(self.layers):
        kv = self._lin(layer.kv, ctx)
        ring = cuda_dflash2_ctx_kv(
          kv, layer.k_norm, ring, self._ingest_meta_buf, li,
          kv_heads=self.kv_heads, win=self.win, n_layers=self.n_layers, eps=self.eps, theta=self.theta,
        )
      ring.realize()

    return SimpleCUDAGraph(self.device, _jit_ingest_blk)

  def resize_batch(self, new_max_batch: int) -> None:
    """Grow per-slot BF16 context KV ring and reset captured graphs when target batch_size expands."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    new_b = int(new_max_batch)
    if new_b <= self.max_batch:
      return
    dev_obj = Device[self.device]
    check(cuda.cuCtxSetCurrent(dev_obj.context))
    check(cuda.cuStreamSynchronize(dev_obj.streams[0]))
    if self._ingest_blk_graph is not None:
      self._ingest_blk_graph.close()
      self._ingest_blk_graph = None
    self._ingest_pf_jits.clear()
    draft_ptrs: list[ctypes.c_void_p] = []
    for st in self._draft_states.values():
      st[0].close()
      draft_ptrs.extend(st[-1])
    self._draft_states.clear()
    for st in self._draft_states_short.values():
      st[0].close()
      draft_ptrs.extend(st[-1])
    self._draft_states_short.clear()
    for _c_t, _hc, p_cand in self._draft_cand_states.values():
      draft_ptrs.append(p_cand)
    self._draft_cand_states.clear()
    for st in self._draft_tree_states.values():
      st[0].close()
      draft_ptrs.extend(st[-1])
    self._draft_tree_states.clear()
    self._draft_tree_dev_ptrs.clear()
    for st in self._ingest_batch_states.values():
      st[0].close()
      if st[-1] is not None:
        draft_ptrs.append(st[-1])
    self._ingest_batch_states.clear()
    for p in draft_ptrs:
      _free_pinned_ptr(dev_obj, p)
    self.max_batch = new_b
    self._blk_ingest_in_use = [False] * 4
    self._pf_ingest_in_use = [False] * 4
    self.ring_bf16 = Tensor.zeros(
      self.max_batch, self.n_layers, 2, self.win, self.kv_heads, self.head_dim,
      dtype=dtypes.bfloat16, device=self.device,
    ).realize()
    self.ring_from = [0] * self.max_batch
    self.ring_end = [0] * self.max_batch
    self._ingest_blk_graph = self._build_ingest_blk_graph()

  def _lin(self, lw: _LinearWeight, x: Tensor, pos_buf: Tensor | None = None) -> Tensor:
    if lw.fmt == "mxfp8":
      assert lw.s is not None
      M = int(x.shape[0])
      O, I = (int(d) for d in lw.w.shape)
      # Lossless drafter: use native sm_12x W8A8 HW MXFP8 TC for M >= 16 (~2x faster; target verifies every token).
      if M >= 16 and I % 64 == 0 and O % 2 == 0 and _supports_sm12x_block_scaled_mma(self.device):
        return cuda_mxfp8_dense_gemm_128x128_hw(lw.w, lw.s, x, pos_buf=pos_buf)
      return cuda_mxfp8_dense_gemm(lw.w, lw.s, x, pos_buf=pos_buf)
    return cuda_bf16_linear(lw.w, x, pos_buf=pos_buf)

  def reset_slot(self, slot_id: int) -> None:
    self.ring_from[slot_id] = 0
    self.ring_end[slot_id] = 0

  def _get_ingest_pf_jit(self, n_buf: int) -> TinyJit:
    jf = self._ingest_pf_jits.get(n_buf)
    if jf is None:
      @TinyJit
      def _jit_pf(taps_bf16: Tensor):
        x = taps_bf16.reshape(n_buf, self.num_taps * self.hidden_size).cast(dtypes.float32)
        c1 = self._lin(self.fc, x, pos_buf=self._ingest_pf_pb)
        ctx = cuda_rmsnorm_1d(c1, self.hnorm, eps=self.eps, pos_buf=self._ingest_pf_pb)
        ring = self.ring_bf16
        for li, layer in enumerate(self.layers):
          kv = self._lin(layer.kv, ctx, pos_buf=self._ingest_pf_pb)
          ring = cuda_dflash2_ctx_kv(
            kv, layer.k_norm, ring, self._ingest_pf_meta, li,
            kv_heads=self.kv_heads, win=self.win, n_layers=self.n_layers, eps=self.eps, theta=self.theta,
          )
        ring.realize()
      jf = self._ingest_pf_jits[n_buf] = _jit_pf
    return jf

  def ingest_taps(self, slot_id: int, taps_bf16: Tensor, pos0: int, n_valid: int, src_batch_idx: int = 0,
                  sync: bool = True) -> None:
    if n_valid <= 0:
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    if pos0 == 0 or pos0 > self.ring_end[slot_id] or self.ring_end[slot_id] == 0:
      self.ring_from[slot_id] = pos0
    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    row_bytes = self.num_taps * self.hidden_size * 2
    if n_valid <= self.block_size:
      bi = self._blk_ingest_idx
      if self._blk_ingest_in_use[bi]:
        check(cuda.cuEventSynchronize(self._blk_ingest_events[bi]))
        self._blk_ingest_in_use[bi] = False
      src_base = taps_bf16.uop.buffer._buf
      src_ptr = (int(src_base.value) if hasattr(src_base, "value") else int(src_base)) + src_batch_idx * int(taps_bf16.shape[1]) * row_bytes
      dst_base = self._ingest_taps_buf.uop.buffer._buf
      dst_ptr = int(dst_base.value) if hasattr(dst_base, "value") else int(dst_base)
      check(cuda.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, n_valid * row_bytes, stream))
      self._h_ingest_meta[bi, :] = (int(slot_id), int(pos0), int(n_valid), 0)
      check(cuda.cuMemcpyHtoDAsync_v2(self._ingest_meta_buf.uop.buffer._buf, self._h_ingest_meta[bi].ctypes.data, 16, stream))
      check(cuda.cuEventRecord(self._blk_ingest_events[bi], stream))
      self._blk_ingest_in_use[bi] = True
      self._blk_ingest_idx = (bi + 1) & 3
      self._ingest_blk_graph.run()
      if sync:
        check(cuda.cuStreamSynchronize(stream))
    else:
      assert src_batch_idx == 0 and int(taps_bf16.shape[0]) == 1
      n_buf = int(taps_bf16.shape[1])
      assert n_valid <= n_buf
      pi = self._pf_ingest_idx
      if self._pf_ingest_in_use[pi]:
        check(cuda.cuEventSynchronize(self._pf_ingest_events[pi]))
        self._pf_ingest_in_use[pi] = False
      self._h_pf_pb[pi, :] = (0, int(n_valid), 0, 0)
      self._h_pf_meta[pi, :] = (int(slot_id), int(pos0), int(n_valid), 0)
      check(cuda.cuMemcpyHtoDAsync_v2(self._ingest_pf_pb.uop.buffer._buf, self._h_pf_pb[pi].ctypes.data, 16, stream))
      check(cuda.cuMemcpyHtoDAsync_v2(self._ingest_pf_meta.uop.buffer._buf, self._h_pf_meta[pi].ctypes.data, 16, stream))
      check(cuda.cuEventRecord(self._pf_ingest_events[pi], stream))
      self._pf_ingest_in_use[pi] = True
      self._pf_ingest_idx = (pi + 1) & 3
      self._get_ingest_pf_jit(n_buf)(taps_bf16)
      if sync:
        check(cuda.cuStreamSynchronize(stream))
    self.ring_end[slot_id] = pos0 + n_valid

  def _ensure_ingest_batch_state(self, S: int, t_cap: int):
    key = (int(S), int(t_cap))
    st = self._ingest_batch_states.get(key)
    if st is None:
      dev = self.device
      dev_obj = Device[dev]
      taps_in_buf = Tensor.zeros(
        key[0], key[1], self.num_taps, self.hidden_size, dtype=dtypes.bfloat16, device=dev,
      ).realize()
      meta_buf = Tensor.zeros(key[0], 4, dtype=dtypes.int32, device=dev).realize()
      h_meta, p_meta = _alloc_pinned_np(dev_obj, (key[0], 4), np.int32)
      try:
        @TinyJit
        def _jit_ingest_batch():
          x = taps_in_buf.reshape(key[0] * key[1], self.num_taps * self.hidden_size).cast(dtypes.float32)
          ctx = cuda_rmsnorm_1d(self._lin(self.fc, x), self.hnorm, eps=self.eps)
          ring = self.ring_bf16
          for li, layer in enumerate(self.layers):
            kv = self._lin(layer.kv, ctx)
            ring = cuda_dflash2_ctx_kv_batch(
              kv, layer.k_norm, ring, meta_buf, li, t_cap=key[1],
              kv_heads=self.kv_heads, win=self.win, n_layers=self.n_layers, eps=self.eps, theta=self.theta,
            )
          ring.realize()

        igraph = SimpleCUDAGraph(dev, _jit_ingest_batch)
        st = (igraph, taps_in_buf, meta_buf, h_meta, p_meta)
        self._ingest_batch_states[key] = st
        dst_base = taps_in_buf.uop.buffer._buf
        dst_ptr = int(dst_base.value) if hasattr(dst_base, "value") else int(dst_base)
        self._ingest_dev_ptrs[key] = (dst_ptr, meta_buf.uop.buffer._buf, h_meta.ctypes.data, h_meta.nbytes)
      except BaseException:
        _free_pinned_ptr(dev_obj, p_meta)
        raise
    return st

  def get_ingest_batch_meta_buf(self, S: int, t_cap: int) -> Tensor:
    st = self._ensure_ingest_batch_state(S, t_cap)
    return st[2]

  def record_ring_update(self, slot_ids: list[int], anchors: list[int], n_valids: list[int]) -> None:
    for sid_raw, a_raw, nv_raw in zip(slot_ids, anchors, n_valids):
      pos0 = int(a_raw)
      nv = int(nv_raw)
      if pos0 < 0 or nv <= 0:
        continue
      sid = int(sid_raw)
      if pos0 == 0 or pos0 > self.ring_end[sid] or self.ring_end[sid] == 0:
        self.ring_from[sid] = pos0
      self.ring_end[sid] = pos0 + nv

  def run_ingest_taps_batch_dev(self, S: int, t_cap: int, taps_bf16: Tensor) -> None:
    """Enqueue GPU-to-GPU tap copy + captured ingest graph reading GPU-populated meta_buf."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    S_i = int(S)
    tc_i = int(t_cap)
    assert 1 <= S_i <= self.max_batch and 1 <= tc_i <= self.block_size
    assert int(taps_bf16.shape[0]) == S_i and int(taps_bf16.shape[1]) == tc_i
    igraph, _taps_in_buf, _meta_buf, _h_meta, _p_meta = self._ensure_ingest_batch_state(S_i, tc_i)
    dev = Device[self.device]
    stream = dev.streams[0]
    nbytes = S_i * tc_i * self.num_taps * self.hidden_size * 2
    src_base = taps_bf16.uop.buffer._buf
    src_ptr = int(src_base.value) if hasattr(src_base, "value") else int(src_base)
    dst_ptr = self._ingest_dev_ptrs[(S_i, tc_i)][0]
    check(cuda.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, stream))
    igraph.run()

  def get_draft_device_buffers(self, S: int, draft_depth: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
    st = self._ensure_draft_state(int(S), draft_depth=draft_depth)
    return st[6], st[8], st[9]

  def get_draft_tree_device_buffers(self, S: int, draft_depth: int | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    st = self._ensure_draft_tree_state(int(S), draft_depth=draft_depth)
    return st[6], st[7], st[8], st[9]

  def ingest_taps_batch(
    self,
    slot_ids: list[int],
    taps_bf16: Tensor,
    anchors: list[int],
    n_valids: list[int],
    sync: bool = True,
  ) -> None:
    """Single-launch batched tap ingest projecting fc + 5x layer.kv once across all S slots."""
    S = len(slot_ids)
    assert 1 <= S <= self.max_batch and len(anchors) == S and len(n_valids) == S
    t_cap = int(taps_bf16.shape[1])
    assert int(taps_bf16.shape[0]) == S and 1 <= t_cap <= self.block_size
    any_valid = any(int(a) >= 0 and int(nv) > 0 for a, nv in zip(anchors, n_valids))
    if not any_valid:
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    igraph, taps_in_buf, meta_buf, h_meta, _ = self._ensure_ingest_batch_state(S, t_cap)
    for r in range(S):
      sid = int(slot_ids[r])
      pos0 = int(anchors[r])
      nv = int(n_valids[r])
      if pos0 < 0 or nv <= 0:
        h_meta[r, 0] = 0
        h_meta[r, 1] = -1
        h_meta[r, 2] = 0
        h_meta[r, 3] = 0
        continue
      assert nv <= t_cap, f"ingest_taps_batch n_valid={nv} > t_cap={t_cap}"
      h_meta[r, 0] = sid
      h_meta[r, 1] = pos0
      h_meta[r, 2] = nv
      h_meta[r, 3] = 0
    self.record_ring_update(slot_ids, anchors, n_valids)

    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    nbytes = S * t_cap * self.num_taps * self.hidden_size * 2
    src_base = taps_bf16.uop.buffer._buf
    src_ptr = int(src_base.value) if hasattr(src_base, "value") else int(src_base)
    ptrs_i = self._ingest_dev_ptrs.get((S, t_cap))
    if ptrs_i is None:
      dst_base = taps_in_buf.uop.buffer._buf
      dst_ptr = int(dst_base.value) if hasattr(dst_base, "value") else int(dst_base)
      ptrs_i = (dst_ptr, meta_buf.uop.buffer._buf, h_meta.ctypes.data, h_meta.nbytes)
      self._ingest_dev_ptrs[(S, t_cap)] = ptrs_i
    dst_ptr, d_meta, h_meta_ptr, h_meta_nb = ptrs_i
    check(cuda.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_meta, h_meta_ptr, h_meta_nb, stream))
    igraph.run()
    if sync:
      check(cuda.cuStreamSynchronize(stream))

  def _effective_block_size(self, d_eff: int) -> int:
    return (d_eff + 1) if (self.is_causal and d_eff < self.depth) else self.block_size

  def _ensure_draft_state(self, S: int, draft_depth: int | None = None):
    d_eff = self.depth if draft_depth is None else int(draft_depth)
    assert 1 <= d_eff <= self.depth
    blk_eff = self._effective_block_size(d_eff)
    is_full = (d_eff == self.depth)
    st = self._draft_states.get(S) if is_full else self._draft_states_short.get((S, d_eff))
    if st is None:
      dev = self.device
      dev_obj = Device[dev]
      M = S * blk_eff
      M_draft = S * d_eff
      ids_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      bpos_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      slot_meta_buf = Tensor.zeros(S, 3, dtype=dtypes.int32, device=dev).realize()
      anchors_buf = Tensor.zeros(S, dtype=dtypes.int32, device=dev).realize()
      keys_buf = Tensor.zeros(S, 7, dtype=dtypes.int32, device=dev).realize()
      walks_buf = Tensor.zeros(S, d_eff + 1, dtype=dtypes.int32, device=dev).realize()
      chances_buf = Tensor.zeros(S, d_eff + 1, dtype=dtypes.float32, device=dev).realize()
      cand_ids_buf = Tensor.zeros(S, d_eff, 16, dtype=dtypes.int32, device=dev).realize()
      cand_probs_buf = Tensor.zeros(S, d_eff, 16, dtype=dtypes.float32, device=dev).realize()
      cand_buf = Tensor.zeros(M_draft, 32, dtype=dtypes.int32, device=dev).realize()

      alloc_ptrs: list[ctypes.c_void_p] = []
      try:
        h_ids, p_ids = _alloc_pinned_np(dev_obj, (M,), np.int32)
        alloc_ptrs.append(p_ids)
        h_bpos, p_bpos = _alloc_pinned_np(dev_obj, (M,), np.int32)
        alloc_ptrs.append(p_bpos)
        h_smeta, p_smeta = _alloc_pinned_np(dev_obj, (S, 3), np.int32)
        alloc_ptrs.append(p_smeta)
        h_anc, p_anc = _alloc_pinned_np(dev_obj, (S,), np.int32)
        alloc_ptrs.append(p_anc)
        h_keys, p_keys = _alloc_pinned_np(dev_obj, (S, 7), np.int32)
        alloc_ptrs.append(p_keys)
        h_walks, p_walks = _alloc_pinned_np(dev_obj, (S, d_eff + 1), np.int32)
        alloc_ptrs.append(p_walks)
        h_chances, p_chances = _alloc_pinned_np(dev_obj, (S, d_eff + 1), np.float32)
        alloc_ptrs.append(p_chances)
        h_cids, p_cids = _alloc_pinned_np(dev_obj, (S, d_eff, 16), np.int32)
        alloc_ptrs.append(p_cids)
        h_cprobs, p_cprobs = _alloc_pinned_np(dev_obj, (S, d_eff, 16), np.float32)
        alloc_ptrs.append(p_cprobs)
        h_cand, p_cand = _alloc_pinned_np(dev_obj, (M_draft, 32), np.int32)
        alloc_ptrs.append(p_cand)

        target = self.target
        assert target.embed_tokens_gpu is not None

        @TinyJit
        def _jit_draft():
          x = cuda_embed_lookup(target.embed_tokens_gpu, ids_buf, pos_buf=None)
          for li, layer in enumerate(self.layers):
            y = cuda_rmsnorm_1d(x, layer.in_norm, eps=self.eps)
            dyn = self._lin(layer.a_proj, y)
            y2 = cuda_dflash2_conv(y, dyn, layer.a_base, which=0, block_size=blk_eff, group_size=self.conv_group_size)
            qkv = self._lin(layer.qkv, y2)
            q, kb, vb = cuda_dflash2_block_qkv(
              qkv, layer.q_norm, layer.k_norm, bpos_buf,
              q_heads=self.q_heads, kv_heads=self.kv_heads, eps=self.eps, theta=self.theta,
            )
            att = cuda_dflash2_attn(
              q, kb, vb, self.ring_bf16, slot_meta_buf, li,
              q_heads=self.q_heads, kv_heads=self.kv_heads, win=self.win,
              n_layers=self.n_layers, block_size=blk_eff, is_causal=self.is_causal,
            )
            a = self._lin(layer.o, att)
            x = cuda_dflash2_conv(a, dyn, layer.a_base, which=1, res=x, block_size=blk_eff, group_size=self.conv_group_size)

            y = cuda_rmsnorm_1d(x, layer.post_norm, eps=self.eps)
            dyn_m = self._lin(layer.m_proj, y)
            y2_m = cuda_dflash2_conv(y, dyn_m, layer.m_base, which=0, block_size=blk_eff, group_size=self.conv_group_size)
            gu = self._lin(layer.gu, y2_m)
            act = cuda_dflash2_swiglu(gu)
            am = self._lin(layer.down, act)
            x = cuda_dflash2_conv(am, dyn_m, layer.m_base, which=1, res=x, block_size=blk_eff, group_size=self.conv_group_size)

          y = cuda_rmsnorm_1d(x, self.norm, eps=self.eps)
          y_draft = y.reshape(S, blk_eff, self.hidden_size)[:, 1 : 1 + d_eff, :].contiguous().reshape(M_draft, self.hidden_size)
          logits = target._draft_lm_head(y_draft)
          g = self._lin(self.hproj, y_draft)
          walks, chances, c_ids, c_probs = cuda_dflash2_top16_select(
            logits, g, anchors_buf, self.pred_bf16, self.succ_bf16, keys_buf,
            vocab_size=self.vocab_size, cap=self.cap, depth=d_eff,
            walks_buf=walks_buf, chances_buf=chances_buf,
            cand_ids_buf=cand_ids_buf, cand_probs_buf=cand_probs_buf,
            cand_buf=cand_buf,
          )
          Tensor.realize(walks, chances, c_ids, c_probs)

        dgraph = SimpleCUDAGraph(dev, _jit_draft)
        st = (
          dgraph, ids_buf, bpos_buf, slot_meta_buf, anchors_buf, keys_buf,
          walks_buf, chances_buf, cand_ids_buf, cand_probs_buf,
          h_ids, h_bpos, h_smeta, h_anc, h_keys, h_walks, h_chances, h_cids, h_cprobs,
          (p_ids, p_bpos, p_smeta, p_anc, p_keys, p_walks, p_chances, p_cids, p_cprobs),
        )
        if is_full:
          self._draft_states[S] = st
        else:
          self._draft_states_short[(S, d_eff)] = st
        # Keep p_cand exclusively in _draft_cand_states (not st[-1]) to preserve the 20-tuple layout and avoid double-free.
        self._draft_cand_states[(S, d_eff)] = (cand_buf, h_cand, p_cand)
        self._draft_dev_ptrs[(S, d_eff)] = (
          ids_buf.uop.buffer._buf, bpos_buf.uop.buffer._buf, slot_meta_buf.uop.buffer._buf,
          anchors_buf.uop.buffer._buf, keys_buf.uop.buffer._buf,
          walks_buf.uop.buffer._buf, chances_buf.uop.buffer._buf,
          cand_ids_buf.uop.buffer._buf, cand_probs_buf.uop.buffer._buf,
          h_ids.ctypes.data, h_ids.nbytes, h_bpos.ctypes.data, h_bpos.nbytes,
          h_smeta.ctypes.data, h_smeta.nbytes, h_anc.ctypes.data, h_anc.nbytes,
          h_keys.ctypes.data, h_keys.nbytes, h_walks.ctypes.data, h_walks.nbytes,
          h_chances.ctypes.data, h_chances.nbytes, h_cids.ctypes.data, h_cids.nbytes,
          h_cprobs.ctypes.data, h_cprobs.nbytes,
        )
      except BaseException:
        for p in alloc_ptrs:
          _free_pinned_ptr(dev_obj, p)
        raise
    return st

  def draft_blocks(
    self,
    slot_ids: list[int],
    pending_toks: list[int],
    anchors: list[int],
    temps: list[float],
    seeds: list[int],
    *,
    top_ps: list[float] | None = None,
    min_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
    return_proposal: bool = False,
    max_tv: int | None = None,
    on_gpu_launched: Callable[[], None] | None = None,
    copy_outputs: bool = True,
    need_chances: bool = True,
    chain_vpre_dst: tuple[int, int, Any] | None = None,
    sync_on_chain: bool = True,
    capture_margins: bool = False,
  ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    self.last_draft_margins = None
    if capture_margins and chain_vpre_dst is not None:
      raise ValueError("capture_margins=True is incompatible with chain_vpre_dst")
    S = len(slot_ids)
    assert 1 <= S <= self.max_batch
    d_eff = self.depth if max_tv is None else min(self.depth, max(1, int(max_tv) - 1))
    blk_eff = self._effective_block_size(d_eff)
    (
      dgraph, ids_buf, bpos_buf, slot_meta_buf, anchors_buf, keys_buf,
      walks_buf, chances_buf, cand_ids_buf, cand_probs_buf,
      h_ids, h_bpos, h_smeta, h_anc, h_keys, h_walks, h_chances, h_cids, h_cprobs, _ptrs,
    ) = self._ensure_draft_state(S, draft_depth=d_eff)

    for si, (slot, pend, anc, tp, sd) in enumerate(zip(slot_ids, pending_toks, anchors, temps, seeds)):
      base_r = si * blk_eff
      if int(anc) < 0:
        h_ids[base_r : base_r + blk_eff] = 0
        h_bpos[base_r : base_r + blk_eff] = -1
        h_smeta[si, 0] = 0
        h_smeta[si, 1] = -1
        h_smeta[si, 2] = 0
        h_anc[si] = -1
        h_keys[si, :] = 0
        continue
      assert self.ring_end[slot] == anc, f"DFlash2 context gap on slot {slot}: ring_end={self.ring_end[slot]} != anchor={anc}"
      anc_i = int(anc)
      pend_i = int(pend)
      h_ids[base_r] = pend_i
      h_ids[base_r + 1 : base_r + blk_eff] = self.mask_token_id
      h_bpos[base_r : base_r + blk_eff] = anc_i + self._bpos_offsets[:blk_eff]
      h_smeta[si, 0] = int(slot)
      h_smeta[si, 1] = anc_i
      h_smeta[si, 2] = int(self.ring_from[slot])
      h_anc[si] = pend_i
      inv_t = (1.0 / float(tp)) if float(tp) > 1e-6 else 0.0
      lo, hi = _u64_to_i32_pair(sd)
      h_keys[si, 0] = lo
      h_keys[si, 1] = hi
      h_keys[si, 2] = _f32_to_i32(inv_t)
      h_keys[si, 3] = anc_i + 1
      h_keys[si, 4] = _f32_to_i32(float(top_ps[si]) if top_ps is not None else 1.0)
      h_keys[si, 5] = _f32_to_i32(float(min_ps[si]) if min_ps is not None else 0.0)
      h_keys[si, 6] = int(top_ks[si]) if top_ks is not None else 0

    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    dptrs = self._draft_dev_ptrs.get((S, d_eff))
    if dptrs is None:
      dptrs = (
        ids_buf.uop.buffer._buf, bpos_buf.uop.buffer._buf, slot_meta_buf.uop.buffer._buf,
        anchors_buf.uop.buffer._buf, keys_buf.uop.buffer._buf,
        walks_buf.uop.buffer._buf, chances_buf.uop.buffer._buf,
        cand_ids_buf.uop.buffer._buf, cand_probs_buf.uop.buffer._buf,
        h_ids.ctypes.data, h_ids.nbytes, h_bpos.ctypes.data, h_bpos.nbytes,
        h_smeta.ctypes.data, h_smeta.nbytes, h_anc.ctypes.data, h_anc.nbytes,
        h_keys.ctypes.data, h_keys.nbytes, h_walks.ctypes.data, h_walks.nbytes,
        h_chances.ctypes.data, h_chances.nbytes, h_cids.ctypes.data, h_cids.nbytes,
        h_cprobs.ctypes.data, h_cprobs.nbytes,
      )
      self._draft_dev_ptrs[(S, d_eff)] = dptrs
    (
      d_ids, d_bpos, d_smeta, d_anc, d_keys, d_walks, d_chances, d_cids, d_cprobs,
      hi_p, hi_nb, hb_p, hb_nb, hs_p, hs_nb, ha_p, ha_nb, hk_p, hk_nb,
      hw_p, hw_nb, hch_p, hch_nb, hci_p, hci_nb, hcp_p, hcp_nb,
    ) = dptrs
    check(cuda.cuMemcpyHtoDAsync_v2(d_ids, hi_p, hi_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_bpos, hb_p, hb_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_smeta, hs_p, hs_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_anc, ha_p, ha_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_keys, hk_p, hk_nb, stream))
    dgraph.run()
    if chain_vpre_dst is not None:
      v_d_cand, v_hc_nb, v_gexec_pre = chain_vpre_dst
      assert int(hw_nb) == int(v_hc_nb)
      if sync_on_chain:
        if self._ev_draft_done is None:
          ev = cuda.CUevent()
          check(cuda.cuEventCreate(ctypes.byref(ev), getattr(cuda, "CU_EVENT_DISABLE_TIMING", 2)))
          self._ev_draft_done = ev
        check(cuda.cuMemcpyDtoHAsync_v2(hw_p, d_walks, hw_nb, stream))
        if return_proposal:
          if need_chances:
            check(cuda.cuMemcpyDtoHAsync_v2(hch_p, d_chances, hch_nb, stream))
          check(cuda.cuMemcpyDtoHAsync_v2(hci_p, d_cids, hci_nb, stream))
          check(cuda.cuMemcpyDtoHAsync_v2(hcp_p, d_cprobs, hcp_nb, stream))
        check(cuda.cuEventRecord(self._ev_draft_done, stream))
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_cand, d_walks, v_hc_nb, stream))
        check(cuda.cuGraphLaunch(v_gexec_pre, stream))
        cuda.cuStreamQuery(stream)
        if on_gpu_launched is not None:
          on_gpu_launched()
        check(cuda.cuEventSynchronize(self._ev_draft_done))
      else:
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_cand, d_walks, v_hc_nb, stream))
        check(cuda.cuGraphLaunch(v_gexec_pre, stream))
        return (h_walks, h_chances, h_cids, h_cprobs) if return_proposal else h_walks
      if return_proposal:
        if copy_outputs:
          return h_walks.copy(), h_chances.copy(), h_cids.copy(), h_cprobs.copy()
        return h_walks, h_chances, h_cids, h_cprobs
      return h_walks.copy() if copy_outputs else h_walks
    check(cuda.cuMemcpyDtoHAsync_v2(hw_p, d_walks, hw_nb, stream))
    any_active = False
    cand_state = None
    if capture_margins:
      any_active = any(int(a) >= 0 for a in anchors)
      cand_state = self._draft_cand_states.get((S, d_eff))
      if any_active and cand_state is not None:
        check(cuda.cuMemcpyDtoHAsync_v2(cand_state[1].ctypes.data, cand_state[0].uop.buffer._buf, cand_state[1].nbytes, stream))
    if return_proposal:
      if need_chances:
        check(cuda.cuMemcpyDtoHAsync_v2(hch_p, d_chances, hch_nb, stream))
      check(cuda.cuMemcpyDtoHAsync_v2(hci_p, d_cids, hci_nb, stream))
      check(cuda.cuMemcpyDtoHAsync_v2(hcp_p, d_cprobs, hcp_nb, stream))
      if on_gpu_launched is not None:
        cuda.cuStreamQuery(stream)
        on_gpu_launched()
      check(cuda.cuStreamSynchronize(stream))
      if capture_margins:
        self.last_draft_margins = _extract_draft_margins_milli(
          cand_state[1] if (any_active and cand_state is not None) else None,
          None, temps, anchors, d_eff, cap=self.cap,
        )
      if copy_outputs:
        return h_walks.copy(), h_chances.copy(), h_cids.copy(), h_cprobs.copy()
      return h_walks, h_chances, h_cids, h_cprobs
    if on_gpu_launched is not None:
      cuda.cuStreamQuery(stream)
      on_gpu_launched()
    check(cuda.cuStreamSynchronize(stream))
    if capture_margins:
      self.last_draft_margins = _extract_draft_margins_milli(
        cand_state[1] if (any_active and cand_state is not None) else None,
        None, temps, anchors, d_eff, cap=self.cap,
      )
    return h_walks.copy() if copy_outputs else h_walks

  def copy_draft_proposal_slice_dev(self, S: int, src_depth: int, dst_depth: int) -> None:
    """Copy top-16 draft proposal slice [0:dst_depth] on device from src_depth graph buffers to dst_depth buffers."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    s_i, src_d, dst_d = int(S), int(src_depth), int(dst_depth)
    if not (1 <= s_i <= self.max_batch and 1 <= dst_d < src_d <= self.depth):
      raise ValueError(f"Invalid proposal slice copy: S={s_i}, src_depth={src_d}, dst_depth={dst_d}, depth={self.depth}")
    _, src_cids, src_cprobs = self.get_draft_device_buffers(s_i, draft_depth=src_d)
    _, dst_cids, dst_cprobs = self.get_draft_device_buffers(s_i, draft_depth=dst_d)
    dev_obj = Device[self.device]
    stream = dev_obj.streams[0]
    check(cuda.cuCtxSetCurrent(dev_obj.context))
    row_bytes = dst_d * 16 * 4
    src_stride = src_d * 16 * 4
    dst_stride = dst_d * 16 * 4
    for src_t, dst_t in ((src_cids, dst_cids), (src_cprobs, dst_cprobs)):
      sb = src_t.uop.buffer._buf
      db = dst_t.uop.buffer._buf
      src_base = int(getattr(sb, "value", sb))
      dst_base = int(getattr(db, "value", db))
      for r in range(s_i):
        check(cuda.cuMemcpyDtoDAsync_v2(dst_base + r * dst_stride, src_base + r * src_stride, row_bytes, stream))

  def _ensure_draft_tree_state(self, S: int, draft_depth: int | None = None):
    d_eff = self.depth if draft_depth is None else int(draft_depth)
    assert d_eff in (3, 7) and d_eff <= self.depth
    tv_blk = d_eff + 1
    blk_eff = self._effective_block_size(d_eff)
    key = (int(S), d_eff)
    st = self._draft_tree_states.get(key)
    if st is None:
      dev = self.device
      dev_obj = Device[dev]
      M = S * blk_eff
      M_draft = S * d_eff
      ids_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      bpos_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      slot_meta_buf = Tensor.zeros(S, 3, dtype=dtypes.int32, device=dev).realize()
      anchors_buf = Tensor.zeros(S, dtype=dtypes.int32, device=dev).realize()
      keys_buf = Tensor.zeros(S, 7, dtype=dtypes.int32, device=dev).realize()
      tree_toks_buf = Tensor.zeros(S, tv_blk, dtype=dtypes.int32, device=dev).realize()
      tree_meta_buf = Tensor.zeros(S, tv_blk, 4, dtype=dtypes.int32, device=dev).realize()
      tree_cids_buf = Tensor.zeros(S, d_eff, 16, dtype=dtypes.int32, device=dev).realize()
      tree_cprobs_buf = Tensor.zeros(S, d_eff, 16, dtype=dtypes.float32, device=dev).realize()

      alloc_ptrs: list[ctypes.c_void_p] = []
      try:
        h_ids, p_ids = _alloc_pinned_np(dev_obj, (M,), np.int32)
        alloc_ptrs.append(p_ids)
        h_bpos, p_bpos = _alloc_pinned_np(dev_obj, (M,), np.int32)
        alloc_ptrs.append(p_bpos)
        h_smeta, p_smeta = _alloc_pinned_np(dev_obj, (S, 3), np.int32)
        alloc_ptrs.append(p_smeta)
        h_anc, p_anc = _alloc_pinned_np(dev_obj, (S,), np.int32)
        alloc_ptrs.append(p_anc)
        h_keys, p_keys = _alloc_pinned_np(dev_obj, (S, 7), np.int32)
        alloc_ptrs.append(p_keys)
        h_ttoks, p_ttoks = _alloc_pinned_np(dev_obj, (S, tv_blk), np.int32)
        alloc_ptrs.append(p_ttoks)
        h_tmeta, p_tmeta = _alloc_pinned_np(dev_obj, (S, tv_blk, 4), np.int32)
        alloc_ptrs.append(p_tmeta)
        h_tcids, p_tcids = _alloc_pinned_np(dev_obj, (S, d_eff, 16), np.int32)
        alloc_ptrs.append(p_tcids)
        h_tcprobs, p_tcprobs = _alloc_pinned_np(dev_obj, (S, d_eff, 16), np.float32)
        alloc_ptrs.append(p_tcprobs)

        target = self.target
        assert target.embed_tokens_gpu is not None

        @TinyJit
        def _jit_draft_tree():
          x = cuda_embed_lookup(target.embed_tokens_gpu, ids_buf, pos_buf=None)
          for li, layer in enumerate(self.layers):
            y = cuda_rmsnorm_1d(x, layer.in_norm, eps=self.eps)
            dyn = self._lin(layer.a_proj, y)
            y2 = cuda_dflash2_conv(y, dyn, layer.a_base, which=0, block_size=blk_eff, group_size=self.conv_group_size)
            qkv = self._lin(layer.qkv, y2)
            q, kb, vb = cuda_dflash2_block_qkv(
              qkv, layer.q_norm, layer.k_norm, bpos_buf,
              q_heads=self.q_heads, kv_heads=self.kv_heads, eps=self.eps, theta=self.theta,
            )
            att = cuda_dflash2_attn(
              q, kb, vb, self.ring_bf16, slot_meta_buf, li,
              q_heads=self.q_heads, kv_heads=self.kv_heads, win=self.win,
              n_layers=self.n_layers, block_size=blk_eff, is_causal=self.is_causal,
            )
            a = self._lin(layer.o, att)
            x = cuda_dflash2_conv(a, dyn, layer.a_base, which=1, res=x, block_size=blk_eff, group_size=self.conv_group_size)

            y = cuda_rmsnorm_1d(x, layer.post_norm, eps=self.eps)
            dyn_m = self._lin(layer.m_proj, y)
            y2_m = cuda_dflash2_conv(y, dyn_m, layer.m_base, which=0, block_size=blk_eff, group_size=self.conv_group_size)
            gu = self._lin(layer.gu, y2_m)
            act = cuda_dflash2_swiglu(gu)
            am = self._lin(layer.down, act)
            x = cuda_dflash2_conv(am, dyn_m, layer.m_base, which=1, res=x, block_size=blk_eff, group_size=self.conv_group_size)

          y = cuda_rmsnorm_1d(x, self.norm, eps=self.eps)
          y_draft = y.reshape(S, blk_eff, self.hidden_size)[:, 1 : 1 + d_eff, :].contiguous().reshape(M_draft, self.hidden_size)
          logits = target._draft_lm_head(y_draft)
          g = self._lin(self.hproj, y_draft)
          t_toks, t_meta, t_cids, t_cprobs = cuda_dflash2_top16_tree_select(
            logits, g, anchors_buf, self.pred_bf16, self.succ_bf16, keys_buf,
            vocab_size=self.vocab_size, cap=self.cap, block=tv_blk,
            tree_toks_buf=tree_toks_buf, tree_meta_buf=tree_meta_buf,
            cand_ids_buf=tree_cids_buf, cand_probs_buf=tree_cprobs_buf,
          )
          Tensor.realize(t_toks, t_meta, t_cids, t_cprobs)

        dgraph = SimpleCUDAGraph(dev, _jit_draft_tree)
        st = (
          dgraph, ids_buf, bpos_buf, slot_meta_buf, anchors_buf, keys_buf,
          tree_toks_buf, tree_meta_buf, tree_cids_buf, tree_cprobs_buf,
          h_ids, h_bpos, h_smeta, h_anc, h_keys, h_ttoks, h_tmeta, h_tcids, h_tcprobs,
          (p_ids, p_bpos, p_smeta, p_anc, p_keys, p_ttoks, p_tmeta, p_tcids, p_tcprobs),
        )
        self._draft_tree_states[key] = st
        self._draft_tree_dev_ptrs[key] = (
          ids_buf.uop.buffer._buf, bpos_buf.uop.buffer._buf, slot_meta_buf.uop.buffer._buf,
          anchors_buf.uop.buffer._buf, keys_buf.uop.buffer._buf,
          tree_toks_buf.uop.buffer._buf, tree_meta_buf.uop.buffer._buf,
          tree_cids_buf.uop.buffer._buf, tree_cprobs_buf.uop.buffer._buf,
          h_ids.ctypes.data, h_ids.nbytes, h_bpos.ctypes.data, h_bpos.nbytes,
          h_smeta.ctypes.data, h_smeta.nbytes, h_anc.ctypes.data, h_anc.nbytes,
          h_keys.ctypes.data, h_keys.nbytes,
          h_ttoks.ctypes.data, h_ttoks.nbytes, h_tmeta.ctypes.data, h_tmeta.nbytes,
          h_tcids.ctypes.data, h_tcids.nbytes, h_tcprobs.ctypes.data, h_tcprobs.nbytes,
        )
      except BaseException:
        for p in alloc_ptrs:
          _free_pinned_ptr(dev_obj, p)
        raise
    return st

  def draft_trees(
    self,
    slot_ids: list[int],
    pending_toks: list[int],
    anchors: list[int],
    temps: list[float] | None = None,
    seeds: list[int] | None = None,
    *,
    top_ps: list[float] | None = None,
    min_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
    tree_temps: list[float] | None = None,
    max_tv: int | None = None,
    return_proposal: bool = False,
    on_gpu_launched: Callable[[], None] | None = None,
    copy_outputs: bool = True,
    chain_vpre_dst: tuple[int, int, int, int, Any] | None = None,
    sync_on_chain: bool = True,
  ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draft probability-guided or Gumbel-Top-K T_v in {4, 8} trees in topological order."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    S = len(slot_ids)
    assert 1 <= S <= self.max_batch and self.block_size == 8
    tv_i = 8 if max_tv is None else int(max_tv)
    assert tv_i in (4, 8)
    d_eff = tv_i - 1
    blk_eff = self._effective_block_size(d_eff)
    (
      dgraph, _ib, _bb, _smb, _ab, _kb, _ttb, _tmb, _tcib, _tcpb,
      h_ids, h_bpos, h_smeta, h_anc, h_keys, h_ttoks, h_tmeta, h_tcids, h_tcprobs, _ptrs,
    ) = self._ensure_draft_tree_state(S, draft_depth=d_eff)

    for si, (slot, pend, anc) in enumerate(zip(slot_ids, pending_toks, anchors)):
      base_r = si * blk_eff
      if int(anc) < 0:
        h_ids[base_r : base_r + blk_eff] = 0
        h_bpos[base_r : base_r + blk_eff] = -1
        h_smeta[si, 0] = 0
        h_smeta[si, 1] = -1
        h_smeta[si, 2] = 0
        h_anc[si] = -1
        h_keys[si, :] = 0
        continue
      assert self.ring_end[slot] == anc, f"DFlash2 context gap on slot {slot}: ring_end={self.ring_end[slot]} != anchor={anc}"
      anc_i = int(anc)
      pend_i = int(pend)
      h_ids[base_r] = pend_i
      h_ids[base_r + 1 : base_r + blk_eff] = self.mask_token_id
      h_bpos[base_r : base_r + blk_eff] = anc_i + self._bpos_offsets[:blk_eff]
      h_smeta[si, 0] = int(slot)
      h_smeta[si, 1] = anc_i
      h_smeta[si, 2] = int(self.ring_from[slot])
      h_anc[si] = pend_i
      if temps is not None:
        tp = float(temps[si])
        inv_t = (1.0 / tp) if tp > 1e-6 else 0.0
        sd = int(seeds[si]) if (seeds is not None and tp > 1e-6) else 0
        lo, hi = _u64_to_i32_pair(sd)
        h_keys[si, 0] = lo
        h_keys[si, 1] = hi
        h_keys[si, 2] = _f32_to_i32(inv_t)
        h_keys[si, 3] = anc_i + 1
        h_keys[si, 4] = _f32_to_i32(float(top_ps[si]) if top_ps is not None else 1.0)
        h_keys[si, 5] = _f32_to_i32(float(min_ps[si]) if min_ps is not None else 0.0)
        h_keys[si, 6] = int(top_ks[si]) if top_ks is not None else 0
      else:
        tt = float(tree_temps[si]) if (tree_temps is not None and float(tree_temps[si]) > 1e-6) else 1.0
        h_keys[si, :] = 0
        h_keys[si, 2] = _f32_to_i32(1.0 / tt)

    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    (
      d_ids, d_bpos, d_smeta, d_anc, d_keys, d_ttoks, d_tmeta, d_tcids, d_tcprobs,
      hi_p, hi_nb, hb_p, hb_nb, hs_p, hs_nb, ha_p, ha_nb, hk_p, hk_nb,
      htt_p, htt_nb, htm_p, htm_nb, htci_p, htci_nb, htcp_p, htcp_nb,
    ) = self._draft_tree_dev_ptrs[(S, d_eff)]
    check(cuda.cuMemcpyHtoDAsync_v2(d_ids, hi_p, hi_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_bpos, hb_p, hb_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_smeta, hs_p, hs_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_anc, ha_p, ha_nb, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(d_keys, hk_p, hk_nb, stream))
    dgraph.run()
    if chain_vpre_dst is not None:
      v_d_cand, v_hc_nb, v_d_tmeta, v_ht_nb, v_gexec_pre = chain_vpre_dst
      assert int(htt_nb) == int(v_hc_nb) and int(htm_nb) == int(v_ht_nb)
      if sync_on_chain:
        check(cuda.cuMemcpyDtoHAsync_v2(htt_p, d_ttoks, htt_nb, stream))
        check(cuda.cuMemcpyDtoHAsync_v2(htm_p, d_tmeta, htm_nb, stream))
        if return_proposal:
          check(cuda.cuMemcpyDtoHAsync_v2(htci_p, d_tcids, htci_nb, stream))
          check(cuda.cuMemcpyDtoHAsync_v2(htcp_p, d_tcprobs, htcp_nb, stream))
        if self._ev_draft_done is None:
          ev = cuda.CUevent()
          check(cuda.cuEventCreate(ctypes.byref(ev), getattr(cuda, "CU_EVENT_DISABLE_TIMING", 2)))
          self._ev_draft_done = ev
        check(cuda.cuEventRecord(self._ev_draft_done, stream))
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_cand, d_ttoks, v_hc_nb, stream))
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_tmeta, d_tmeta, v_ht_nb, stream))
        check(cuda.cuGraphLaunch(v_gexec_pre, stream))
        cuda.cuStreamQuery(stream)
        if on_gpu_launched is not None:
          on_gpu_launched()
        check(cuda.cuEventSynchronize(self._ev_draft_done))
      else:
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_cand, d_ttoks, v_hc_nb, stream))
        check(cuda.cuMemcpyDtoDAsync_v2(v_d_tmeta, d_tmeta, v_ht_nb, stream))
        check(cuda.cuGraphLaunch(v_gexec_pre, stream))
        return (h_ttoks, h_tmeta, h_tcids, h_tcprobs) if return_proposal else (h_ttoks, h_tmeta)
    else:
      check(cuda.cuMemcpyDtoHAsync_v2(htt_p, d_ttoks, htt_nb, stream))
      check(cuda.cuMemcpyDtoHAsync_v2(htm_p, d_tmeta, htm_nb, stream))
      if return_proposal:
        check(cuda.cuMemcpyDtoHAsync_v2(htci_p, d_tcids, htci_nb, stream))
        check(cuda.cuMemcpyDtoHAsync_v2(htcp_p, d_tcprobs, htcp_nb, stream))
      if on_gpu_launched is not None:
        cuda.cuStreamQuery(stream)
        on_gpu_launched()
      check(cuda.cuStreamSynchronize(stream))
    if return_proposal:
      if copy_outputs:
        return h_ttoks.copy(), h_tmeta.copy(), h_tcids.copy(), h_tcprobs.copy()
      return h_ttoks, h_tmeta, h_tcids, h_tcprobs
    if copy_outputs:
      return h_ttoks.copy(), h_tmeta.copy()
    return h_ttoks, h_tmeta

  def close(self) -> None:
    if not getattr(self, "device", ""):
      return
    dev_obj = None
    try:
      dev_obj = Device[self.device]
      from tinygrad.runtime.autogen import cuda
      cuda.cuCtxSetCurrent(dev_obj.context)
      cuda.cuStreamSynchronize(dev_obj.streams[0])
    except Exception:
      pass
    if getattr(self, "_ingest_blk_graph", None) is not None:
      try:
        self._ingest_blk_graph.close()
      except Exception:
        pass
      self._ingest_blk_graph = None
    draft_ptrs: list[ctypes.c_void_p] = []
    draft_states = getattr(self, "_draft_states", {})
    for st in draft_states.values():
      try:
        st[0].close()
      except Exception:
        pass
      draft_ptrs.extend(st[-1])
    if isinstance(draft_states, dict):
      draft_states.clear()
    draft_states_short = getattr(self, "_draft_states_short", {})
    for st in draft_states_short.values():
      try:
        st[0].close()
      except Exception:
        pass
      draft_ptrs.extend(st[-1])
    if isinstance(draft_states_short, dict):
      draft_states_short.clear()
    draft_cand_states = getattr(self, "_draft_cand_states", {})
    for _cb, _hc, p_cand in draft_cand_states.values():
      if p_cand is not None:
        draft_ptrs.append(p_cand)
    if isinstance(draft_cand_states, dict):
      draft_cand_states.clear()
    draft_tree_states = getattr(self, "_draft_tree_states", {})
    for st in draft_tree_states.values():
      try:
        st[0].close()
      except Exception:
        pass
      draft_ptrs.extend(st[-1])
    if isinstance(draft_tree_states, dict):
      draft_tree_states.clear()
    ingest_batch_states = getattr(self, "_ingest_batch_states", {})
    for st in ingest_batch_states.values():
      try:
        st[0].close()
      except Exception:
        pass
      if st[-1] is not None:
        draft_ptrs.append(st[-1])
    if isinstance(ingest_batch_states, dict):
      ingest_batch_states.clear()
    self._h_ingest_meta = None
    self._h_pf_meta = None
    self._h_pf_pb = None
    self._blk_ingest_in_use = [False] * 4
    self._pf_ingest_in_use = [False] * 4
    for ev_list in (getattr(self, "_blk_ingest_events", ()), getattr(self, "_pf_ingest_events", ())):
      for ev in ev_list:
        try:
          if dev_obj is not None:
            from tinygrad.runtime.autogen import cuda
            cuda.cuCtxSetCurrent(dev_obj.context)
            cuda.cuEventDestroy_v2(ev)
        except Exception:
          pass
    if hasattr(self, "_blk_ingest_events"):
      self._blk_ingest_events.clear()
    if hasattr(self, "_pf_ingest_events"):
      self._pf_ingest_events.clear()
    if getattr(self, "_ev_draft_done", None) is not None:
      try:
        if dev_obj is not None:
          from tinygrad.runtime.autogen import cuda
          cuda.cuCtxSetCurrent(dev_obj.context)
          cuda.cuEventDestroy_v2(self._ev_draft_done)
      except Exception:
        pass
      self._ev_draft_done = None
    if dev_obj is not None:
      _free_pinned_ptr(dev_obj, getattr(self, "_p_ingest_meta", None))
      _free_pinned_ptr(dev_obj, getattr(self, "_p_pf_meta", None))
      _free_pinned_ptr(dev_obj, getattr(self, "_p_pf_pb", None))
      for p in draft_ptrs:
        _free_pinned_ptr(dev_obj, p)
    self._p_ingest_meta = None
    self._p_pf_meta = None
    self._p_pf_pb = None

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass
