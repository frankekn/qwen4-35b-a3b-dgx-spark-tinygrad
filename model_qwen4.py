"""Qwen4-35B-A3B 40-layer standalone TinyGrad CUDA inference engine for DGX Spark (GB10 sm_121a).

Architecture (verified against HF modeling_qwen4_moe.py):
- 40 layers = 10 x (3 x Gated DeltaNet [H_K=16, H_V=32, D=128] + 1 x Qwen Sparse Attention [H_Q=16, H_KV=2, D=256])
- 256 routed experts (top-8, inter=512, sm_121a NVFP4) + 1 shared expert (inter=512, MXFP8)
- 4-stream Hyper-Connections (hc_count=4, hc_lowrank=256, lossless 12-bit bf16x)
- Layer 1 Per-Layer N-gram Embedding (PLE, 160M x 128, O_DIRECT + io_uring + S3-FIFO MXFP8/NVFP4/BF16)
- Lossless 12-bit bf16x 248,320-vocab LM Head
- Dual-stage overlapped B=1 CUDA Graph (Layer 0 overlapped with NVMe PLE), Dual-slot async T_CHUNK CUDA Graph Prefill,
  PrefixCheckpointCache, Multi-Way Batch decoding, Hybrid MTP (K=2), and DFlash2 / Batched DFlash2 speculative decoding
"""

from __future__ import annotations

from collections import OrderedDict, deque
import ctypes
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
try:
  from tinygrad.runtime.autogen import cuda as _cuda
  from tinygrad.runtime.ops_cuda import check as _cuda_check
except Exception:
  _cuda = None
  _cuda_check = None

from bf16x_qwen4 import (
  cuda_bf16x_hc_down_inj,
  cuda_bf16x_hc_up_mix,
  cuda_dense_bf16x_gemm,
  pack_bf16_to_bf16x,
)
from cuda_kernels_qwen4 import (
  cuda_add3,
  cuda_argmax_batch_f32,
  cuda_argmax_f32,
  cuda_bf16_linear,
  cuda_bf16_ple_decode,
  cuda_bf16_router_bm4,
  cuda_bf16_router_tc,
  cuda_causal_conv1d_silu_ring_inplace,
  cuda_causal_conv1d_silu_ring_verify_batch,
  cuda_causal_conv1d_silu_ring_verify_tree,
  cuda_conv1d_ring_tree_commit,
  cuda_copy_slot_to_base,
  cuda_dflash2_accept_block,
  cuda_dflash2_accept_tree,
  cuda_embed_lookup,
  cuda_expand_hyper_x,
  cuda_fp32_to_bf16,
  cuda_gather_last_row,
  cuda_gather_last_valid_row_batch,
  cuda_gdn_recurrence_commit,
  cuda_gdn_recurrence_fused_inplace,
  cuda_gdn_recurrence_verify_batch,
  cuda_gdn_recurrence_verify_ro,
  cuda_gdn_recurrence_verify_ro_fused,
  cuda_gdn_recurrence_verify_ro_fused_tree,
  cuda_grouped_rmsnorm,
  cuda_grouped_rmsnorm_bf16,
  cuda_hc_inject_add,
  cuda_hc_inject_and_grouped_rmsnorm,
  cuda_moe_group_sort,
  cuda_moe_group_sort_compact,
  cuda_moe_group_sort_tiles,
  cuda_moe_group_sort_tiles_xbf16,
  cuda_moe_init_shared_out,
  cuda_moe_weighted_sum_add,
  cuda_mtp_add_broadcast,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_gate_up_silu,
  cuda_mxfp8_moe_compact_down,
  cuda_mxfp8_moe_compact_gu_silu,
  cuda_mxfp8_moe_down_wsum_t1,
  cuda_mxfp8_moe_gate_up_silu,
  cuda_mxfp8_moe_grouped_tc_down,
  cuda_mxfp8_moe_grouped_tc_down_wsum_striped,
  cuda_mxfp8_moe_grouped_tc_gu,
  cuda_mxfp8_moe_grouped_tc_gu_q,
  cuda_mxfp8_ple_decode,
  cuda_quant_mxfp8,
  cuda_nvfp4_draft_lm_head,
  cuda_nvfp4_moe_compact_down,
  cuda_nvfp4_moe_compact_gu_silu,
  cuda_nvfp4_moe_down_bf16in,
  cuda_nvfp4_moe_down_wsum_t1,
  cuda_nvfp4_moe_gate_up_silu,
  cuda_nvfp4_moe_grouped_down,
  cuda_nvfp4_moe_grouped_fp4tc_down_add,
  cuda_nvfp4_moe_grouped_fp4tc_gu,
  cuda_nvfp4_moe_grouped_gate_up_silu,
  cuda_nvfp4_moe_splitgu_bf16tc,
  cuda_nvfp4_moe_tiled_bf16tc_down,
  cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in,
  cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped,
  cuda_nvfp4_moe_tiled_bf16tc_gu,
  cuda_nvfp4_moe_tiled_bf16tc_gu_bf16,
  cuda_nvfp4_ple_decode,
  cuda_nvfp4_sep_gemv,
  cuda_ple_gate_and_norm,
  cuda_ple_resident_gather,
  cuda_qsa_flash_attn,
  cuda_qsa_flash_attn_tree,
  cuda_qsa_indexer_topk,
  cuda_qsa_indexer_topk_tree,
  cuda_qsa_prep_and_cache_update_fused,
  cuda_qsa_prep_and_cache_update_fused_nvfp4,
  cuda_qsa_prep_and_cache_update_fused_tree,
  cuda_qsa_tree_commit_idx_ring,
  cuda_qsa_tree_commit_kv,
  cuda_qsa_update_idx_blocks,
  cuda_quant_nvfp4,
  cuda_rmsnorm_1d,
  cuda_rmsnorm_gated_sigmoid,
  cuda_router_topk,
  cuda_router_topk_group_sort_compact,
  cuda_router_topk_group_sort_tiles_xbf16,
  cuda_router_topk_xbf16,
  cuda_taps_tree_commit,
  cuda_topk_batch_f32,
  cuda_write_tap_slice_bf16,
  cuda_write_tok_col_batch,
  cuda_write_tok_from_last_valid_batch,
)
from cuda_runtime import (
  Qwen4BatchDecodeGraphRunner,
  Qwen4BatchMTPGraphRunner,
  Qwen4DFlash2VerifyGraphRunner,
  Qwen4DecodeGraphRunner,
  Qwen4PrefillGraphRunner,
  SimpleCUDAGraph,
  _alloc_pinned_np,
  _free_pinned_ptr,
  _supports_hw_fp4,
  _supports_sm12x_block_scaled_mma,
  validate_cuda_runtime_env,
)
from dflash2_qwen4 import DFlash2ConfidenceController, DFlash2Qwen4Drafter
from ple_nvme import PLEPrefetcher, PLEStorage, batch_row_ids, batch_tree_row_ids
from prefix_radix import RadixPrefixCache
from quant_sm121 import dequant_mxfp8_cuda, quantize_mxfp8_cuda, quantize_nvfp4_cuda
from safetensors_io import ShardedSafetensorsReader, bf16_bytes_to_f32, packed_parent_lock
from tokenizer_qwen4 import Qwen4Tokenizer, load_qwen4_tokenizer
from vision_qwen4 import (
  Qwen4VisionModel,
  compute_interleaved_mrope_cos_sin,
  compute_rope_index,
  expand_image_pad_ids,
  load_image_rgb,
  preprocess_images,
)


def read_meminfo_gib() -> dict[str, float]:
  out: dict[str, float] = {}
  with open("/proc/meminfo", "r", encoding="utf-8") as f:
    for line in f:
      k, rest = line.split(":", 1)
      if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
        out[k] = int(rest.strip().split()[0]) / (1024.0 * 1024.0)
  return out


class PrefillCancelledError(RuntimeError):
  """Raised when a chunked prefill is cancelled via cancel_check."""


def _apply_penalties(
  logits: np.ndarray,
  repetition_penalty: float = 1.0,
  presence_penalty: float = 0.0,
  seen_tokens: set[int] | None = None,
) -> np.ndarray:
  if not seen_tokens or (repetition_penalty == 1.0 and presence_penalty == 0.0):
    return logits
  out = np.array(logits, dtype=np.float32, copy=True)
  v = out.size
  for tid in seen_tokens:
    if 0 <= tid < v:
      val = float(out[tid])
      if repetition_penalty != 1.0:
        val = (val * repetition_penalty) if val < 0.0 else (val / repetition_penalty)
      if presence_penalty != 0.0:
        val -= presence_penalty
      out[tid] = val
  return out


def _filtered_distribution(
  logits: np.ndarray,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 0,
  min_p: float = 0.0,
  repetition_penalty: float = 1.0,
  presence_penalty: float = 0.0,
  seen_tokens: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Return (token_indices, normalized_probs_f64) for exact sampling or speculative rejection."""
  x = _apply_penalties(logits, repetition_penalty, presence_penalty, seen_tokens)
  if temperature <= 0.0:
    return np.array([int(np.argmax(x))], dtype=np.int64), np.array([1.0], dtype=np.float64)

  v = x.size
  inv_t = 1.0 / float(temperature)
  if top_k > 0 and top_k < v:
    x_sel = np.where(np.isnan(x), -np.inf, x) if np.isnan(x).any() else x
    kth_val = float(np.partition(x_sel, -top_k)[-top_k])
    gt_idx = np.flatnonzero(x_sel > kth_val)
    if gt_idx.size < top_k:
      eq_idx = np.flatnonzero(x_sel == kth_val)[:(top_k - gt_idx.size)]
      idx = np.concatenate([gt_idx, eq_idx]).astype(np.int64)
    else:
      idx = gt_idx[:top_k].astype(np.int64)
    order_k = np.lexsort((idx, -x_sel[idx]))
    idx = idx[order_k]
    sub = x_sel[idx].astype(np.float64) * inv_t
  else:
    idx = np.arange(v, dtype=np.int64)
    sub = x.astype(np.float64) * inv_t
  sub -= float(np.max(sub))
  probs = np.exp(sub)
  s = float(np.sum(probs))
  if not np.isfinite(s) or s <= 0.0:
    return np.array([int(np.argmax(x))], dtype=np.int64), np.array([1.0], dtype=np.float64)
  probs /= s

  if 0.0 < min_p <= 1.0:
    p_max = float(np.max(probs))
    mask = probs >= (float(min_p) * p_max)
    if np.any(mask):
      idx = idx[mask]
      probs = probs[mask]
      probs /= float(np.sum(probs))

  if 0.0 < top_p < 1.0 and probs.size > 1:
    order = np.lexsort((idx, -probs))
    cs = np.cumsum(probs[order])
    cut = int(np.searchsorted(cs, float(top_p))) + 1
    keep = order[:max(1, min(cut, order.size))]
    idx = idx[keep]
    probs = probs[keep]
    probs /= float(np.sum(probs))

  return idx, probs


def sample_logits(
  logits: np.ndarray,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 0,
  min_p: float = 0.0,
  repetition_penalty: float = 1.0,
  presence_penalty: float = 0.0,
  seen_tokens: set[int] | None = None,
  rng: np.random.Generator | None = None,
) -> int:
  """Sample a single token ID from 1D float32 logits with exact top-k / min-p / top-p / penalties."""
  idx, probs = _filtered_distribution(
    logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
    repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, seen_tokens=seen_tokens,
  )
  if idx.size == 1:
    return int(idx[0])
  if rng is None:
    rng = np.random.default_rng()
  return int(idx[int(rng.choice(idx.size, p=probs))])


def _filtered_distribution_from_topk(
  top_vals: np.ndarray,
  top_idx: np.ndarray,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 20,
  min_p: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
  """Exact filtered (idx, probs_f64) from sorted descending GPU top-K buffers (<0.02 ms)."""
  k_top = int(top_k)
  n_arr = int(top_idx.shape[0])
  if k_top > 0 and k_top <= n_arr and int(top_idx[k_top - 1]) >= 0:
    k_use = k_top
  else:
    valid_n = int((top_idx >= 0).sum())
    k_use = min(valid_n, k_top) if k_top > 0 else valid_n
  if k_use <= 0:
    return np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float64)
  idx = top_idx[:k_use].astype(np.int64, copy=False)
  if temperature <= 0.0 or k_use == 1:
    return np.array([int(idx[0])], dtype=np.int64), np.array([1.0], dtype=np.float64)
  sub = top_vals[:k_use].astype(np.float64)
  sub *= (1.0 / float(temperature))
  sub -= float(sub[0])
  probs = np.exp(sub)
  s = float(probs.sum())
  if not math.isfinite(s) or s <= 0.0:
    return np.array([int(idx[0])], dtype=np.int64), np.array([1.0], dtype=np.float64)
  probs /= s
  if 0.0 < min_p <= 1.0:
    mask = probs >= (float(min_p) * float(probs[0]))
    if mask.any():
      idx = idx[mask]
      probs = probs[mask]
      probs /= float(probs.sum())
  if 0.0 < top_p < 1.0 and probs.size > 1:
    cs = probs.cumsum()
    cut = int(cs.searchsorted(float(top_p))) + 1
    k_keep = max(1, min(cut, probs.size))
    idx = idx[:k_keep]
    probs = probs[:k_keep]
    probs /= float(probs.sum())
  return idx, probs


def _filtered_lists_from_topk(
  top_vals: np.ndarray,
  top_idx: np.ndarray,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 20,
  min_p: float = 0.0,
) -> tuple[list[int], list[float]]:
  """Fast pure-Python filtered (ids, probs) from sorted descending GPU top-K row."""
  k_top = int(top_k)
  n_arr = int(top_idx.shape[0])
  if k_top > 0 and k_top <= n_arr and int(top_idx[k_top - 1]) >= 0:
    k_use = k_top
  else:
    valid_n = int((top_idx >= 0).sum())
    k_use = min(valid_n, k_top) if k_top > 0 else valid_n
  if k_use <= 0:
    return [0], [1.0]
  if temperature <= 0.0 or k_use == 1:
    return [int(top_idx[0])], [1.0]
  inv_t = 1.0 / float(temperature)
  v_list = top_vals[:k_use].tolist()
  i_list = top_idx[:k_use].tolist()
  v0 = v_list[0] * inv_t
  exps = [math.exp(v * inv_t - v0) for v in v_list]
  s = math.fsum(exps)
  if not math.isfinite(s) or s <= 0.0:
    return [int(i_list[0])], [1.0]
  inv_s = 1.0 / s
  probs = [e * inv_s for e in exps]
  if 0.0 < min_p <= 1.0:
    thresh = float(min_p) * probs[0]
    filt = [(idx_v, p_v) for idx_v, p_v in zip(i_list, probs) if p_v >= thresh]
    if filt:
      i_list = [x[0] for x in filt]
      probs = [x[1] for x in filt]
      inv_s2 = 1.0 / math.fsum(probs)
      probs = [p_v * inv_s2 for p_v in probs]
  if 0.0 < top_p < 1.0 and len(probs) > 1:
    tp = float(top_p)
    cum = 0.0
    k_keep = 0
    for p_v in probs:
      cum += p_v
      k_keep += 1
      if cum >= tp:
        break
    if k_keep < len(probs):
      i_list = i_list[:k_keep]
      probs = probs[:k_keep]
      inv_s3 = 1.0 / math.fsum(probs)
      probs = [p_v * inv_s3 for p_v in probs]
  return i_list, probs


def _next_in_thinking(
  in_thinking: bool,
  tid: int,
  think_close_id: int | None,
  think_open_id: int | None,
) -> bool:
  if in_thinking:
    if think_close_id is not None and think_close_id >= 0 and tid == think_close_id:
      return False
  elif think_open_id is not None and think_open_id >= 0 and tid == think_open_id:
    return True
  return in_thinking


def _extract_temp_switch(p: dict[str, Any]) -> tuple[float, float, bool, int | None, int | None]:
  temp = float(p.get("temperature", 0.0))
  raw_alt = p.get("alt_temperature")
  alt_temp = temp if raw_alt is None else float(raw_alt)
  in_thk = bool(p.get("in_thinking", False))
  raw_tc = p.get("think_close_id")
  raw_to = p.get("think_open_id")
  tc = int(raw_tc) if (raw_tc is not None and int(raw_tc) >= 0) else None
  to = int(raw_to) if (raw_to is not None and int(raw_to) >= 0) else None
  if alt_temp == temp or (tc is None and to is None):
    return temp, temp, in_thk, None, None
  return temp, alt_temp, in_thk, tc, to


def _block_pos_temperatures(
  d_list: Sequence[int],
  temperature: float,
  alt_temperature: float | None,
  in_thinking: bool,
  think_close_id: int | None,
  think_open_id: int | None,
) -> list[float]:
  t0 = float(temperature)
  alt_t = t0 if alt_temperature is None else float(alt_temperature)
  tc = int(think_close_id) if (think_close_id is not None and int(think_close_id) >= 0) else None
  to = int(think_open_id) if (think_open_id is not None and int(think_open_id) >= 0) else None
  init_thk = bool(in_thinking)
  has_switch = (alt_t != t0) and (tc is not None or to is not None)
  temps = [t0]
  cur_thk = init_thk
  for tid in d_list:
    if has_switch:
      cur_thk = _next_in_thinking(cur_thk, int(tid), tc, to)
    temps.append(t0 if (not has_switch or cur_thk == init_thk) else alt_t)
  return temps


def _verify_dflash2_block_dist_fn(
  drafts: np.ndarray,
  get_target_dist: Callable[[int], tuple[list[int], list[float]]],
  q_ids: np.ndarray | None,
  q_probs: np.ndarray | None,
  rng: np.random.Generator,
) -> tuple[list[int], int]:
  """Sun et al., Block Verification (Algorithm 2), using a lazy per-position target distribution."""
  d_list = drafts.tolist()
  depth = len(d_list)
  rows: list[tuple[list[int], list[float], dict[int, int] | None] | None] = [None] * depth
  weights = [1.0]
  w_cur = 1.0

  if q_ids is None or q_probs is None:
    q_ids_l = [[tok] for tok in d_list]
    q_probs_l = [[1.0] for _ in range(depth)]
  else:
    q_ids_l = q_ids.tolist()
    q_probs_l = q_probs.tolist()

  for k in range(depth):
    if w_cur <= 0.0:
      weights.append(0.0)
      continue
    ids_k, p_k = get_target_dist(k)
    rows[k] = (ids_k, p_k, None)
    tok = d_list[k]
    try:
      j_hit = ids_k.index(tok)
      px = p_k[j_hit]
    except ValueError:
      px = 0.0
    qx = 0.0
    for qid_v, qp_v in zip(q_ids_l[k], q_probs_l[k]):
      if qid_v == tok:
        qx += qp_v
    w_cur = min(1.0, w_cur * px / qx) if qx > 0.0 else 0.0
    weights.append(w_cur)

  if rng.binomial(1, weights[-1]):
    ids_out, probs_out = get_target_dist(depth)
    keep = depth
  else:
    ids_out = [0]
    probs_out = [1.0]
    for keep in range(depth - 1, -1, -1):
      wk = weights[keep]
      if keep > 0 and wk <= 0.0:
        continue
      row_k = rows[keep]
      if row_k is None:
        ids_k, p_k = get_target_dist(keep)
        pos_map = {tid: j for j, tid in enumerate(ids_k)}
      else:
        ids_k, p_k, pos_map = row_k
        if pos_map is None:
          pos_map = {tid: j for j, tid in enumerate(ids_k)}
      res = [wk * pv for pv in p_k]
      for qid_v, qp_v in zip(q_ids_l[keep], q_probs_l[keep]):
        if qp_v > 0.0:
          jm = pos_map.get(qid_v)
          if jm is not None:
            nv = res[jm] - qp_v
            res[jm] = nv if nv > 0.0 else 0.0
      mass = math.fsum(res)
      if keep == 0 or (mass > 0.0 and rng.binomial(1, min(1.0, mass / (mass + (1.0 - wk))))):
        ids_out = ids_k
        if mass > 0.0:
          inv_m = 1.0 / mass
          probs_out = [rv * inv_m for rv in res]
        else:
          probs_out = p_k
        break

  next_token = int(rng.choice(ids_out, p=probs_out))
  return [*d_list[:keep], next_token], keep


def _verify_dflash2_topk_block(
  drafts: np.ndarray, topv: np.ndarray, topi: np.ndarray,
  q_ids: np.ndarray | None, q_probs: np.ndarray | None,
  temperature: float, top_p: float, top_k: int, min_p: float, rng: np.random.Generator,
  *,
  alt_temperature: float | None = None,
  in_thinking: bool = False,
  think_close_id: int | None = None,
  think_open_id: int | None = None,
) -> tuple[list[int], int]:
  """Sun et al., Block Verification (Algorithm 2), over GPU top-K target supports."""
  temps = _block_pos_temperatures(
    drafts.tolist(), temperature, alt_temperature, in_thinking, think_close_id, think_open_id,
  )

  def _dist_j(j: int) -> tuple[list[int], list[float]]:
    tj = temps[j]
    if tj <= 0.0:
      return [int(topi[j, 0])], [1.0]
    return _filtered_lists_from_topk(topv[j], topi[j], tj, top_p, top_k, min_p)

  return _verify_dflash2_block_dist_fn(drafts, _dist_j, q_ids, q_probs, rng)


def _certify_penalized_topk(
  top_vals: np.ndarray,
  top_idx: np.ndarray,
  *,
  top_k: int,
  repetition_penalty: float = 1.0,
  presence_penalty: float = 0.0,
  seen_tokens: set[int] | frozenset[int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
  """Certify exact global top-K penalized logits using only GPU Top-K_out candidates.

  For repetition_penalty >= 1.0 and presence_penalty >= 0.0, penalization is monotonically
  non-increasing across the entire vocabulary. If the k-th penalized score among the
  top-K_out candidates strictly exceeds the K_out-th unpenalized score, no excluded token
  can enter or tie the true global top-K.
  """
  if repetition_penalty < 1.0 or presence_penalty < 0.0 or top_k <= 0:
    return None
  valid_n = int(np.sum(top_idx >= 0))
  if valid_n < top_k:
    return None
  vals_sub = top_vals[:valid_n]
  idx_sub = top_idx[:valid_n]
  if not np.all(np.isfinite(vals_sub)):
    return None
  floor_val = float(vals_sub[valid_n - 1])
  if not seen_tokens or (repetition_penalty == 1.0 and presence_penalty == 0.0):
    if valid_n == top_k or float(vals_sub[top_k - 1]) > floor_val:
      return vals_sub[:top_k], idx_sub[:top_k]
    return None

  pen_vals = np.array(vals_sub, dtype=np.float32, copy=True)
  pen_idx = np.asarray(idx_sub, dtype=np.int32)
  rep = float(repetition_penalty)
  pres = float(presence_penalty)
  for pos_i in range(valid_n):
    if int(pen_idx[pos_i]) in seen_tokens:
      val = float(pen_vals[pos_i])
      if rep != 1.0:
        val = (val * rep) if val < 0.0 else (val / rep)
      if pres != 0.0:
        val -= pres
      pen_vals[pos_i] = np.float32(val)
  order = np.lexsort((pen_idx, -pen_vals))
  pen_vals = pen_vals[order]
  pen_idx = pen_idx[order]
  if float(pen_vals[top_k - 1]) > floor_val:
    return pen_vals[:top_k], pen_idx[:top_k]
  return None


def _try_verify_dflash2_penalized_cert(
  drafts: np.ndarray, topv: np.ndarray, topi: np.ndarray,
  q_ids: np.ndarray | None, q_probs: np.ndarray | None,
  temperature: float, top_p: float, top_k: int, min_p: float,
  rep_pen: float, pres_pen: float, seen_tokens: set[int] | frozenset[int] | None,
  top_k_out: int, rng: np.random.Generator | None,
) -> tuple[list[int], int] | None:
  """Certified exact penalized Top-K + Block Verification without full-vocab read_vlogits()."""
  if rep_pen < 1.0 or pres_pen < 0.0 or top_k_out < 1:
    return None
  v_depth = int(drafts.size)
  if temperature <= 0.0:
    if seen_tokens is None:
      n_acc = 0
      emitted: list[int] = []
      for k in range(v_depth):
        t_pred = int(topi[k, 0])
        emitted.append(t_pred)
        if t_pred == int(drafts[k]):
          n_acc += 1
        else:
          return emitted, n_acc
      emitted.append(int(topi[v_depth, 0]))
      return emitted, n_acc
    cur_seen = set(seen_tokens)
    n_acc = 0
    emitted = []
    for k in range(v_depth):
      res = _certify_penalized_topk(
        topv[k], topi[k], top_k=1, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=cur_seen,
      )
      if res is None:
        return None
      t_pred = int(res[1][0])
      emitted.append(t_pred)
      if t_pred == int(drafts[k]):
        n_acc += 1
        cur_seen.add(t_pred)
      else:
        return emitted, n_acc
    res_b = _certify_penalized_topk(
      topv[v_depth], topi[v_depth], top_k=1, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=cur_seen,
    )
    if res_b is None:
      return None
    emitted.append(int(res_b[1][0]))
    return emitted, n_acc

  if not (1 <= top_k <= top_k_out) or rng is None:
    return None
  if seen_tokens is None:
    return _verify_dflash2_topk_block(drafts, topv, topi, q_ids, q_probs, temperature, top_p, top_k, min_p, rng)

  cur_seen = set(seen_tokens)
  cert_tv = np.empty((v_depth + 1, top_k), dtype=np.float32)
  cert_ti = np.empty((v_depth + 1, top_k), dtype=np.int32)
  for j in range(v_depth + 1):
    res = _certify_penalized_topk(
      topv[j], topi[j], top_k=top_k, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=cur_seen,
    )
    if res is None:
      return None
    cert_tv[j] = res[0]
    cert_ti[j] = res[1]
    if j < v_depth:
      cur_seen.add(int(drafts[j]))
  return _verify_dflash2_topk_block(drafts, cert_tv, cert_ti, q_ids, q_probs, temperature, top_p, top_k, min_p, rng)


def _verify_dflash2_penalized_or_full_block(
  drafts: np.ndarray,
  topv: np.ndarray,
  topi: np.ndarray,
  read_full_logits: Callable[[], np.ndarray],
  q_ids: np.ndarray | None,
  q_probs: np.ndarray | None,
  temperature: float,
  top_p: float,
  top_k: int,
  min_p: float,
  rep_pen: float,
  pres_pen: float,
  seen_tokens: set[int] | frozenset[int] | None,
  top_k_out: int,
  rng: np.random.Generator | None,
  *,
  alt_temperature: float | None = None,
  in_thinking: bool = False,
  think_close_id: int | None = None,
  think_open_id: int | None = None,
) -> tuple[list[int], int]:
  """Verify DFlash2 drafts with uniform Block Verification across certified GPU top-K and full-vocab fallback.

  Certification only decides whether target probabilities for position j come from topv/topi
  or a lazy full-vocab read; every draft realization uses the identical verification rule so
  later draft tokens cannot shift the first-token acceptance marginal.
  """
  d_list = drafts.tolist()
  v_depth = len(d_list)
  temps = _block_pos_temperatures(
    d_list, temperature, alt_temperature, in_thinking, think_close_id, think_open_id,
  )
  has_penalty = (seen_tokens is not None) and (rep_pen != 1.0 or pres_pen != 0.0)
  can_cert_dir = (rep_pen >= 1.0 and pres_pen >= 0.0 and top_k_out >= 1)

  def _seen_at(pos: int) -> set[int] | None:
    if seen_tokens is None:
      return None
    if pos == 0:
      return set(seen_tokens)
    s_j = set(seen_tokens)
    s_j.update(d_list[:pos])
    return s_j

  def _greedy_tok(pos: int) -> int:
    seen_j = _seen_at(pos)
    if not has_penalty or not seen_j:
      if top_k_out >= 1 and int(topi[pos, 0]) >= 0:
        return int(topi[pos, 0])
    elif can_cert_dir:
      res = _certify_penalized_topk(
        topv[pos], topi[pos], top_k=1, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=seen_j,
      )
      if res is not None:
        return int(res[1][0])
    logits_j = _apply_penalties(read_full_logits()[pos], rep_pen, pres_pen, seen_j)
    return int(np.argmax(logits_j))

  if all(t <= 0.0 for t in temps):
    n_acc = 0
    emitted: list[int] = []
    for k in range(v_depth):
      t_pred = _greedy_tok(k)
      emitted.append(t_pred)
      if t_pred == int(d_list[k]):
        n_acc += 1
      else:
        return emitted, n_acc
    emitted.append(_greedy_tok(v_depth))
    return emitted, n_acc

  use_rng = np.random.default_rng() if rng is None else rng

  def _get_target_dist(pos: int) -> tuple[list[int], list[float]]:
    t_pos = temps[pos]
    if t_pos <= 0.0:
      return [_greedy_tok(pos)], [1.0]
    if 1 <= top_k <= top_k_out:
      if not has_penalty:
        return _filtered_lists_from_topk(topv[pos], topi[pos], t_pos, top_p, top_k, min_p)
      if can_cert_dir:
        cert = _certify_penalized_topk(
          topv[pos], topi[pos], top_k=top_k, repetition_penalty=rep_pen, presence_penalty=pres_pen,
          seen_tokens=_seen_at(pos),
        )
        if cert is not None:
          return _filtered_lists_from_topk(cert[0], cert[1], t_pos, top_p, top_k, min_p)
    idx_f, probs_f = _filtered_distribution(
      read_full_logits()[pos],
      temperature=t_pos, top_p=top_p, top_k=top_k, min_p=min_p,
      repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=_seen_at(pos),
    )
    return idx_f.tolist(), probs_f.tolist()

  return _verify_dflash2_block_dist_fn(drafts, _get_target_dist, q_ids, q_probs, use_rng)


def _append_step_tokens(
  generated: list[int],
  emitted: list[int],
  stop: set[int],
  max_new_tokens: int,
) -> tuple[int, bool]:
  added = 0
  for tok in emitted:
    generated.append(tok)
    added += 1
    if tok in stop:
      return added, True
    if len(generated) >= max_new_tokens:
      return added, False
  return added, False


_CONTEXT_COPY_NGRAM: int = 6
_CONTEXT_COPY_MIN_MATCH: int = 10


class ContextCopyIndex:
  """Incremental k-gram suffix index over a slot's committed history for lossless copy speculation."""

  def __init__(
    self,
    max_bucket: int = 16,
    max_match_scan: int = 32,
    max_window: int = 32768,
    ngram: int = _CONTEXT_COPY_NGRAM,
  ):
    self._max_bucket = max(1, int(max_bucket))
    self._max_match_scan = max(4, int(max_match_scan))
    self._max_window = max(64, int(max_window)) if (max_window is not None and int(max_window) > 0) else 0
    self._ngram = max(3, int(ngram))
    self._tokens: list[int] = []
    self._base_offset: int = 0
    self._head_sig: tuple[int, ...] = ()
    self._idx: dict[tuple[int, ...], int | deque[int]] = {}

  def reset(self) -> None:
    self._tokens.clear()
    self._base_offset = 0
    self._head_sig = ()
    self._idx.clear()

  def sync(self, history: list[int]) -> None:
    n_cur = len(self._tokens)
    n_new = len(history)
    cur_end = self._base_offset + n_cur
    sig_len = len(self._head_sig)
    if (
      n_new < cur_end
      or self._base_offset > n_new
      or (sig_len > 0 and tuple(int(t) for t in history[self._base_offset : self._base_offset + sig_len]) != self._head_sig)
      or (n_cur > 0 and int(history[cur_end - 1]) != self._tokens[n_cur - 1])
    ):
      self.reset()
      n_cur = 0
      cur_end = 0
    if n_cur == 0:
      self._base_offset = (n_new - self._max_window) if (self._max_window > 0 and n_new > self._max_window) else 0
      cur_end = self._base_offset
    elif self._max_window > 0:
      compact_lim = self._max_window + min(8192, max(16, self._max_window // 4))
      if (n_new - self._base_offset) > compact_lim:
        self.reset()
        self._base_offset = n_new - self._max_window
        n_cur = 0
        cur_end = self._base_offset
    if n_new == cur_end:
      return
    start = n_cur
    self._tokens.extend(int(t) for t in history[cur_end:n_new])
    if not self._head_sig and len(self._tokens) >= 3:
      self._head_sig = (self._tokens[0], self._tokens[1], self._tokens[2])
    toks = self._tokens
    idx = self._idx
    mb = self._max_bucket
    k = self._ngram
    if k == 6:
      for pos in range(max(6, start + 1), len(toks) + 1):
        key: tuple[int, ...] = (
          toks[pos - 6],
          toks[pos - 5],
          toks[pos - 4],
          toks[pos - 3],
          toks[pos - 2],
          toks[pos - 1],
        )
        b = idx.get(key)
        if b is None:
          idx[key] = pos
        elif type(b) is int:
          idx[key] = deque((b, pos), maxlen=mb) if mb > 1 else pos
        else:
          b.append(pos)
    else:
      for pos in range(max(k, start + 1), len(toks) + 1):
        key = tuple(toks[pos - k : pos])
        b = idx.get(key)
        if b is None:
          idx[key] = pos
        elif type(b) is int:
          idx[key] = deque((b, pos), maxlen=mb) if mb > 1 else pos
        else:
          b.append(pos)

  def query(
    self,
    history: list[int],
    anchor: int,
    min_match: int = _CONTEXT_COPY_MIN_MATCH,
    max_cont: int = 7,
  ) -> tuple[int, list[int]]:
    """Return (best_match_len, continuation_tokens[:max_cont]) ending with suffix history + [anchor]."""
    self.sync(history)
    toks = self._tokens
    n = len(toks)
    k = self._ngram
    if n < (k - 1) or max_cont <= 0:
      return 0, []
    anc = int(anchor)
    if k == 6:
      key: tuple[int, ...] = (toks[n - 5], toks[n - 4], toks[n - 3], toks[n - 2], toks[n - 1], anc)
    else:
      key = (*toks[n - k + 1 :], anc)
    bucket = self._idx.get(key)
    if bucket is None:
      return 0, []
    candidates: tuple[int, ...] | typing.Iterator[int] = (bucket,) if type(bucket) is int else reversed(bucket)
    eff_min_match = max(k, int(min_match))
    best_len = 0
    best_rank = (-1, -1, -1)
    best_cont: list[int] = []
    scan_lim = min(self._max_match_scan, n + 1)
    for pos in candidates:
      if pos >= n:
        continue
      avail = min(max_cont, n - pos)
      if avail < 2:
        continue
      mlen = k
      hi_idx = pos - k - 1
      ctx_idx = n - k
      while mlen < scan_lim and hi_idx >= 0 and ctx_idx >= 0 and toks[hi_idx] == toks[ctx_idx]:
        mlen += 1
        hi_idx -= 1
        ctx_idx -= 1
      if mlen < eff_min_match:
        continue
      rank = (int(avail == max_cont), mlen, avail)
      if rank > best_rank:
        best_rank = rank
        best_len = mlen
        best_cont = [toks[pos + j] for j in range(avail)]
        if mlen >= scan_lim and avail >= max_cont:
          break
    return best_len, best_cont


def _build_copy_linear_tree(anchor: int, cont: list[int], cur_tv: int) -> tuple[np.ndarray, np.ndarray]:
  """Build a linear draft tree [anchor, cont[0], ...] of size cur_tv with valid tree metadata."""
  toks = np.empty((cur_tv,), dtype=np.int32)
  tmeta = np.zeros((cur_tv, 4), dtype=np.int32)
  toks[:] = int(anchor)
  tmeta[:, 0] = -1
  tmeta[:, 1] = 0
  tmeta[:, 2] = 1
  tmeta[:, 3] = 0
  n_fill = min(len(cont), max(0, cur_tv - 1))
  mask = 1
  pack = 0
  for t in range(1, n_fill + 1):
    toks[t] = int(cont[t - 1])
    mask |= 1 << t
    pack |= (t & 7) << (3 * t)
    tmeta[t, 0] = t - 1
    tmeta[t, 1] = t
    tmeta[t, 2] = mask
    tmeta[t, 3] = pack
  return toks, tmeta


def _verify_dflash2_tree_step(
  tree_toks: np.ndarray,
  tree_parents: np.ndarray,
  topv: np.ndarray,
  topi: np.ndarray,
  read_full_logits: Callable[[], np.ndarray],
  temperature: float,
  top_p: float,
  top_k: int,
  min_p: float,
  rep_pen: float,
  pres_pen: float,
  seen_tokens: set[int] | frozenset[int] | None,
  top_k_out: int,
  rng: np.random.Generator | None,
  cand_ids: np.ndarray | None = None,
  cand_probs: np.ndarray | None = None,
  *,
  alt_temperature: float | None = None,
  in_thinking: bool = False,
  think_close_id: int | None = None,
  think_open_id: int | None = None,
) -> tuple[list[int], int, list[int], int]:
  """Lossless sequential target verification over a topological T_v in {4, 8} draft tree."""
  t_v = int(tree_toks.shape[0])
  children: list[list[int]] = [[] for _ in range(t_v)]
  for t in range(1, t_v):
    p = int(tree_parents[t])
    if 0 <= p < t:
      children[p].append(t)

  t0 = float(temperature)
  alt_t = t0 if alt_temperature is None else float(alt_temperature)
  init_thk = bool(in_thinking)
  tc = int(think_close_id) if (think_close_id is not None and int(think_close_id) >= 0) else None
  to = int(think_open_id) if (think_open_id is not None and int(think_open_id) >= 0) else None
  has_switch = (alt_t != t0) and (tc is not None or to is not None)
  any_samp = (t0 > 0.0) or (has_switch and alt_t > 0.0)
  use_rng = (np.random.default_rng() if rng is None else rng) if any_samp else None
  has_pen_flag = (rep_pen != 1.0) or (pres_pen != 0.0)
  can_cert = (rep_pen >= 1.0 and pres_pen >= 0.0 and top_k_out >= 1)

  def _temp_for(in_thk: bool) -> float:
    return t0 if (not has_switch or in_thk == init_thk) else alt_t

  def _dist_at(node: int, seen_cur: set[int] | None, cur_temp: float) -> tuple[list[int], list[float]]:
    has_pen = has_pen_flag and bool(seen_cur)
    if 1 <= top_k <= top_k_out:
      if not has_pen:
        return _filtered_lists_from_topk(topv[node], topi[node], cur_temp, top_p, top_k, min_p)
      if can_cert:
        cert = _certify_penalized_topk(
          topv[node], topi[node], top_k=top_k, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=seen_cur,
        )
        if cert is not None:
          return _filtered_lists_from_topk(cert[0], cert[1], cur_temp, top_p, top_k, min_p)
    idx_f, probs_f = _filtered_distribution(
      read_full_logits()[node],
      temperature=cur_temp, top_p=top_p, top_k=top_k, min_p=min_p,
      repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=seen_cur,
    )
    return idx_f.tolist(), probs_f.tolist()

  def _draw_at(node: int, seen_cur: set[int] | None, cur_temp: float) -> int:
    has_pen = has_pen_flag and bool(seen_cur)
    if cur_temp <= 0.0:
      if not has_pen and top_k_out >= 1 and int(topi[node, 0]) >= 0:
        return int(topi[node, 0])
      if has_pen and can_cert:
        res = _certify_penalized_topk(
          topv[node], topi[node], top_k=1, repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=seen_cur,
        )
        if res is not None:
          return int(res[1][0])
      logits_n = _apply_penalties(read_full_logits()[node], rep_pen, pres_pen, seen_cur) if has_pen else read_full_logits()[node]
      return int(np.argmax(logits_n))
    ids, probs = _dist_at(node, seen_cur, cur_temp)
    if len(ids) == 1:
      return int(ids[0])
    assert use_rng is not None
    return int(use_rng.choice(ids, p=probs))

  cur_node = 0
  cur_thk = init_thk
  winning_path: list[int] = [0]
  emitted: list[int] = []
  seen_cur = set(seen_tokens) if seen_tokens is not None else None
  has_q = (t0 > 0.0) and (top_k != 1) and (cand_ids is not None) and (cand_probs is not None)
  for _ in range(t_v):
    cur_temp = _temp_for(cur_thk)
    if cur_temp <= 0.0 or top_k == 1 or not has_q:
      tok = _draw_at(cur_node, seen_cur, cur_temp)
      emitted.append(tok)
      matched = -1
      for ch in children[cur_node]:
        if int(tree_toks[ch]) == tok:
          matched = ch
          break
      if matched < 0:
        break
      winning_path.append(matched)
      cur_node = matched
      if seen_cur is not None:
        seen_cur.add(tok)
      if has_switch:
        cur_thk = _next_in_thinking(cur_thk, tok, tc, to)
      continue

    ch_list = children[cur_node]
    ids, probs = _dist_at(cur_node, seen_cur, cur_temp)
    if not ch_list:
      assert use_rng is not None
      tok = int(ids[0]) if len(ids) == 1 else int(use_rng.choice(ids, p=probs))
      emitted.append(tok)
      break
    p_map = {int(tid): float(pr) for tid, pr in zip(ids, probs) if float(pr) > 0.0}
    q_map: dict[int, float] = {}
    if cur_node < int(cand_ids.shape[0]):
      for cid, cp in zip(cand_ids[cur_node], cand_probs[cur_node]):
        cp_f = float(cp)
        if cp_f > 0.0:
          tid_c = int(cid)
          q_map[tid_c] = q_map.get(tid_c, 0.0) + cp_f
    rem_q = sum(q_map.values())
    matched = -1
    for ch in ch_list:
      tok_c = int(tree_toks[ch])
      q_raw = q_map.get(tok_c, 0.0)
      if q_raw <= 0.0:
        continue
      q_c = (q_raw / rem_q) if rem_q > 1e-12 else 0.0
      p_c = p_map.get(tok_c, 0.0)
      assert use_rng is not None
      if q_c > 0.0 and float(use_rng.random()) * q_c < p_c:
        emitted.append(tok_c)
        winning_path.append(ch)
        cur_node = ch
        if seen_cur is not None:
          seen_cur.add(tok_c)
        if has_switch:
          cur_thk = _next_in_thinking(cur_thk, tok_c, tc, to)
        matched = ch
        break
      if rem_q > 1e-12:
        inv_rq = 1.0 / rem_q
        new_p: dict[int, float] = {}
        tot_r = 0.0
        for tid_p, pv in p_map.items():
          rv = pv - q_map.get(tid_p, 0.0) * inv_rq
          if rv > 0.0:
            new_p[tid_p] = rv
            tot_r += rv
        if tot_r > 1e-12:
          inv_tot = 1.0 / tot_r
          p_map = {tid_p: rv * inv_tot for tid_p, rv in new_p.items()}
      if tok_c in q_map:
        q_map.pop(tok_c)
        rem_q = max(0.0, rem_q - q_raw)
    if matched < 0:
      rem_ids = list(p_map.keys())
      rem_probs = list(p_map.values())
      if len(rem_ids) == 1:
        tok_b = int(rem_ids[0])
      elif len(rem_ids) > 1:
        s_rp = sum(rem_probs)
        if s_rp > 0.0 and abs(s_rp - 1.0) > 1e-9:
          rem_probs = [rp / s_rp for rp in rem_probs]
        assert use_rng is not None
        tok_b = int(use_rng.choice(rem_ids, p=rem_probs))
      else:
        assert use_rng is not None
        tok_b = int(ids[0]) if len(ids) == 1 else int(use_rng.choice(ids, p=probs))
      emitted.append(tok_b)
      match_b = -1
      for ch in ch_list:
        if int(tree_toks[ch]) == tok_b:
          match_b = ch
          break
      if match_b < 0:
        break
      winning_path.append(match_b)
      cur_node = match_b
      if seen_cur is not None:
        seen_cur.add(tok_b)
      if has_switch:
        cur_thk = _next_in_thinking(cur_thk, tok_b, tc, to)

  n_acc = len(winning_path) - 1
  path_pack = sum((int(node) & 7) << (3 * k) for k, node in enumerate(winning_path))
  return emitted, n_acc, winning_path, int(path_pack)


def sample_from_topk(
  top_vals: np.ndarray,
  top_idx: np.ndarray,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 20,
  min_p: float = 0.0,
  rng: np.random.Generator | None = None,
) -> int:
  idx, probs = _filtered_distribution_from_topk(
    top_vals, top_idx, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
  )
  if idx.size == 1:
    return int(idx[0])
  if rng is None:
    rng = np.random.default_rng()
  return int(idx[int(rng.choice(idx.size, p=probs))])


def _leviathan_accept_or_resample(
  idx_k: np.ndarray,
  probs_k: np.ndarray,
  d_id: int,
  q_d: float,
  q_ids: np.ndarray | None,
  q_probs: np.ndarray | None,
  rng: np.random.Generator,
) -> tuple[bool, int]:
  """Exact lossless speculative rejection sampling: accept d_id with min(1, p(d)/q(d)),
  otherwise sample correction from norm(max(0, p - q)).

  When q_ids/q_probs are None (greedy draft, q(d)=1), reduces cleanly to accept with p(d),
  else resample from p \\ {d}.
  """
  pos_arr = np.flatnonzero(idx_k == d_id)
  p_d = float(probs_k[pos_arr[0]]) if pos_arr.size > 0 else 0.0
  if q_ids is None or q_probs is None or q_d <= 0.0:
    if float(rng.random()) < p_d:
      return True, d_id
    rem = probs_k.copy()
    if pos_arr.size > 0:
      rem[pos_arr[0]] = 0.0
      s_rem = float(np.sum(rem))
      if s_rem > 1e-12:
        rem /= s_rem
      else:
        rem[pos_arr[0]] = 1.0
    return False, int(idx_k[int(rng.choice(idx_k.size, p=rem))])

  acc_prob = min(1.0, p_d / q_d)
  if float(rng.random()) < acc_prob:
    return True, d_id
  rem = probs_k.astype(np.float64, copy=True)
  # For any token x outside idx_k, p(x) == 0 so max(0, p(x) - q(x)) == 0 identically.
  for qid, qp in zip(q_ids.tolist(), q_probs.tolist()):
    if qp <= 0.0:
      continue
    m = np.flatnonzero(idx_k == qid)
    if m.size > 0:
      rem[m[0]] = max(0.0, rem[m[0]] - float(qp))
  s_rem = float(np.sum(rem))
  if s_rem > 1e-12:
    rem /= s_rem
    return False, int(idx_k[int(rng.choice(idx_k.size, p=rem))])
  return True, d_id


@dataclass
class PrefixCheckpoint:
  """Bit-exact host snapshot of a slot's GDN, PLE, QSA KV/idx, and optional MTP KV state."""
  tokens: tuple[int, ...]
  gdn_conv: dict[int, np.ndarray]
  gdn_rec: dict[int, np.ndarray]
  ple_conv: dict[int, np.ndarray]
  kv_k: dict[int, np.ndarray]
  kv_v: dict[int, np.ndarray]
  idx_k_blk: dict[int, np.ndarray]
  idx_k_ring_tail: dict[int, np.ndarray]
  mtp_kv_k: np.ndarray | None = None
  mtp_kv_v: np.ndarray | None = None
  mtp_idx_k_blk: np.ndarray | None = None
  mtp_idx_k_ring_tail: np.ndarray | None = None
  dflash2_ring_u16: np.ndarray | None = None
  dflash2_ring_from: int = 0
  dflash2_ring_end: int = 0
  last_hyper_x: np.ndarray | None = None
  rope_delta: int = 0
  rope_tail_cos: np.ndarray | None = None
  rope_tail_sin: np.ndarray | None = None
  nbytes: int = 0
  kv_format: str = "fp16"
  kv_k_scales: dict[int, np.ndarray] | None = None
  kv_v_scales: dict[int, np.ndarray] | None = None
  mtp_kv_k_scales: np.ndarray | None = None
  mtp_kv_v_scales: np.ndarray | None = None

  @property
  def has_mtp(self) -> bool:
    return self.mtp_kv_k is not None and self.last_hyper_x is not None

  @property
  def has_dflash2(self) -> bool:
    return self.dflash2_ring_u16 is not None and self.dflash2_ring_end == len(self.tokens)


class PrefixCheckpointCache(RadixPrefixCache):
  """Bounded Radix prefix checkpoint cache with 256-tok KV dedup and optional O_DIRECT SSD tier."""

  def __init__(
    self,
    max_checkpoints: int = 48,
    max_bytes: int = 6 * 1024**3,
    ssd_dir: str | Path | None = None,
    ssd_max_bytes: int = 0,
  ):
    super().__init__(
      max_checkpoints=max_checkpoints,
      max_bytes=max_bytes,
      ssd_dir=ssd_dir,
      ssd_max_bytes=ssd_max_bytes,
      ckpt_cls=PrefixCheckpoint,
    )


@dataclass
class Qwen4Config:
  hidden_size: int = 2048
  num_hidden_layers: int = 40
  layer_types: tuple[str, ...] = ()
  hc_count: int = 4
  hc_lowrank: int = 256
  rms_norm_eps: float = 1e-6
  num_attention_heads: int = 16
  num_key_value_heads: int = 2
  head_dim: int = 256
  partial_rotary_factor: float = 0.25
  rope_theta: float = 10_000_000.0
  indexer_budget: int = 2048
  indexer_compress_ratio: int = 4
  indexer_head_dim: int = 128
  indexer_kv_heads: int = 1
  indexer_n_heads: int = 4
  linear_conv_kernel_dim: int = 4
  linear_key_head_dim: int = 128
  linear_num_key_heads: int = 16
  linear_num_value_heads: int = 32
  linear_value_head_dim: int = 128
  num_experts: int = 256
  num_experts_per_tok: int = 8
  moe_intermediate_size: int = 512
  shared_expert_intermediate_size: int = 512
  norm_topk_prob: bool = True
  ple_layer_ids: tuple[int, ...] = (2,)
  ple_conv_kernel_size: int = 4
  ple_embed_dim: int = 2048
  ngram_size: int = 3
  vocab_size: int = 248320
  eos_token_id: int = 248044
  eot_token_id: int = 248046
  max_context: int = 32768
  image_token_id: int = 248056
  video_token_id: int = 248057
  vision_start_token_id: int = 248053
  vision_end_token_id: int = 248054
  mrope_section: tuple[int, int, int] = (11, 11, 10)

  @property
  def rope_dim(self) -> int:
    return int(self.head_dim * self.partial_rotary_factor)

  @classmethod
  def from_hf_config(cls, cfg: dict, max_context: int = 32768) -> Qwen4Config:
    tc = cfg["text_config"]
    eos = tc["eos_token_id"]
    if isinstance(eos, list):
      eos = eos[0]
    rp = tc.get("rope_parameters", {})
    return cls(
      hidden_size=int(tc["hidden_size"]),
      num_hidden_layers=int(tc["num_hidden_layers"]),
      layer_types=tuple(tc["layer_types"]),
      hc_count=int(tc["hc_count"]),
      hc_lowrank=int(tc["hc_lowrank"]),
      rms_norm_eps=float(tc["rms_norm_eps"]),
      num_attention_heads=int(tc["num_attention_heads"]),
      num_key_value_heads=int(tc["num_key_value_heads"]),
      head_dim=int(tc["head_dim"]),
      partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
      rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
      indexer_budget=int(tc["indexer_budget"]),
      indexer_compress_ratio=int(tc["indexer_compress_ratio"]),
      indexer_head_dim=int(tc["indexer_head_dim"]),
      indexer_kv_heads=int(tc["indexer_kv_heads"]),
      indexer_n_heads=int(tc["indexer_n_heads"]),
      linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
      linear_key_head_dim=int(tc["linear_key_head_dim"]),
      linear_num_key_heads=int(tc["linear_num_key_heads"]),
      linear_num_value_heads=int(tc["linear_num_value_heads"]),
      linear_value_head_dim=int(tc["linear_value_head_dim"]),
      num_experts=int(tc["num_experts"]),
      num_experts_per_tok=int(tc["num_experts_per_tok"]),
      moe_intermediate_size=int(tc["moe_intermediate_size"]),
      shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
      norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
      ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", ())),
      ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
      ple_embed_dim=int(tc.get("ple_embed_dim", tc["hidden_size"])),
      ngram_size=int(tc.get("ngram_size", 3)),
      vocab_size=int(tc["vocab_size"]),
      eos_token_id=int(eos),
      max_context=max_context,
      image_token_id=int(cfg.get("image_token_id", 248056)),
      video_token_id=int(cfg.get("video_token_id", 248057)),
      vision_start_token_id=int(cfg.get("vision_start_token_id", 248053)),
      vision_end_token_id=int(cfg.get("vision_end_token_id", 248054)),
      mrope_section=tuple(int(x) for x in rp.get("mrope_section", (11, 11, 10))),  # type: ignore[arg-type]
    )


def _bf16_tensor_from_bytes(raw: bytes, shape: tuple[int, ...], device: str = "CUDA") -> Tensor:
  u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
  return Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()


def _f32_tensor_from_raw(raw: bytes, dtype_str: str, shape: tuple[int, ...],
                         add_one: bool = False, device: str = "CUDA") -> Tensor:
  if dtype_str == "BF16":
    arr = bf16_bytes_to_f32(raw, shape).copy()
  elif dtype_str == "F32":
    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
  elif dtype_str == "F16":
    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
  else:
    raise ValueError(f"Unsupported float dtype: {dtype_str}")
  if add_one:
    arr = arr + 1.0
  return Tensor(arr, dtype=dtypes.float32, device=device).realize()


def _u8_tensor_from_bytes(raw: bytes, shape: tuple[int, ...], device: str = "CUDA") -> Tensor:
  arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
  return Tensor(arr, dtype=dtypes.uint8, device=device).realize()


def _mxfp8_linear(x: Tensor, w_u8: Tensor, s_u8: Tensor, pos_buf: Tensor | None = None,
                  prefer_bf16tc: bool = False) -> Tensor:
  orig = x.shape[:-1]
  x2 = x.reshape(-1, int(x.shape[-1]))
  y = cuda_mxfp8_dense_gemm(w_u8, s_u8, x2, pos_buf=pos_buf, prefer_bf16tc=prefer_bf16tc)
  return y.reshape(*orig, int(w_u8.shape[0]))


def _concat_mxfp8(parts: list[MXFP8Weight]) -> MXFP8Weight:
  w = parts[0].w.cat(*[p.w for p in parts[1:]], dim=0).contiguous().realize()
  s = parts[0].s.cat(*[p.s for p in parts[1:]], dim=0).contiguous().realize()
  return MXFP8Weight(w=w, s=s)


@dataclass
class MXFP8Weight:
  w: Tensor  # [O, I] uint8 (E4M3FN)
  s: Tensor  # [O, I//32] uint8 (UE8M0)


@dataclass
class NVFP4ExpertStack:
  w: Tensor   # [E, O, I//2] uint8
  s: Tensor   # [E, O, I//16] uint8
  s2: Tensor  # [E] float32


@dataclass
class MXFP8ExpertStack:
  w: Tensor  # [E, O, I] uint8 (E4M3FN)
  s: Tensor  # [E, O, I//32] uint8 (UE8M0)


@dataclass
class GatedResidualWeights:
  hc_norm_w: Tensor  # [hc_count * D] f32 (with +1.0 applied)
  down_w: Tensor | None = None
  up_w: Tensor | None = None
  inject_w: Tensor | None = None
  has_inject: bool = True
  down_inj_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None = None
  up_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None = None


@dataclass
class PLEWeights:
  key_proj: Tensor    # [hc_count * D, ple_embed_dim] bf16
  value_proj: Tensor  # [D, ple_embed_dim] bf16
  norm_key: Tensor    # [hc_count * D] f32 (+1.0)
  norm_query: Tensor  # [hc_count * D] f32 (+1.0)
  norm_conv: Tensor   # [hc_count * D] f32 (+1.0)
  conv1d: Tensor      # [hc_count * D, K] f32


@dataclass
class GDNWeights:
  in_proj_qkv: MXFP8Weight | None = None
  in_proj_z: MXFP8Weight | None = None
  in_proj_a: MXFP8Weight | None = None
  in_proj_b: MXFP8Weight | None = None
  out_proj: MXFP8Weight | None = None
  conv1d: Tensor | None = None     # [conv_dim, K] f32
  neg_exp_a: Tensor | None = None  # [H_v] f32 (-exp(A_log))
  dt_bias: Tensor | None = None    # [H_v] f32
  norm_w: Tensor | None = None     # [head_v_dim] f32 (direct weight, NO +1.0!)
  in_proj_fused: MXFP8Weight | None = None


@dataclass
class QSAWeights:
  q_proj: MXFP8Weight | None = None
  k_proj: MXFP8Weight | None = None
  v_proj: MXFP8Weight | None = None
  o_proj: MXFP8Weight | None = None
  q_norm: Tensor | None = None      # [head_dim] f32 (+1.0)
  k_norm: Tensor | None = None      # [head_dim] f32 (+1.0)
  idx_qk_proj: MXFP8Weight | None = None
  idx_q_norm: Tensor | None = None  # [idx_head_dim] f32 (+1.0)
  idx_k_norm: Tensor | None = None  # [idx_head_dim] f32 (+1.0)
  qkvi_fused: MXFP8Weight | None = None


@dataclass
class MoEWeights:
  router_w: Tensor | None = None
  gate_exps: NVFP4ExpertStack | MXFP8ExpertStack | None = None
  up_exps: NVFP4ExpertStack | MXFP8ExpertStack | None = None
  down_exps: NVFP4ExpertStack | MXFP8ExpertStack | None = None
  sh_gate: MXFP8Weight | None = None
  sh_up: MXFP8Weight | None = None
  sh_down: MXFP8Weight | None = None
  sh_gate_inp: Tensor | None = None
  sh_gu_fused: MXFP8Weight | None = None
  router_sh_w: Tensor | None = None


@dataclass
class DecoderLayerWeights:
  layer_type: str
  attn_hc: GatedResidualWeights
  mlp_hc: GatedResidualWeights
  moe: MoEWeights
  gdn: GDNWeights | None = None
  qsa: QSAWeights | None = None
  ple: PLEWeights | None = None


@dataclass
class MTPWeights:
  pre_fc_norm_embedding: Tensor  # [D] f32 (+1.0)
  pre_fc_norm_hidden: Tensor     # [hc_count * D] f32 (+1.0, full-row RMSNorm)
  fc_embedding: Tensor           # [D, D] bf16
  fc_hidden: Tensor              # [D, D] bf16 (shared across hc_count branches)
  layer: DecoderLayerWeights     # 1-layer full_attention (QSA) + 256E MoE, ple=None
  final_hc: GatedResidualWeights # has_inject=False
  fc_embedding_mxfp8: MXFP8Weight | None = None
  fc_hidden_mxfp8: MXFP8Weight | None = None


def _pack_hc_weights(hc: GatedResidualWeights, hc_count: int, hidden_size: int, hc_lowrank: int) -> GatedResidualWeights:
  if hc.down_inj_bf16x is not None and hc.up_bf16x is not None:
    return hc
  assert hc.down_w is not None and hc.up_w is not None
  I_hc = hc_count * hidden_size
  if hc.inject_w is not None:
    di_bf16 = hc.down_w.cat(hc.inject_w, dim=0).contiguous().realize()
    O_di = hc_lowrank + hc_count
  else:
    di_bf16 = hc.down_w
    O_di = hc_lowrank
  down_inj_bf16x = pack_bf16_to_bf16x(di_bf16, O_di, I_hc)
  up_perm = hc.up_w.reshape(hc_count, hidden_size, hc_lowrank).transpose(0, 1).contiguous().reshape(I_hc, hc_lowrank).realize()
  up_bf16x = pack_bf16_to_bf16x(up_perm, I_hc, hc_lowrank)
  return GatedResidualWeights(
    hc_norm_w=hc.hc_norm_w,
    down_w=None,
    up_w=None,
    inject_w=None,
    has_inject=(hc.inject_w is not None),
    down_inj_bf16x=down_inj_bf16x,
    up_bf16x=up_bf16x,
  )


class _MtpPrefillRunner:
  """Async CUDA Graph runner for 1L Hybrid MTP prefill KV + indexer update."""

  def __init__(self, device: str, t_chunk: int, jit_fn, pb_buf: Tensor, nt_buf: Tensor):
    assert _cuda is not None and _cuda_check is not None
    self.device = device
    self.t_chunk = int(t_chunk)
    self.dev = Device[device]
    self.stream = self.dev.streams[0]
    self.pb_buf = pb_buf
    self.nt_buf = nt_buf
    self.d_pb = pb_buf.uop.buffer._buf
    self.d_nt = nt_buf.uop.buffer._buf
    self.h_pb: list[np.ndarray] = []
    self.p_pb: list[ctypes.c_void_p] = []
    self.h_nt: list[np.ndarray] = []
    self.p_nt: list[ctypes.c_void_p] = []
    self.events: list[object] = []
    self.in_use: list[bool] = [False, False]
    self.slot: int = 0
    self.graph: SimpleCUDAGraph | None = None
    try:
      _cuda_check(_cuda.cuCtxSetCurrent(self.dev.context))
      for _ in range(2):
        hpb, ppb = _alloc_pinned_np(self.dev, (4,), np.int32)
        self.h_pb.append(hpb)
        self.p_pb.append(ppb)
        hnt, pnt = _alloc_pinned_np(self.dev, (self.t_chunk,), np.int32)
        self.h_nt.append(hnt)
        self.p_nt.append(pnt)
        ev = _cuda.CUevent()
        _cuda_check(_cuda.cuEventCreate(ctypes.byref(ev), _cuda.CU_EVENT_DISABLE_TIMING))
        self.events.append(ev)
      self.graph = SimpleCUDAGraph(device, jit_fn)
    except BaseException:
      self.close()
      raise

  def run(self, next_toks_pad: np.ndarray, start_pos: int, mtp_valid: int, slot_id: int, sync: bool = True) -> None:
    assert _cuda is not None and _cuda_check is not None and self.graph is not None
    _cuda_check(_cuda.cuCtxSetCurrent(self.dev.context))
    s = self.slot
    if self.in_use[s]:
      _cuda_check(_cuda.cuEventSynchronize(self.events[s]))
      self.in_use[s] = False
    n_copy = min(int(mtp_valid), self.t_chunk, int(len(next_toks_pad)))
    self.h_pb[s][:] = (int(start_pos), int(mtp_valid), int(slot_id), 0)
    if n_copy > 0:
      self.h_nt[s][:n_copy] = np.asarray(next_toks_pad[:n_copy], dtype=np.int32)
    _cuda_check(_cuda.cuMemcpyHtoDAsync_v2(self.d_pb, self.h_pb[s].ctypes.data, 16, self.stream))
    if n_copy > 0:
      _cuda_check(_cuda.cuMemcpyHtoDAsync_v2(self.d_nt, self.h_nt[s].ctypes.data, n_copy * 4, self.stream))
    _cuda_check(_cuda.cuEventRecord(self.events[s], self.stream))
    self.in_use[s] = True
    self.slot ^= 1
    self.graph.run()
    if sync:
      _cuda_check(_cuda.cuStreamSynchronize(self.stream))

  def close(self) -> None:
    if self.graph is not None:
      try:
        self.graph.close()
      except Exception:
        pass
      self.graph = None
    dev = getattr(self, "dev", None)
    if _cuda is not None and dev is not None:
      for ev in getattr(self, "events", ()):
        try:
          _cuda.cuCtxSetCurrent(dev.context)
          _cuda.cuEventDestroy_v2(ev)
        except Exception:
          pass
    if hasattr(self, "events"):
      self.events.clear()
    self.in_use = [False, False]
    if hasattr(self, "h_pb"):
      self.h_pb.clear()
    if hasattr(self, "h_nt"):
      self.h_nt.clear()
    if dev is not None:
      for plist in (getattr(self, "p_pb", ()), getattr(self, "p_nt", ())):
        for p in plist:
          _free_pinned_ptr(dev, p)
    if hasattr(self, "p_pb"):
      self.p_pb.clear()
    if hasattr(self, "p_nt"):
      self.p_nt.clear()


class Qwen4TinygradModel:
  """Complete 40-layer text-only Qwen4-35B-A3B TinyGrad CUDA Graph engine."""

  def __init__(
    self,
    cfg: Qwen4Config,
    embed_tokens_bf16: np.ndarray,
    layers: list[DecoderLayerWeights],
    final_hc: GatedResidualWeights,
    lm_head_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None,
    lm_head_bf16_fallback: Tensor | None,
    ple_storage: PLEStorage | None,
    ple_meta: dict | None,
    device: str = "CUDA",
    use_cuda_graph: bool = True,
    prefill_chunk_size: int = 1024,
    mtp: MTPWeights | None = None,
    embed_tokens_gpu: Tensor | None = None,
    lm_head_draft_nvfp4: NVFP4ExpertStack | None = None,
    mtp_k: int = 2,
    verify_moe_grouped: bool = True,
    prefill_w4a4_moe: bool = False,
    batch_size: int = 1,
    dflash2_t_v: int = 0,
    kv_format: str = "fp16",
    use_device_accept: bool = True,
    use_context_copy: bool = True,
    vision: Qwen4VisionModel | None = None,
    lm_head_mxfp8: MXFP8Weight | None = None,
  ):
    self.cfg = cfg
    self.device = device
    if isinstance(self.device, str) and self.device.split(":")[0].upper() == "CUDA":
      validate_cuda_runtime_env(self.device)
    if kv_format not in ("fp16", "nvfp4"):
      raise ValueError(f"Unsupported kv_format={kv_format!r}; expected 'fp16' or 'nvfp4'")
    if kv_format == "nvfp4" and (cfg.head_dim % 16 != 0):
      raise ValueError(f"kv_format='nvfp4' requires head_dim divisible by 16, got {cfg.head_dim}")
    self.kv_format = str(kv_format)
    self.use_device_accept = bool(use_device_accept)
    self.use_context_copy = bool(use_context_copy)
    self.vision: Qwen4VisionModel | None = vision
    self.use_cuda_graph = bool(use_cuda_graph)
    self.prefill_chunk_size = min(int(prefill_chunk_size), int(cfg.max_context))
    self.embed_tokens_u16 = embed_tokens_bf16
    self.embed_tokens_gpu = embed_tokens_gpu
    self.layers = layers
    self.final_hc = final_hc
    self.lm_head_bf16x = lm_head_bf16x
    self.lm_head_bf16_fallback = lm_head_bf16_fallback
    self.lm_head_mxfp8 = lm_head_mxfp8
    self.lm_head_draft_nvfp4 = lm_head_draft_nvfp4
    self.mtp = mtp
    self.mtp_k = int(mtp_k) if mtp is not None else 0
    self.dflash2: DFlash2Qwen4Drafter | None = None
    self.t_v = max((self.mtp_k + 1) if mtp is not None else 1, int(dflash2_t_v))
    self.verify_moe_grouped = bool(verify_moe_grouped)
    self.prefill_w4a4_moe = bool(prefill_w4a4_moe)
    if self.mtp is not None and self.embed_tokens_gpu is None:
      self.embed_tokens_gpu = Tensor(self.embed_tokens_u16, dtype=dtypes.uint16, device=device).realize()
    self._draft_sel0 = (
      Tensor(np.array([[0]], dtype=np.int32), dtype=dtypes.int32, device=device).realize()
      if self.lm_head_draft_nvfp4 is not None else None
    )
    self.ple_storage = ple_storage
    self.ple_meta = ple_meta
    self.num_ple_heads = len(ple_meta["sizes"]) if ple_meta else 0
    self.ple_row_bytes = ple_storage.row_bytes if ple_storage is not None else 132
    self.ple_fmt = ple_storage.fmt if ple_storage is not None else "mxfp8"
    self.ple_row_dim = ple_storage.row_dim if ple_storage is not None else 128
    self.ple_scale2_t = (
      Tensor(np.array([ple_storage.scale2], dtype=np.float32), device=device).realize()
      if (ple_storage is not None and ple_storage.fmt == "nvfp4") else None
    )
    self._ple_n_prev = 0
    self._ple_meta_gpu_t: Tensor | None = None
    if ple_storage is not None and ple_storage.resident_gpu_active and ple_meta is not None and self.num_ple_heads > 0:
      mults = [int(x) for x in ple_meta["multipliers"]]
      n_prev_i = len(mults) - 1
      if 1 <= n_prev_i <= 16 and self.num_ple_heads % n_prev_i == 0:
        self._ple_n_prev = n_prev_i
        meta_vec = np.asarray(
          [int(ple_meta["eos"]), *mults, *[int(x) for x in ple_meta["sizes"]], *[int(x) for x in ple_meta["offsets"]]],
          dtype=np.int64,
        )
        self._ple_meta_gpu_t = Tensor(meta_vec, dtype=dtypes.int64, device=device).realize()

    first_ple = next((i for i, lyr in enumerate(self.layers) if lyr.ple is not None), None)
    self._ple_split_idx: int | None = first_ple if (first_ple is not None and first_ple > 0) else None

    self._ensure_packed_weights()

    rdim = cfg.rope_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))
    pos = np.arange(cfg.max_context, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    self._inv_freq_f64 = inv_freq
    self._base_rope_cos_np = np.ascontiguousarray(np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1), dtype=np.float32)
    self._base_rope_sin_np = np.ascontiguousarray(np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1), dtype=np.float32)
    self.rope_cos: Tensor = Tensor.zeros((1,), dtype=dtypes.float32, device=device).realize()
    self.rope_sin: Tensor = Tensor.zeros((1,), dtype=dtypes.float32, device=device).realize()
    self._slot_rope_dirty: list[bool] = []
    self._slot_rope_deltas: list[int] = []
    self._slot_rope_written_end: list[int] = []
    self._slot_rope_dirty_end: list[int] = []

    self._decode_runner: Qwen4DecodeGraphRunner | None = None
    self._decode_jit: TinyJit | None = None
    self._decode_jit_pre: TinyJit | None = None
    self._decode_jit_post: TinyJit | None = None
    self._compact_decode_runners: dict[int, tuple[Qwen4BatchDecodeGraphRunner, TinyJit | None, TinyJit | None, TinyJit | None]] = {}
    self._batch_mtp_runners: dict[int, tuple[Qwen4BatchMTPGraphRunner, TinyJit, TinyJit, TinyJit]] = {}
    self._dflash2_verify_runners: dict[tuple[int, int], tuple[Qwen4DFlash2VerifyGraphRunner, TinyJit, TinyJit]] = {}
    self._dflash2_tree_verify_runners: dict[tuple[int, int], tuple[Qwen4DFlash2VerifyGraphRunner, TinyJit, TinyJit]] = {}
    self._dflash2_accept_graphs: dict[tuple[int, int], SimpleCUDAGraph] = {}
    self._dflash2_tree_accept_graphs: dict[tuple[int, int], SimpleCUDAGraph] = {}
    self._tree_commit_graphs: dict[tuple[int, int, int], tuple[SimpleCUDAGraph, Tensor, np.ndarray, ctypes.c_void_p | None]] = {}
    self._tree_commit_dev_graphs: dict[tuple[int, int, int, int], SimpleCUDAGraph] = {}
    self._tree_ikv_bufs: dict[int, Tensor] = {}
    self._tree_gdn_conv_bufs: dict[int, Tensor] = {}
    self._tree_ple_conv_bufs: dict[int, Tensor] = {}
    self._gdn_commit_graphs: dict[int, tuple[SimpleCUDAGraph, Tensor, np.ndarray, ctypes.c_void_p | None]] = {}
    self._gdn_step_caches: dict[int, Tensor] = {}
    self._gdn_pending: dict[int, tuple[int, int, int, int, int]] = {}
    self._gdn_cache_bank: int = 0
    self._copy_indices: dict[int, ContextCopyIndex] = {}
    self.context_copy_bypass_steps: int = 0
    self.context_copy_accepted: int = 0
    self._prefill_runner: Qwen4PrefillGraphRunner | None = None
    self._prefill_jit: TinyJit | None = None
    self._head_jit: TinyJit | None = None
    self._mtp_pf_runners: dict[tuple[int, bool, int], _MtpPrefillRunner] = {}
    self._one_chunk_buf_slot: int = 0
    self._prefill_pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
    self._pf_moe_d_stripe_bufs: dict[tuple[int, int, int], Tensor] = {}
    self._qsa_dec_scratch_bufs: dict[tuple, dict[str, Tensor]] = {}
    self._qsa_pf_scratch_bufs: dict[tuple, dict[str, Tensor]] = {}
    self._last_ple_wall_s: float = 0.0
    self._last_post_ple_s: float = 0.0
    self._last_hyper_x: np.ndarray | None = None
    self._ckpt_pin_cap: int = 32 * 1024 * 1024
    self._ckpt_pin_default_bytes: int = 32 * 1024 * 1024
    self._ckpt_pin_u8: np.ndarray | None = None
    self._ckpt_pin_ptr: ctypes.c_void_p | None = None

    self._init_caches(batch_size=int(batch_size))

  @property
  def _mtp_active(self) -> bool:
    return bool(self._mtp_active_slots[0]) if self._mtp_active_slots else False

  @property
  def _mtp_slot(self) -> int:
    return int(self._mtp_slots[0]) if self._mtp_slots else 0

  @property
  def _mtp_base_pos(self) -> int:
    return int(self._mtp_base_positions[0]) if self._mtp_base_positions else 0

  @property
  def _mtp_prev_emitted(self) -> list[int]:
    return self._mtp_prev_emitted_slots[0] if self._mtp_prev_emitted_slots else []

  @property
  def ple_resident_gpu(self) -> bool:
    ple_storage = getattr(self, "ple_storage", None)
    return bool(
      ple_storage is not None
      and getattr(ple_storage, "resident_gpu_active", False)
      and getattr(self, "ple_meta", None) is not None
      and getattr(self, "_ple_meta_gpu_t", None) is not None
      and getattr(self, "_ple_n_prev", 0) > 0
      and getattr(self, "num_ple_heads", 0) > 0
    )

  @property
  def expert_fmt(self) -> str:
    n_mx = 0
    n_nv = 0
    for lyr in self.layers:
      if lyr.moe is None or lyr.moe.gate_exps is None:
        continue
      if isinstance(lyr.moe.gate_exps, MXFP8ExpertStack):
        n_mx += 1
      else:
        n_nv += 1
    if n_mx > 0 and n_nv > 0:
      return f"mixed({n_mx}mxfp8/{n_nv}nvfp4)"
    return "mxfp8" if n_mx > 0 else "nvfp4"

  def _gather_ple_resident_t(
    self,
    tokens_i32: Tensor,
    init_prev_i64: Tensor,
    *,
    tree_meta_buf: Tensor | None = None,
    pos_buf: Tensor | None = None,
  ) -> Tensor:
    assert self.ple_storage is not None and self.ple_storage.gpu_table_ptr_t is not None and self._ple_meta_gpu_t is not None
    return cuda_ple_resident_gather(
      self.ple_storage.gpu_table_ptr_t,
      tokens_i32,
      init_prev_i64,
      self._ple_meta_gpu_t,
      H=self.num_ple_heads,
      n_prev=self._ple_n_prev,
      row_bytes=self.ple_row_bytes,
      total_rows=self.ple_storage.total_rows,
      tree_meta_i32=tree_meta_buf,
      pos_buf=pos_buf,
    )

  def _pack_layer(self, layer: DecoderLayerWeights) -> None:
    cfg = self.cfg
    layer.attn_hc = _pack_hc_weights(layer.attn_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
    layer.mlp_hc = _pack_hc_weights(layer.mlp_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
    if layer.gdn is not None and layer.gdn.in_proj_fused is None:
      g = layer.gdn
      assert g.in_proj_qkv is not None and g.in_proj_z is not None and g.in_proj_b is not None and g.in_proj_a is not None
      g.in_proj_fused = _concat_mxfp8([g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a])
      g.in_proj_qkv = g.in_proj_z = g.in_proj_b = g.in_proj_a = None
    if layer.qsa is not None and layer.qsa.qkvi_fused is None:
      q = layer.qsa
      assert q.q_proj is not None and q.k_proj is not None and q.v_proj is not None and q.idx_qk_proj is not None
      q.qkvi_fused = _concat_mxfp8([q.q_proj, q.k_proj, q.v_proj, q.idx_qk_proj])
      q.q_proj = q.k_proj = q.v_proj = q.idx_qk_proj = None
    m = layer.moe
    if m.sh_gu_fused is None:
      assert m.sh_gate is not None and m.sh_up is not None
      m.sh_gu_fused = _concat_mxfp8([m.sh_gate, m.sh_up])
      m.sh_gate = m.sh_up = None
    if m.router_sh_w is None:
      assert m.router_w is not None and m.sh_gate_inp is not None
      m.router_sh_w = m.router_w.cat(m.sh_gate_inp, dim=0).contiguous().realize()
      m.router_w = m.sh_gate_inp = None

  def _ensure_packed_weights(self) -> None:
    cfg = self.cfg
    self.final_hc = _pack_hc_weights(self.final_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
    for layer in self.layers:
      self._pack_layer(layer)
    if self.mtp is not None:
      self._pack_layer(self.mtp.layer)
      self.mtp.final_hc = _pack_hc_weights(self.mtp.final_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
      if isinstance(self.device, str) and self.device.startswith("CUDA") and _supports_sm12x_block_scaled_mma(self.device):
        o_e, i_e = (int(d) for d in self.mtp.fc_embedding.shape)
        if self.mtp.fc_embedding_mxfp8 is None and i_e % 64 == 0 and o_e % 2 == 0:
          w_e, s_e = quantize_mxfp8_cuda(self.mtp.fc_embedding.cast(dtypes.float32))
          Tensor.realize(w_e, s_e)
          self.mtp.fc_embedding_mxfp8 = MXFP8Weight(w=w_e, s=s_e)
        o_h, i_h = (int(d) for d in self.mtp.fc_hidden.shape)
        if self.mtp.fc_hidden_mxfp8 is None and i_h % 64 == 0 and o_h % 2 == 0:
          w_h, s_h = quantize_mxfp8_cuda(self.mtp.fc_hidden.cast(dtypes.float32))
          Tensor.realize(w_h, s_h)
          self.mtp.fc_hidden_mxfp8 = MXFP8Weight(w=w_h, s=s_h)

  def _sync_cuda_safe(self) -> None:
    """Synchronize the CUDA stream safely before destroying graphs, runners, or pinned memory."""
    device = getattr(self, "device", None)
    if device is None:
      return
    try:
      dev_obj = Device[device]
      ctx = getattr(dev_obj, "context", None)
      streams = getattr(dev_obj, "streams", None)
      if _cuda is not None and ctx is not None and streams:
        _cuda.cuCtxSetCurrent(ctx)
        _cuda.cuStreamSynchronize(streams[0])
      else:
        dev_obj.synchronize()
    except Exception:
      pass

  def _init_caches(self, batch_size: int) -> None:
    self._sync_cuda_safe()
    if self._decode_runner is not None:
      self._decode_runner.close()
      self._decode_runner = None
    if self._prefill_runner is not None:
      self._prefill_runner.close()
      self._prefill_runner = None
    for mr in self._mtp_pf_runners.values():
      mr.close()
    self._mtp_pf_runners.clear()
    self._one_chunk_buf_slot = 0
    for r_entry in self._compact_decode_runners.values():
      r_entry[0].close()
    self._compact_decode_runners.clear()
    for m_entry in self._batch_mtp_runners.values():
      m_entry[0].close()
    self._batch_mtp_runners.clear()
    self._close_dflash2_runtime_caches()
    dev_obj_c = Device[self.device]
    for c_entry in self._gdn_commit_graphs.values():
      c_entry[0].close()
      _free_pinned_ptr(dev_obj_c, c_entry[3])
    self._gdn_commit_graphs.clear()
    self._gdn_step_caches.clear()
    self._gdn_pending.clear()
    self._gdn_cache_bank = 0
    self._decode_jit = None
    self._decode_jit_pre = None
    self._decode_jit_post = None
    self._prefill_jit = None
    self._head_jit = None
    self._pf_moe_d_stripe_bufs.clear()
    self._qsa_dec_scratch_bufs.clear()
    self._qsa_pf_scratch_bufs.clear()

    cfg = self.cfg
    self.batch_size = batch_size
    self.seq_pos = 0
    self.seq_positions: list[int] = [0 for _ in range(batch_size)]
    self.token_histories: list[list[int]] = [[] for _ in range(batch_size)]
    self._mtp_slots: list[int] = [0 for _ in range(batch_size)]
    self._mtp_base_positions: list[int] = [0 for _ in range(batch_size)]
    self._mtp_prev_emitted_slots: list[list[int]] = [[] for _ in range(batch_size)]
    self._mtp_active_slots: list[bool] = [False for _ in range(batch_size)]
    self._dflash2_active_slots: list[bool] = [False for _ in range(batch_size)]
    self._slot_last_hyper_x: list[np.ndarray | None] = [None for _ in range(batch_size)]
    self._slot_mtp_synced_pos: list[int] = [-1 for _ in range(batch_size)]
    self._last_slot_topk: tuple[np.ndarray, np.ndarray] | None = None
    self._last_hyper_x: np.ndarray | None = None
    self._ensure_rope_tables(batch_size)
    if self.dflash2 is not None and self.dflash2.max_batch < batch_size:
      self.dflash2.resize_batch(batch_size)

    n_slots = (batch_size * self.t_v) if (self.mtp is not None or self.dflash2 is not None or self.t_v > 1) else batch_size
    n_rec_slots = (batch_size * self.t_v) if (self.mtp is not None) else batch_size
    need_gdn_step_cache = bool(self.dflash2 is not None or (self.mtp is None and self.t_v > 1))
    gdn_cache_stride = cfg.linear_num_key_heads * 128 + cfg.linear_num_value_heads * 128 + 2 * cfg.linear_num_value_heads
    conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    gdn_conv_len = cfg.linear_conv_kernel_dim - 1
    ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
    gdn_ring_len = 1 << max(4, (gdn_conv_len + self.t_v - 1).bit_length())
    ple_ring_len = 1 << max(5, (ple_conv_len + self.t_v - 1).bit_length())
    cr = cfg.indexer_compress_ratio
    max_blocks = cfg.max_context // cr
    tc = self.prefill_chunk_size
    ring_size = max(64, ((tc + 16 + cr - 1) // cr) * cr)

    self.gdn_conv_states: dict[int, Tensor] = {}
    self.gdn_rec_states: dict[int, Tensor] = {}
    self.ple_conv_states: dict[int, Tensor] = {}
    self._tree_gdn_conv_bufs.clear()
    self._tree_ple_conv_bufs.clear()
    self.kv_k_caches: dict[int, Tensor] = {}
    self.kv_v_caches: dict[int, Tensor] = {}
    self.kv_k_scales: dict[int, Tensor] = {}
    self.kv_v_scales: dict[int, Tensor] = {}
    self.idx_k_rings: dict[int, Tensor] = {}
    self.idx_k_blk_caches: dict[int, Tensor] = {}
    gc.collect()
    dev_obj = Device[self.device]
    dev_obj.synchronize()
    if hasattr(dev_obj.allocator, "free_cache"):
      dev_obj.allocator.free_cache()

    is_nvfp4_kv = (self.kv_format == "nvfp4")
    for i, layer in enumerate(self.layers):
      if layer.ple is not None:
        self.ple_conv_states[i] = Tensor.zeros(
          batch_size, ple_ring_len, cfg.hc_count * cfg.hidden_size, dtype=dtypes.float32, device=self.device
        ).realize()
      if layer.layer_type == "linear_attention":
        self.gdn_conv_states[i] = Tensor.zeros(
          batch_size, gdn_ring_len, conv_dim, dtype=dtypes.float32, device=self.device
        ).realize()
        self.gdn_rec_states[i] = Tensor.zeros(
          n_rec_slots, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim,
          dtype=dtypes.float32, device=self.device
        ).realize()
        if need_gdn_step_cache:
          self._gdn_step_caches[i] = Tensor.zeros(
            batch_size, 2, self.t_v, gdn_cache_stride, dtype=dtypes.float32, device=self.device
          ).realize()
      else:
        if is_nvfp4_kv:
          self.kv_k_caches[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 2,
            dtype=dtypes.uint8, device=self.device
          ).realize()
          self.kv_v_caches[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 2,
            dtype=dtypes.uint8, device=self.device
          ).realize()
          self.kv_k_scales[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 16,
            dtype=dtypes.uint8, device=self.device
          ).realize()
          self.kv_v_scales[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 16,
            dtype=dtypes.uint8, device=self.device
          ).realize()
        else:
          self.kv_k_caches[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim,
            dtype=dtypes.float16, device=self.device
          ).realize()
          self.kv_v_caches[i] = Tensor.zeros(
            batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim,
            dtype=dtypes.float16, device=self.device
          ).realize()
        self.idx_k_rings[i] = Tensor.zeros(
          batch_size, ring_size, cfg.indexer_head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()
        self.idx_k_blk_caches[i] = Tensor.zeros(
          batch_size, max_blocks, cfg.indexer_head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()

    self.mtp_kv_k: Tensor | None = None
    self.mtp_kv_v: Tensor | None = None
    self.mtp_kv_k_scales: Tensor | None = None
    self.mtp_kv_v_scales: Tensor | None = None
    self.mtp_idx_k_ring: Tensor | None = None
    self.mtp_idx_k_blk: Tensor | None = None
    self.mtp_v_hyper_x_slots: Tensor | None = None
    if self.mtp is not None:
      if is_nvfp4_kv:
        self.mtp_kv_k = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 2, dtype=dtypes.uint8, device=self.device
        ).realize()
        self.mtp_kv_v = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 2, dtype=dtypes.uint8, device=self.device
        ).realize()
        self.mtp_kv_k_scales = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 16, dtype=dtypes.uint8, device=self.device
        ).realize()
        self.mtp_kv_v_scales = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim // 16, dtype=dtypes.uint8, device=self.device
        ).realize()
      else:
        self.mtp_kv_k = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim, dtype=dtypes.float16, device=self.device
        ).realize()
        self.mtp_kv_v = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim, dtype=dtypes.float16, device=self.device
        ).realize()
      self.mtp_idx_k_ring = Tensor.zeros(
        batch_size, ring_size, cfg.indexer_head_dim, dtype=dtypes.float16, device=self.device
      ).realize()
      self.mtp_idx_k_blk = Tensor.zeros(
        batch_size, max_blocks, cfg.indexer_head_dim, dtype=dtypes.float16, device=self.device
      ).realize()
      self.mtp_v_hyper_x_slots = Tensor.zeros(
        batch_size, self.t_v, cfg.hc_count * cfg.hidden_size, dtype=dtypes.float32, device=self.device
      ).realize()

  def _ensure_rope_tables(self, batch_size: int) -> None:
    cfg = self.cfg
    want_3d = bool(self.vision is not None and batch_size > 1)
    want_shape = (batch_size, cfg.max_context, cfg.rope_dim) if want_3d else (cfg.max_context, cfg.rope_dim)
    if tuple(int(d) for d in self.rope_cos.shape) != want_shape:
      if want_3d:
        cos_init = np.broadcast_to(self._base_rope_cos_np[None, :, :], want_shape).copy()
        sin_init = np.broadcast_to(self._base_rope_sin_np[None, :, :], want_shape).copy()
      else:
        cos_init = self._base_rope_cos_np
        sin_init = self._base_rope_sin_np
      self.rope_cos = Tensor(cos_init, dtype=dtypes.float32, device=self.device).realize()
      self.rope_sin = Tensor(sin_init, dtype=dtypes.float32, device=self.device).realize()
    else:
      for s in range(min(batch_size, len(self._slot_rope_dirty))):
        if self._slot_rope_dirty[s]:
          self._reset_slot_rope(s)
    self._slot_rope_dirty = [False for _ in range(batch_size)]
    self._slot_rope_deltas = [0 for _ in range(batch_size)]
    self._slot_rope_written_end = [0 for _ in range(batch_size)]
    self._slot_rope_dirty_end = [0 for _ in range(batch_size)]

  def attach_vision(self, vision: Qwen4VisionModel) -> Qwen4VisionModel:
    """Attach a loaded `Qwen4VisionModel` and ensure per-slot RoPE tables when `batch_size > 1`."""
    self.vision = vision
    if self.batch_size > 1 and self.rope_cos.ndim == 2:
      self._init_caches(self.batch_size)
    return vision

  def _write_rope_segment(self, slot: int, start_pos: int, cos_seg: np.ndarray, sin_seg: np.ndarray) -> None:
    cos_c = np.ascontiguousarray(cos_seg, dtype=np.float32)
    sin_c = np.ascontiguousarray(sin_seg, dtype=np.float32)
    n_pos = int(cos_c.shape[0])
    if n_pos == 0:
      return
    rdim = int(self.cfg.rope_dim)
    assert cos_c.shape == (n_pos, rdim) and sin_c.shape == (n_pos, rdim)
    assert 0 <= start_pos and start_pos + n_pos <= self.cfg.max_context
    if self.rope_cos.ndim == 3:
      assert 0 <= slot < int(self.rope_cos.shape[0])
      byte_off = (slot * self.cfg.max_context + start_pos) * rdim * 4
    else:
      assert slot == 0, "Per-slot mRoPE requires vision-enabled 3D RoPE table when batch_size > 1"
      byte_off = start_pos * rdim * 4

    if isinstance(self.device, str) and self.device.startswith("CUDA") and _cuda is not None and _cuda_check is not None:
      dev = Device[self.device]
      stream = dev.streams[0]
      _cuda_check(_cuda.cuCtxSetCurrent(dev.context))
      _cuda_check(_cuda.cuMemcpyHtoDAsync_v2(int(self.rope_cos.uop.buffer._buf) + byte_off, cos_c.ctypes.data, int(cos_c.nbytes), stream))
      _cuda_check(_cuda.cuMemcpyHtoDAsync_v2(int(self.rope_sin.uop.buffer._buf) + byte_off, sin_c.ctypes.data, int(sin_c.nbytes), stream))
      _cuda_check(_cuda.cuStreamSynchronize(stream))
      return

    cos_full = self.rope_cos.numpy().copy()
    sin_full = self.rope_sin.numpy().copy()
    if self.rope_cos.ndim == 3:
      cos_full[slot, start_pos:start_pos + n_pos] = cos_c
      sin_full[slot, start_pos:start_pos + n_pos] = sin_c
    else:
      cos_full[start_pos:start_pos + n_pos] = cos_c
      sin_full[start_pos:start_pos + n_pos] = sin_c
    self.rope_cos.assign(Tensor(cos_full, dtype=dtypes.float32, device=self.device)).realize()
    self.rope_sin.assign(Tensor(sin_full, dtype=dtypes.float32, device=self.device)).realize()

  def _compute_shifted_base_rope(self, start_rope_pos: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    if length <= 0:
      rdim = int(self.cfg.rope_dim)
      return np.empty((0, rdim), dtype=np.float32), np.empty((0, rdim), dtype=np.float32)
    s = int(start_rope_pos)
    e = s + int(length)
    if s >= 0 and e <= self.cfg.max_context:
      return self._base_rope_cos_np[s:e], self._base_rope_sin_np[s:e]
    pos_tail = np.arange(s, e, dtype=np.float64)
    freqs = np.outer(pos_tail, self._inv_freq_f64)
    return (
      np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1).astype(np.float32),
      np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1).astype(np.float32),
    )

  def _ensure_slot_rope_ready(self, slot: int, needed_end: int) -> None:
    dirty = getattr(self, "_slot_rope_dirty", None)
    if not dirty or slot >= len(dirty) or not dirty[slot]:
      return
    need = min(int(needed_end), self.cfg.max_context)
    cur = int(self._slot_rope_written_end[slot])
    if need <= cur:
      return
    new_end = min(self.cfg.max_context, max(need, cur + 2048))
    delta = int(self._slot_rope_deltas[slot])
    tail_cos, tail_sin = self._compute_shifted_base_rope(cur + delta, new_end - cur)
    self._write_rope_segment(slot, cur, tail_cos, tail_sin)
    self._slot_rope_written_end[slot] = new_end
    if new_end > self._slot_rope_dirty_end[slot]:
      self._slot_rope_dirty_end[slot] = new_end

  def _reset_slot_rope(self, slot: int) -> None:
    if not self._slot_rope_dirty[slot]:
      return
    dirty_end = int(self._slot_rope_dirty_end[slot])
    if dirty_end <= 0 or dirty_end > self.cfg.max_context:
      dirty_end = self.cfg.max_context
    self._write_rope_segment(slot, 0, self._base_rope_cos_np[:dirty_end], self._base_rope_sin_np[:dirty_end])
    self._slot_rope_dirty[slot] = False
    self._slot_rope_deltas[slot] = 0
    self._slot_rope_written_end[slot] = 0
    self._slot_rope_dirty_end[slot] = 0

  def _set_slot_mrope(
    self,
    slot: int,
    mrope_cos: np.ndarray,
    mrope_sin: np.ndarray,
    *,
    next_rope_pos: int | None = None,
    start_pos: int = 0,
  ) -> None:
    T_seg = int(mrope_cos.shape[0])
    end_pos = int(start_pos) + T_seg
    assert 0 <= start_pos and end_pos <= self.cfg.max_context
    if next_rope_pos is None:
      next_rope_pos = end_pos
    delta = int(next_rope_pos) - end_pos
    rem = self.cfg.max_context - end_pos
    if delta == 0 and not self._slot_rope_dirty[slot]:
      self._write_rope_segment(slot, int(start_pos), mrope_cos, mrope_sin)
      self._slot_rope_written_end[slot] = self.cfg.max_context
      if end_pos > self._slot_rope_dirty_end[slot]:
        self._slot_rope_dirty_end[slot] = end_pos
    else:
      tail_n = min(rem, 512)
      if tail_n > 0:
        tail_cos, tail_sin = self._compute_shifted_base_rope(int(next_rope_pos), tail_n)
        cos_comb = np.concatenate([np.ascontiguousarray(mrope_cos, dtype=np.float32), tail_cos], axis=0)
        sin_comb = np.concatenate([np.ascontiguousarray(mrope_sin, dtype=np.float32), tail_sin], axis=0)
        self._write_rope_segment(slot, int(start_pos), cos_comb, sin_comb)
      else:
        self._write_rope_segment(slot, int(start_pos), mrope_cos, mrope_sin)
      written_end = end_pos + tail_n
      self._slot_rope_written_end[slot] = written_end
      if written_end > self._slot_rope_dirty_end[slot]:
        self._slot_rope_dirty_end[slot] = written_end
    self._slot_rope_dirty[slot] = True
    self._slot_rope_deltas[slot] = delta

  def _invalidate_slot_last_hx(self, slot: int) -> None:
    slot_hx = getattr(self, "_slot_last_hyper_x", None)
    if slot_hx is not None and slot < len(slot_hx):
      slot_hx[slot] = None
    if slot == 0 and hasattr(self, "_last_hyper_x"):
      self._last_hyper_x = None

  def encode_images_np(self, pixel_values: np.ndarray, image_grid_thw: np.ndarray) -> np.ndarray:
    """Run the loaded `Qwen4VisionModel` on preprocessed patches and return `(N_tokens, hidden_size)` float32."""
    if self.vision is None:
      raise RuntimeError("Vision is disabled (visual.safetensors not loaded)")
    if len(image_grid_thw) == 0 or len(pixel_values) == 0:
      return np.zeros((0, self.cfg.hidden_size), dtype=np.float32)
    return np.ascontiguousarray(self.vision(pixel_values, image_grid_thw).numpy(), dtype=np.float32)

  def prepare_multimodal_inputs(
    self,
    unexpanded_tokens: list[int],
    images: list[Any],
    *,
    start_pos: int = 0,
    allow_local_paths: bool = True,
  ) -> dict[str, Any]:
    """Load/preprocess images, run ViT, expand `<|image_pad|>` tokens, and compute 3D mRoPE cos/sin."""
    if self.vision is None:
      raise RuntimeError("Vision is disabled (visual.safetensors not loaded)")
    rgb_images = [
      img if (isinstance(img, np.ndarray) and img.ndim == 3 and img.dtype == np.uint8 and img.shape[2] == 3)
      else load_image_rgb(img, allow_local_paths=allow_local_paths)
      for img in images
    ]
    pixel_values, image_grid_thw = preprocess_images(rgb_images, self.vision.proc_cfg)
    image_embeds = self.encode_images_np(pixel_values, image_grid_thw)
    expanded_tokens, mm_token_type_ids = expand_image_pad_ids(
      unexpanded_tokens,
      image_grid_thw,
      image_token_id=self.cfg.image_token_id,
      merge_size=self.vision.cfg.spatial_merge_size,
    )
    pos_ids, next_rope_pos, mrope_delta = compute_rope_index(
      expanded_tokens,
      mm_token_type_ids,
      image_grid_thw,
      spatial_merge_size=self.vision.cfg.spatial_merge_size,
      start_position=int(start_pos),
    )
    mrope_cos, mrope_sin = compute_interleaved_mrope_cos_sin(
      pos_ids,
      rope_theta=self.cfg.rope_theta,
      rope_dim=self.cfg.rope_dim,
      mrope_section=self.cfg.mrope_section,
    )
    return {
      "tokens": expanded_tokens,
      "mm_token_type_ids": mm_token_type_ids,
      "image_grid_thw": image_grid_thw,
      "image_embeds": image_embeds,
      "mrope_cos": mrope_cos,
      "mrope_sin": mrope_sin,
      "next_rope_pos": next_rope_pos,
      "mrope_delta": mrope_delta,
    }

  def reset(self, batch_size: int = 1) -> None:
    if batch_size != self.batch_size:
      self._init_caches(batch_size)
      return
    self.seq_pos = 0
    self.seq_positions = [0 for _ in range(batch_size)]
    self.token_histories = [[] for _ in range(batch_size)]
    self._mtp_slots = [0 for _ in range(batch_size)]
    self._mtp_base_positions = [0 for _ in range(batch_size)]
    self._mtp_prev_emitted_slots = [[] for _ in range(batch_size)]
    self._mtp_active_slots = [False for _ in range(batch_size)]
    self._dflash2_active_slots = [False for _ in range(batch_size)]
    self._slot_last_hyper_x = [None for _ in range(batch_size)]
    self._slot_mtp_synced_pos = [-1 for _ in range(batch_size)]
    self._last_slot_topk = None
    self._last_hyper_x = None
    self._one_chunk_buf_slot = 0
    self._gdn_pending.clear()
    self._gdn_cache_bank = 0
    self._copy_indices.clear()
    for s in range(batch_size):
      if self._slot_rope_dirty[s]:
        self._reset_slot_rope(s)
    if self.dflash2 is not None:
      for s in range(min(batch_size, self.dflash2.max_batch)):
        self.dflash2.reset_slot(s)

  def sync_state_slot_to_base(self, slot: int) -> None:
    """Copy committed MTP rollback slot for `slot` back into canonical slot `slot`."""
    assert 0 <= slot < self.batch_size
    self.flush_pending_gdn_commit(sync=False)
    if not self._mtp_active_slots[slot]:
      return
    prev_t = int(self._mtp_slots[slot])
    if prev_t > 0:
      phys_src = self.batch_size + slot * (self.t_v - 1) + (prev_t - 1)
      sd = Tensor([phys_src, slot], dtype=dtypes.int32, device=self.device).realize()
      outs: list[Tensor] = []
      for st in self.gdn_rec_states.values():
        if int(st.shape[0]) > self.batch_size and not self._dflash2_active_slots[slot]:
          outs.append(cuda_copy_slot_to_base(st, sd))
      if outs:
        Tensor.realize(*outs)
    self._mtp_slots[slot] = 0
    self._mtp_active_slots[slot] = False
    self._dflash2_active_slots[slot] = False
    if slot == 0:
      self.seq_pos = self.seq_positions[0]

  def sync_state_slot_to_zero(self) -> None:
    """Copy committed MTP slot into slot 0 before falling back to non-MTP paths without reset()."""
    self.sync_state_slot_to_base(0)

  def close(self) -> None:
    self._sync_cuda_safe()
    if getattr(self, "_decode_runner", None) is not None:
      self._decode_runner.close()
      self._decode_runner = None
    if getattr(self, "_prefill_runner", None) is not None:
      self._prefill_runner.close()
      self._prefill_runner = None
    mtp_pf_runners = getattr(self, "_mtp_pf_runners", None)
    if mtp_pf_runners is not None:
      for mr in mtp_pf_runners.values():
        mr.close()
      mtp_pf_runners.clear()
    compact_runners = getattr(self, "_compact_decode_runners", None)
    if compact_runners is not None:
      for r_entry in compact_runners.values():
        r_entry[0].close()
      compact_runners.clear()
    mtp_runners = getattr(self, "_batch_mtp_runners", None)
    if mtp_runners is not None:
      for m_entry in mtp_runners.values():
        m_entry[0].close()
      mtp_runners.clear()
    self._close_dflash2_runtime_caches()
    commit_graphs = getattr(self, "_gdn_commit_graphs", None)
    if commit_graphs:
      dev_obj_c = Device[self.device]
      for c_entry in commit_graphs.values():
        c_entry[0].close()
        _free_pinned_ptr(dev_obj_c, c_entry[3])
      commit_graphs.clear()
    step_caches = getattr(self, "_gdn_step_caches", None)
    if step_caches is not None:
      step_caches.clear()
    pf_ds = getattr(self, "_pf_moe_d_stripe_bufs", None)
    if pf_ds is not None:
      pf_ds.clear()
    for _sc_attr in ("_qsa_dec_scratch_bufs", "_qsa_pf_scratch_bufs"):
      _sc_d = getattr(self, _sc_attr, None)
      if _sc_d is not None:
        _sc_d.clear()
    gdn_pending = getattr(self, "_gdn_pending", None)
    if gdn_pending is not None:
      gdn_pending.clear()
    if getattr(self, "dflash2", None) is not None:
      self.dflash2.close()
      self.dflash2 = None
    if getattr(self, "ple_storage", None) is not None:
      self.ple_storage.close()
      self.ple_storage = None
    self._ple_meta_gpu_t = None
    if getattr(self, "_ckpt_pin_ptr", None) is not None:
      _free_pinned_ptr(Device[self.device], self._ckpt_pin_ptr)
      self._ckpt_pin_ptr = None
      self._ckpt_pin_u8 = None
    for attr in (
      "gdn_conv_states", "gdn_rec_states", "ple_conv_states",
      "kv_k_caches", "kv_v_caches", "kv_k_scales", "kv_v_scales", "idx_k_rings", "idx_k_blk_caches",
    ):
      cache_dict = getattr(self, attr, None)
      if cache_dict is not None:
        cache_dict.clear()
    gc.collect()
    try:
      device = getattr(self, "device", None)
      if device is not None:
        dev_obj = Device[device]
        dev_obj.synchronize()
        if hasattr(dev_obj.allocator, "free_cache"):
          dev_obj.allocator.free_cache()
    except Exception:
      pass

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def attach_dflash2(self, dflash_dir: str | Path, weight_fmt: str = "mxfp8") -> DFlash2Qwen4Drafter:
    """Attach a standalone DFlash2 block-diffusion drafter and ensure T_v rollback caches are sized."""
    self._sync_cuda_safe()
    if self.embed_tokens_gpu is None:
      self.embed_tokens_gpu = Tensor(self.embed_tokens_u16, dtype=dtypes.uint16, device=self.device).realize()
    if self.dflash2 is not None:
      self.dflash2.close()
      self.dflash2 = None
    drafter = DFlash2Qwen4Drafter(self, dflash_dir, weight_fmt=weight_fmt)
    self.dflash2 = drafter
    need_t_v = max(self.t_v, drafter.block_size)
    cfg = self.cfg
    gdn_conv_len = cfg.linear_conv_kernel_dim - 1
    ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
    need_gdn_ring = 1 << max(4, (gdn_conv_len + need_t_v - 1).bit_length())
    need_ple_ring = 1 << max(5, (ple_conv_len + need_t_v - 1).bit_length())
    cur_gdn_ring = int(next(iter(self.gdn_conv_states.values())).shape[1]) if self.gdn_conv_states else 0
    cur_ple_ring = int(next(iter(self.ple_conv_states.values())).shape[1]) if self.ple_conv_states else 0
    cur_cache_tv = int(next(iter(self._gdn_step_caches.values())).shape[-2]) if self._gdn_step_caches else 0
    self.t_v = need_t_v
    if cur_gdn_ring < need_gdn_ring or cur_ple_ring < need_ple_ring or cur_cache_tv < need_t_v:
      self._init_caches(batch_size=self.batch_size)
    else:
      self._sync_cuda_safe()
      if self._prefill_runner is not None:
        self._prefill_runner.close()
        self._prefill_runner = None
      self._prefill_jit = None
      self._close_dflash2_runtime_caches()
    return drafter

  def _close_dflash2_runtime_caches(self) -> None:
    df2_runners = getattr(self, "_dflash2_verify_runners", None)
    if df2_runners is not None:
      for d_entry in df2_runners.values():
        d_entry[0].close()
      df2_runners.clear()
    df2_tree_runners = getattr(self, "_dflash2_tree_verify_runners", None)
    if df2_tree_runners is not None:
      for dt_entry in df2_tree_runners.values():
        dt_entry[0].close()
      df2_tree_runners.clear()
    df2_acc_graphs = getattr(self, "_dflash2_accept_graphs", None)
    if df2_acc_graphs is not None:
      for a_graph in df2_acc_graphs.values():
        a_graph.close()
      df2_acc_graphs.clear()
    df2_tree_acc_graphs = getattr(self, "_dflash2_tree_accept_graphs", None)
    if df2_tree_acc_graphs is not None:
      for ta_graph in df2_tree_acc_graphs.values():
        ta_graph.close()
      df2_tree_acc_graphs.clear()
    tree_cgraphs = getattr(self, "_tree_commit_graphs", None)
    if tree_cgraphs:
      dev_obj_c = Device[self.device]
      for tc_entry in tree_cgraphs.values():
        tc_entry[0].close()
        _free_pinned_ptr(dev_obj_c, tc_entry[3])
      tree_cgraphs.clear()
    tree_dev_cgraphs = getattr(self, "_tree_commit_dev_graphs", None)
    if tree_dev_cgraphs is not None:
      for cg_dev in tree_dev_cgraphs.values():
        cg_dev.close()
      tree_dev_cgraphs.clear()
    tree_ikv = getattr(self, "_tree_ikv_bufs", None)
    if tree_ikv is not None:
      tree_ikv.clear()
    for t_attr in ("_tree_gdn_conv_bufs", "_tree_ple_conv_bufs"):
      t_dict = getattr(self, t_attr, None)
      if t_dict is not None:
        t_dict.clear()

  def _embed_np(self, token_ids_np: np.ndarray) -> np.ndarray:
    u16 = self.embed_tokens_u16[token_ids_np]
    return (u16.astype(np.uint32) << 16).view(np.float32)

  def _lookup_ple_raw(
    self,
    batch_tokens: list[list[int]],
    slot: int | None = None,
    slot_ids: list[int] | None = None,
  ) -> np.ndarray | None:
    if self.ple_storage is None or self.ple_meta is None:
      return None
    if slot_ids is not None:
      histories = [self.token_histories[int(s)] if 0 <= int(s) < len(self.token_histories) else [] for s in slot_ids]
    elif slot is not None:
      histories = [self.token_histories[slot]]
    else:
      histories = self.token_histories
    rids = batch_row_ids(
      batch_tokens, histories,
      self.ple_meta["eos"], self.ple_meta["multipliers"], self.ple_meta["sizes"], self.ple_meta["offsets"]
    )
    return self.ple_storage.lookup_rows_raw(rids)

  def _get_ple_prev_arr(self, slot_ids: list[int]) -> np.ndarray | None:
    if self.ple_meta is None:
      return None
    n_prev = len(self.ple_meta["multipliers"]) - 1
    if n_prev <= 0 or n_prev > 16:
      return None
    B = len(slot_ids)
    buf = getattr(self, "_ple_prev_buf", None)
    if buf is None or buf.shape != (B, n_prev):
      buf = np.empty((B, n_prev), dtype=np.int64)
      self._ple_prev_buf = buf
    eos = int(self.ple_meta["eos"])
    if n_prev == 2:
      n_hist = len(self.token_histories)
      for b, sid in enumerate(slot_ids):
        si = int(sid)
        if 0 <= si < n_hist:
          hist = self.token_histories[si]
          hlen = len(hist)
          if hlen >= 2:
            t0 = int(hist[-1])
            if t0 == eos:
              buf[b, 0] = eos
              buf[b, 1] = eos
            else:
              t1 = int(hist[-2])
              buf[b, 0] = t0
              buf[b, 1] = eos if t1 == eos else t1
          elif hlen == 1:
            t0 = int(hist[0])
            buf[b, 0] = eos if t0 == eos else t0
            buf[b, 1] = eos
          else:
            buf[b, 0] = eos
            buf[b, 1] = eos
        else:
          buf[b, 0] = eos
          buf[b, 1] = eos
    else:
      buf.fill(eos)
      for b, sid in enumerate(slot_ids):
        if 0 <= int(sid) < len(self.token_histories):
          hist = self.token_histories[int(sid)]
          for tok in hist[-n_prev:]:
            t_i = int(tok)
            if t_i == eos:
              buf[b, :] = eos
            else:
              if n_prev > 1:
                buf[b, 1:] = buf[b, :-1]
              buf[b, 0] = t_i
    return buf

  def _lookup_ple_into(
    self,
    tokens_arr: np.ndarray,
    out_arr: np.ndarray,
    slot: int | None = None,
    slot_ids: list[int] | None = None,
    col0_buf: np.ndarray | None = None,
    prev_arr: np.ndarray | None = None,
  ) -> bool:
    if self.ple_storage is None or self.ple_meta is None:
      return False
    if prev_arr is None:
      if slot_ids is not None:
        histories = [self.token_histories[int(s)] if 0 <= int(s) < len(self.token_histories) else [] for s in slot_ids]
      elif slot is not None:
        histories = [self.token_histories[slot]]
      else:
        histories = self.token_histories
    else:
      histories = ()
    self.ple_storage.lookup_tokens_into(
      tokens_arr, histories,
      self.ple_meta["eos"], self.ple_meta["multipliers"], self.ple_meta["sizes"], self.ple_meta["offsets"],
      out_arr, col0_buf=col0_buf, prev_arr=prev_arr,
    )
    return True

  def _lookup_ple_tree_raw(
    self,
    batch_tokens: Sequence[Sequence[int]],
    batch_parents: Sequence[Sequence[int]],
    slot_ids: list[int] | None = None,
  ) -> np.ndarray | None:
    if self.ple_storage is None or self.ple_meta is None:
      return None
    if slot_ids is not None:
      histories = [self.token_histories[int(s)] if 0 <= int(s) < len(self.token_histories) else [] for s in slot_ids]
    else:
      histories = self.token_histories
    rids = batch_tree_row_ids(
      batch_tokens, batch_parents, histories,
      self.ple_meta["eos"], self.ple_meta["multipliers"], self.ple_meta["sizes"], self.ple_meta["offsets"],
    )
    return self.ple_storage.lookup_rows_raw(rids)

  def _lookup_ple_tree_into(
    self,
    tokens_arr: np.ndarray,
    parents_arr: np.ndarray,
    out_arr: np.ndarray,
    slot_ids: list[int] | None = None,
    col0_buf: np.ndarray | None = None,
    prev_arr: np.ndarray | None = None,
  ) -> bool:
    if self.ple_storage is None or self.ple_meta is None:
      return False
    if prev_arr is None:
      if slot_ids is not None:
        histories = [self.token_histories[int(s)] if 0 <= int(s) < len(self.token_histories) else [] for s in slot_ids]
      else:
        histories = self.token_histories
    else:
      histories = ()
    self.ple_storage.lookup_tokens_into(
      tokens_arr, histories,
      self.ple_meta["eos"], self.ple_meta["multipliers"], self.ple_meta["sizes"], self.ple_meta["offsets"],
      out_arr, col0_buf=col0_buf, prev_arr=prev_arr, parents_arr=parents_arr,
    )
    return True

  def _ensure_tree_ikv_bufs(self) -> None:
    cfg = self.cfg
    conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    ple_c_dim = cfg.hc_count * cfg.hidden_size
    for li, layer in enumerate(self.layers):
      if layer.ple is not None:
        pbuf = self._tree_ple_conv_bufs.get(li)
        if pbuf is None or int(pbuf.shape[0]) != self.batch_size or int(pbuf.shape[1]) < self.t_v:
          self._tree_ple_conv_bufs[li] = Tensor.zeros(
            (self.batch_size, self.t_v, ple_c_dim), dtype=dtypes.float32, device=self.device,
          ).realize()
      if layer.layer_type == "linear_attention":
        gbuf = self._tree_gdn_conv_bufs.get(li)
        if gbuf is None or int(gbuf.shape[0]) != self.batch_size or int(gbuf.shape[1]) < self.t_v:
          self._tree_gdn_conv_bufs[li] = Tensor.zeros(
            (self.batch_size, self.t_v, conv_dim), dtype=dtypes.float32, device=self.device,
          ).realize()
        continue
      buf = self._tree_ikv_bufs.get(li)
      if buf is None or int(buf.shape[0]) != self.batch_size:
        self._tree_ikv_bufs[li] = Tensor.zeros(
          (self.batch_size, 8, cfg.indexer_head_dim), dtype=dtypes.float16, device=self.device,
        ).realize()

  def _gated_residual_pre(self, hyper_x: Tensor, hc: GatedResidualWeights,
                          pos_buf: Tensor | None = None,
                          pre_normed_xn: Tensor | None = None,
                          pre_normed_is_bf16: bool = False) -> tuple[Tensor, Tensor | None]:
    assert hc.down_inj_bf16x is not None and hc.up_bf16x is not None
    cfg = self.cfg
    B, T, _ = hyper_x.shape
    M = B * T
    I_hc = cfg.hc_count * cfg.hidden_size
    if pre_normed_xn is not None:
      xn = pre_normed_xn
      use_bf16_xn = pre_normed_is_bf16
    elif (M >= 128 or (17 <= M <= 32 and pos_buf is None)) and I_hc % 64 == 0 and cfg.hc_lowrank % 64 == 0:
      use_bf16_xn = True
      xn = cuda_grouped_rmsnorm_bf16(hyper_x, hc.hc_norm_w, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pos_buf)
    else:
      use_bf16_xn = False
      xn = cuda_grouped_rmsnorm(hyper_x, hc.hc_norm_w, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pos_buf)
    xn2 = xn.reshape(M, I_hc)
    sm_d, ex_d, hd_d, rw_d, _, _ = hc.down_inj_bf16x
    mix_mid, inj_w = cuda_bf16x_hc_down_inj(
      sm_d, ex_d, hd_d, rw_d, xn2, M=M, LR=cfg.hc_lowrank, HC=cfg.hc_count, I=I_hc,
      has_inject=hc.has_inject, pos_buf=pos_buf, x_is_bf16=use_bf16_xn,
    )
    sm_u, ex_u, hd_u, rw_u, _, _ = hc.up_bf16x
    mixed = cuda_bf16x_hc_up_mix(
      sm_u, ex_u, hd_u, rw_u, mix_mid, xn2, M=M, D=cfg.hidden_size, LR=cfg.hc_lowrank,
      hc_count=cfg.hc_count, pos_buf=pos_buf, x_is_bf16=use_bf16_xn,
    )
    return mixed.reshape(B, T, cfg.hidden_size), inj_w

  def _gated_residual_inject(self, hyper_x: Tensor, sub_out: Tensor, inj_w: Tensor,
                             pos_buf: Tensor | None = None) -> Tensor:
    return cuda_hc_inject_add(hyper_x, sub_out, inj_w, hc_count=self.cfg.hc_count, pos_buf=pos_buf)

  def _gated_residual_inject_and_norm(self, hyper_x: Tensor, sub_out: Tensor, inj_w: Tensor,
                                      next_norm_w: Tensor, out_bf16: bool = False,
                                      pos_buf: Tensor | None = None) -> tuple[Tensor, Tensor]:
    return cuda_hc_inject_and_grouped_rmsnorm(
      hyper_x, sub_out, inj_w, next_norm_w, hc_count=self.cfg.hc_count, eps=self.cfg.rms_norm_eps,
      out_bf16=out_bf16, pos_buf=pos_buf,
    )

  def _ple_forward(self, layer_idx: int, hyper_x: Tensor, ple_w: PLEWeights,
                   ple_raw_u8: Tensor, pos_buf: Tensor, use_pb: bool = False,
                   per_slot_pos: bool = False, batch_meta: bool = False) -> Tensor:
    cfg = self.cfg
    B, T, _ = hyper_x.shape
    pb = pos_buf if use_pb else None
    use_slot_id = (not per_slot_pos) and (not batch_meta) and (int(B) == 1) and (self.batch_size > 1)
    rpt = max(1, self.num_ple_heads)
    if self.ple_fmt == "mxfp8":
      emb = cuda_mxfp8_ple_decode(ple_raw_u8, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "bf16":
      emb = cuda_bf16_ple_decode(ple_raw_u8, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "nvfp4":
      assert self.ple_scale2_t is not None
      emb = cuda_nvfp4_ple_decode(ple_raw_u8, self.ple_scale2_t, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    else:
      raise ValueError(f"Unsupported PLE fmt: {self.ple_fmt}")
    emb = emb.reshape(B, T, cfg.ple_embed_dim)
    k = cuda_grouped_rmsnorm(
      cuda_bf16_linear(ple_w.key_proj, emb, pos_buf=pb), ple_w.norm_key, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps,
      pos_buf=pb,
    )
    v = cuda_bf16_linear(ple_w.value_proj, emb, pos_buf=pb)
    q = cuda_grouped_rmsnorm(hyper_x, ple_w.norm_query, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pb)
    gated, conv_in = cuda_ple_gate_and_norm(k, v, q, ple_w.norm_conv, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps, pos_buf=pb)
    conv_out = cuda_causal_conv1d_silu_ring_inplace(
      conv_in, ple_w.conv1d, self.ple_conv_states[layer_idx], pos_buf, dilation=cfg.ngram_size,
      use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    )
    return cuda_add3(hyper_x, gated, conv_out, pos_buf=pb)

  def _gdn_forward(self, layer_idx: int, x: Tensor, w: GDNWeights, pos_buf: Tensor,
                   use_pb: bool = False, per_slot_pos: bool = False,
                   batch_meta: bool = False) -> Tensor:
    assert w.in_proj_fused is not None and w.out_proj is not None
    assert w.conv1d is not None and w.neg_exp_a is not None and w.dt_bias is not None and w.norm_w is not None
    cfg = self.cfg
    B = int(x.shape[0])
    conv_dim = cfg.linear_num_key_heads * 256 + cfg.linear_num_value_heads * 128
    v_dim = cfg.linear_num_value_heads * 128
    h_v = cfg.linear_num_value_heads
    total_dim = conv_dim + v_dim + 2 * h_v
    pb = pos_buf if use_pb else None
    use_slot_id = (not per_slot_pos) and (not batch_meta) and (B == 1) and (self.batch_size > 1)

    fused = _mxfp8_linear(x, w.in_proj_fused.w, w.in_proj_fused.s, pos_buf=pb)
    conv_out = cuda_causal_conv1d_silu_ring_inplace(
      fused, w.conv1d, self.gdn_conv_states[layer_idx], pos_buf, dilation=1, x_stride=total_dim,
      use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    )
    core = cuda_gdn_recurrence_fused_inplace(
      conv_out, fused, fused, w.neg_exp_a, w.dt_bias, self.gdn_rec_states[layer_idx], pos_buf,
      h_k=cfg.linear_num_key_heads, h_v=h_v,
      ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
      use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    )
    gated = cuda_rmsnorm_gated_sigmoid(
      core, fused, w.norm_w, eps=cfg.rms_norm_eps, z_stride=total_dim, z_offset=conv_dim, pos_buf=pb,
    )
    return _mxfp8_linear(gated, w.out_proj.w, w.out_proj.s, pos_buf=pb)

  def _qsa_forward(self, layer_idx: int, x: Tensor, w: QSAWeights, pos_buf: Tensor,
                   is_prefill_graph: bool = False, per_slot_pos: bool = False,
                   use_slot_id: bool | None = None, batch_meta: bool = False,
                   tree_meta_buf: Tensor | None = None,
                   prefer_bf16tc: bool = False) -> Tensor:
    assert w.qkvi_fused is not None and w.o_proj is not None
    assert w.q_norm is not None and w.k_norm is not None and w.idx_q_norm is not None and w.idx_k_norm is not None
    cfg = self.cfg
    B, T, _ = (int(d) for d in x.shape)
    assert (B == 1) or (batch_meta and not is_prefill_graph) or (per_slot_pos and T == 1 and not is_prefill_graph)
    use_slot_id_eff = (
      ((not per_slot_pos) and (not batch_meta) and (B == 1) and (self.batch_size > 1))
      if use_slot_id is None else bool(use_slot_id)
    )

    fused_qkvi = _mxfp8_linear(x, w.qkvi_fused.w, w.qkvi_fused.s, pos_buf=(pos_buf if is_prefill_graph else None),
                               prefer_bf16tc=prefer_bf16tc)
    if tree_meta_buf is not None:
      assert batch_meta and not is_prefill_graph and not per_slot_pos and layer_idx in self._tree_ikv_bufs
      q, gate, iq, kv_k_after, kv_v_after, tikv_after, k_sc_after, v_sc_after = cuda_qsa_prep_and_cache_update_fused_tree(
        fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
        self.rope_cos, self.rope_sin,
        self.kv_k_caches[layer_idx], self.kv_v_caches[layer_idx], self._tree_ikv_bufs[layer_idx],
        pos_buf, tree_meta_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        kv_k_scales=(self.kv_k_scales[layer_idx] if self.kv_format == "nvfp4" else None),
        kv_v_scales=(self.kv_v_scales[layer_idx] if self.kv_format == "nvfp4" else None),
      )
      sel_blocks_after, sel_meta_after = cuda_qsa_indexer_topk_tree(
        iq, self.idx_k_blk_caches[layer_idx], self.idx_k_rings[layer_idx], tikv_after,
        w.idx_k_norm, self.rope_cos, self.rope_sin,
        pos_buf, tree_meta_buf,
        indexer_budget=cfg.indexer_budget, compress_ratio=cfg.indexer_compress_ratio,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        rope_dim=cfg.rope_dim, eps=cfg.rms_norm_eps,
        scratch=self._qsa_dec_scratch_bufs,
        scratch_key=layer_idx,
      )
      attn_out = cuda_qsa_flash_attn_tree(
        q, gate, kv_k_after, kv_v_after,
        sel_blocks_after, sel_meta_after, pos_buf, tree_meta_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, compress_ratio=cfg.indexer_compress_ratio,
        block_topk=cfg.indexer_budget // cfg.indexer_compress_ratio,
        kv_k_scales=k_sc_after, kv_v_scales=v_sc_after,
      )
      return _mxfp8_linear(attn_out, w.o_proj.w, w.o_proj.s, pos_buf=None, prefer_bf16tc=prefer_bf16tc)
    if self.kv_format == "nvfp4":
      q, gate, iq, kv_k_after, kv_v_after, idx_k_ring_after, k_sc_after, v_sc_after = cuda_qsa_prep_and_cache_update_fused_nvfp4(
        fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
        self.rope_cos, self.rope_sin,
        self.kv_k_caches[layer_idx], self.kv_v_caches[layer_idx], self.idx_k_rings[layer_idx],
        self.kv_k_scales[layer_idx], self.kv_v_scales[layer_idx],
        pos_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        use_slot_id=use_slot_id_eff, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      )
    else:
      k_sc_after = v_sc_after = None
      q, gate, iq, kv_k_after, kv_v_after, idx_k_ring_after = cuda_qsa_prep_and_cache_update_fused(
        fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
        self.rope_cos, self.rope_sin,
        self.kv_k_caches[layer_idx], self.kv_v_caches[layer_idx], self.idx_k_rings[layer_idx],
        pos_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        use_slot_id=use_slot_id_eff, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      )
    idx_k_blk_after = cuda_qsa_update_idx_blocks(
      idx_k_ring_after, self.idx_k_blk_caches[layer_idx],
      w.idx_k_norm, self.rope_cos, self.rope_sin, pos_buf,
      T=T, compress_ratio=cfg.indexer_compress_ratio,
      idx_head_dim=cfg.indexer_head_dim, rope_dim=cfg.rope_dim,
      eps=cfg.rms_norm_eps,
      use_slot_id=use_slot_id_eff, per_slot_pos=per_slot_pos, batch_meta=batch_meta, B_eff=B,
    )
    sel_blocks_after, sel_meta_after = cuda_qsa_indexer_topk(
      iq, idx_k_blk_after, pos_buf,
      indexer_budget=cfg.indexer_budget, compress_ratio=cfg.indexer_compress_ratio,
      idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
      use_slot_id=use_slot_id_eff, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      scratch=(self._qsa_dec_scratch_bufs if T <= 8 else self._qsa_pf_scratch_bufs),
      scratch_key=(layer_idx if T <= 8 else 0),
    )
    attn_out = cuda_qsa_flash_attn(
      q, gate, kv_k_after, kv_v_after,
      sel_blocks_after, sel_meta_after, pos_buf,
      h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
      head_dim=cfg.head_dim, compress_ratio=cfg.indexer_compress_ratio,
      block_topk=cfg.indexer_budget // cfg.indexer_compress_ratio,
      use_slot_id=use_slot_id_eff, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      kv_k_scales=k_sc_after, kv_v_scales=v_sc_after,
    )
    return _mxfp8_linear(attn_out, w.o_proj.w, w.o_proj.s, pos_buf=(pos_buf if is_prefill_graph else None),
                         prefer_bf16tc=prefer_bf16tc)

  def _moe_forward(self, layer_idx: int, x: Tensor, w: MoEWeights, pos_buf: Tensor,
                   is_prefill_graph: bool = False) -> Tensor:
    assert w.sh_gu_fused is not None and w.sh_down is not None and w.router_sh_w is not None
    assert w.gate_exps is not None and w.up_exps is not None and w.down_exps is not None
    cfg = self.cfg
    B, T, D = x.shape
    M = B * T
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    x2 = x.reshape(M, D)
    pb = pos_buf if is_prefill_graph else None

    sh_mid = cuda_mxfp8_gate_up_silu(w.sh_gu_fused.w, w.sh_gu_fused.s, x2, pos_buf=pb)
    sh_out = cuda_mxfp8_dense_gemm(w.sh_down.w, w.sh_down.s, sh_mid, pos_buf=pb)

    router_sh_logits = cuda_bf16_linear(w.router_sh_w, x2, pos_buf=pb)
    if isinstance(w.gate_exps, MXFP8ExpertStack):
      return self._moe_forward_mxfp8(x, w, sh_out, router_sh_logits, pos_buf, is_prefill_graph=is_prefill_graph)
    use_prefill_w4a4 = bool(
      self.prefill_w4a4_moe and is_prefill_graph and M >= 128 and D % 128 == 0
      and cfg.moe_intermediate_size % 64 == 0 and _supports_sm12x_block_scaled_mma(self.device)
    )
    use_prefill_rtopk_xbf16 = bool(
      is_prefill_graph and (not use_prefill_w4a4) and M >= 128
      and D % 256 == 0 and cfg.moe_intermediate_size % 256 == 0
      and E <= 1024 and K <= 32 and _supports_hw_fp4(self.device)
    )
    x_bf16_pre: Tensor | None = None
    if use_prefill_rtopk_xbf16:
      sel_t, weights_t, x_bf16_pre = cuda_router_topk_xbf16(
        router_sh_logits, x2, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=pb,
      )
    else:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=pb)

    if (not is_prefill_graph) and 1 <= M <= 4 and cfg.moe_intermediate_size % 16 == 0:
      mid = cuda_nvfp4_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, sel_t, x_share=K,
      )
      out = cuda_nvfp4_moe_down_wsum_t1(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, sel_t, weights_t, sh_out, router_sh_logits, sh_gate_off=E,
      )
      return out.reshape(B, T, D)

    if use_prefill_w4a4:
      tile_m = 256 if M > 4096 else 128
      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pos_buf, E=E, K=K, M=M, tile_m=tile_m)
      xq, xsc, xs2 = cuda_quant_nvfp4(x2, pos_buf=pos_buf)
      mid_rank = cuda_nvfp4_moe_grouped_fp4tc_gu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        xq, xsc, xs2, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      mq, msc, ms2 = cuda_quant_nvfp4(mid_rank, pos_buf=pos_buf, rows_per_tok=K)
      out_init = cuda_moe_init_shared_out(
        sh_out, router_sh_logits, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pos_buf,
      )
      out = cuda_nvfp4_moe_grouped_fp4tc_down_add(
        out_init, w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mq, msc, ms2, weights_t, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      return out.reshape(B, T, D)

    if is_prefill_graph and M >= 128 and D % 128 == 0 and cfg.moe_intermediate_size % 128 == 0 and _supports_hw_fp4(self.device):
      if D % 256 == 0 and cfg.moe_intermediate_size % 256 == 0:
        tile_m = 128 if M >= 512 else 64
        sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pos_buf, E=E, K=K, M=M, tile_m=tile_m)
        x_bf16 = x_bf16_pre if x_bf16_pre is not None else cuda_fp32_to_bf16(x2, pos_buf=pos_buf)
        mid_rank = cuda_nvfp4_moe_tiled_bf16tc_gu_bf16(
          w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
          w.up_exps.w, w.up_exps.s, w.up_exps.s2,
          x_bf16, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
        )
        stripes = 8 if (D % 1024 == 0 and (D // 8) <= 1024 and (256 % ((D // 8) // 4)) == 0) else 0
        if stripes > 0:
          d_s = D // stripes
          ds_key = (M, K, d_s)
          ds_buf = self._pf_moe_d_stripe_bufs.get(ds_key)
          if ds_buf is None:
            ds_buf = Tensor.empty((M * K, d_s), dtype=dtypes.float32, device=self.device).realize()
            self._pf_moe_d_stripe_bufs[ds_key] = ds_buf
          out = cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped(
            w.down_exps.w, w.down_exps.s, w.down_exps.s2,
            mid_rank, sp, tmeta, tcnt,
            weights_t, sh_out, router_sh_logits,
            E=E, K=K, M=M, tile_m=tile_m, stripes=stripes,
            sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pos_buf,
            d_stripe_buf=ds_buf,
          )
          return out.reshape(B, T, D)
        d = cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in(
          w.down_exps.w, w.down_exps.s, w.down_exps.s2,
          mid_rank, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
        )
        out = cuda_moe_weighted_sum_add(
          d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pos_buf,
        )
        return out.reshape(B, T, D)
      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pos_buf, E=E, K=K, M=M, tile_m=64)
      mid_rank = cuda_nvfp4_moe_tiled_bf16tc_gu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_tiled_bf16tc_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid_rank, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      out = cuda_moe_weighted_sum_add(
        d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pos_buf,
      )
      return out.reshape(B, T, D)

    if is_prefill_graph:
      if M <= 16:
        act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, pos_buf, E=E, K=K, M=M)
        mid = cuda_nvfp4_moe_compact_gu_silu(
          w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
          w.up_exps.w, w.up_exps.s, w.up_exps.s2,
          x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
        )
        d = cuda_nvfp4_moe_compact_down(
          w.down_exps.w, w.down_exps.s, w.down_exps.s2,
          mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
        )
      else:
        exp_off_a, sorted_a = cuda_moe_group_sort(sel_t, pos_buf, E=E, K=K, M=M)
        mid = cuda_nvfp4_moe_grouped_gate_up_silu(
          w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
          w.up_exps.w, w.up_exps.s, w.up_exps.s2,
          x2, exp_off_a, sorted_a, E=E, K=K, M=M,
        )
        d = cuda_nvfp4_moe_grouped_down(
          w.down_exps.w, w.down_exps.s, w.down_exps.s2,
          mid, exp_off_a, sorted_a, E=E, K=K, M=M,
        )
    elif 2 <= M <= 16:
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, None, E=E, K=K, M=M)
      mid = cuda_nvfp4_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_compact_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    else:
      mid = cuda_nvfp4_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, sel_t, x_share=K,
      )
      d = cuda_nvfp4_sep_gemv(w.down_exps.w, w.down_exps.s, w.down_exps.s2, mid, sel=sel_t, x_share=1)

    out = cuda_moe_weighted_sum_add(
      d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb
    )
    return out.reshape(B, T, D)

  def _moe_forward_mxfp8(
    self,
    x: Tensor,
    w: MoEWeights,
    sh_out: Tensor,
    router_sh_logits: Tensor,
    pos_buf: Tensor,
    is_prefill_graph: bool = False,
  ) -> Tensor:
    assert isinstance(w.gate_exps, MXFP8ExpertStack)
    assert isinstance(w.up_exps, MXFP8ExpertStack)
    assert isinstance(w.down_exps, MXFP8ExpertStack)
    cfg = self.cfg
    B, T, D = x.shape
    M = B * T
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    x2 = x.reshape(M, D)
    pb = pos_buf if is_prefill_graph else None

    sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=pb)

    if (not is_prefill_graph) and 1 <= M <= 4 and cfg.moe_intermediate_size % 32 == 0 and D % 32 == 0:
      mid = cuda_mxfp8_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s, x2, sel_t, x_share=K,
      )
      out = cuda_mxfp8_moe_down_wsum_t1(
        w.down_exps.w, w.down_exps.s, mid, sel_t, weights_t, sh_out, router_sh_logits, sh_gate_off=E,
      )
      return out.reshape(B, T, D)

    if (
      M >= 33 and D % 64 == 0 and cfg.moe_intermediate_size % 64 == 0
      and _supports_sm12x_block_scaled_mma(self.device)
    ):
      tile_m = 128 if (M >= 512 and D % 128 == 0 and cfg.moe_intermediate_size % 128 == 0) else 64
      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pb, E=E, K=K, M=M, tile_m=tile_m)
      xq, xsc = cuda_quant_mxfp8(x2, pos_buf=pb, rows_per_tok=1)
      mq, msc = cuda_mxfp8_moe_grouped_tc_gu_q(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
        xq, xsc, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
      )
      if is_prefill_graph and M >= 128:
        if D % 1024 == 0 and (D // 8) % 128 == 0 and (D // 8) <= 1024 and (256 % ((D // 8) // 4)) == 0:
          stripes = 8
        elif (
          D % 4 == 0
          and (D // 4) <= 1024
          and (D // 4) % 64 == 0
          and (256 % ((D // 4) // 4)) == 0
          and (tile_m <= 64 or (D // 4) % 128 == 0)
        ):
          stripes = 4
        else:
          stripes = 0
      else:
        stripes = 0
      if stripes > 0:
        d_s = D // stripes
        ds_buf = None
        if is_prefill_graph:
          ds_key = (M, K, d_s)
          ds_buf = self._pf_moe_d_stripe_bufs.get(ds_key)
          if ds_buf is None:
            ds_buf = Tensor.empty((M * K, d_s), dtype=dtypes.float32, device=self.device).realize()
            self._pf_moe_d_stripe_bufs[ds_key] = ds_buf
        out = cuda_mxfp8_moe_grouped_tc_down_wsum_striped(
          w.down_exps.w, w.down_exps.s, mq, msc, sp, tmeta, tcnt,
          weights_t, sh_out, router_sh_logits,
          E=E, K=K, M=M, tile_m=tile_m, stripes=stripes,
          sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb, d_stripe_buf=ds_buf,
        )
        return out.reshape(B, T, D)
      d = cuda_mxfp8_moe_grouped_tc_down(
        w.down_exps.w, w.down_exps.s, mq, msc, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
      )
    elif is_prefill_graph or (2 <= M <= 32):
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, pb, E=E, K=K, M=M)
      mid = cuda_mxfp8_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_mxfp8_moe_compact_down(
        w.down_exps.w, w.down_exps.s, mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    else:
      mid = cuda_mxfp8_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s, x2, sel_t, x_share=K,
      )
      out = cuda_mxfp8_moe_down_wsum_t1(
        w.down_exps.w, w.down_exps.s, mid, sel_t, weights_t, sh_out, router_sh_logits, sh_gate_off=E,
      )
      return out.reshape(B, T, D)

    out = cuda_moe_weighted_sum_add(
      d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb,
    )
    return out.reshape(B, T, D)

  def _lm_head(self, x_last: Tensor, out_buf: Tensor | None = None) -> Tensor:
    B = int(x_last.shape[0])
    if self.lm_head_mxfp8 is not None:
      return cuda_mxfp8_dense_gemm(self.lm_head_mxfp8.w, self.lm_head_mxfp8.s, x_last, out_buf=out_buf)
    if self.lm_head_bf16x is not None:
      sm_b, exp_b, hdr_b, raw_b, O, I = self.lm_head_bf16x
      return cuda_dense_bf16x_gemm(sm_b, exp_b, hdr_b, raw_b, x_last, B, O, I, out_buf=out_buf)
    assert self.lm_head_bf16_fallback is not None
    lg = cuda_bf16_linear(self.lm_head_bf16_fallback, x_last)
    return out_buf.assign(lg) if out_buf is not None else lg

  def _draft_lm_head(self, x_last: Tensor) -> Tensor:
    # For M <= 32, W4A16 BF16-TC NVFP4 (~1.3-1.6 ms) beats BF16x (~3.5-3.6 ms) with zero target precision impact.
    if int(x_last.shape[0]) > 32:
      return self._lm_head(x_last)
    if self.lm_head_draft_nvfp4 is not None:
      assert self._draft_sel0 is not None
      return cuda_nvfp4_draft_lm_head(
        self.lm_head_draft_nvfp4.w, self.lm_head_draft_nvfp4.s, self.lm_head_draft_nvfp4.s2,
        x_last, self._draft_sel0,
      )
    return self._lm_head(x_last)

  def _mtp_input_fuse(self, emb_f32: Tensor, hyper_x_f32: Tensor, pos_buf: Tensor | None = None) -> Tensor:
    """Exact Qwen4Exp residual_linear_shared MTP fusion: fc_emb(norm(e))[:,None,:] + fc_hid(norm_8192(h).view(M,4,D))."""
    assert self.mtp is not None
    cfg = self.cfg
    M = int(emb_f32.shape[0])
    e_norm = cuda_rmsnorm_1d(emb_f32, self.mtp.pre_fc_norm_embedding, eps=cfg.rms_norm_eps, pos_buf=pos_buf)
    h_norm = cuda_rmsnorm_1d(hyper_x_f32, self.mtp.pre_fc_norm_hidden, eps=cfg.rms_norm_eps, pos_buf=pos_buf)
    if M >= 128 and self.mtp.fc_embedding_mxfp8 is not None:
      e_proj = cuda_mxfp8_dense_gemm(self.mtp.fc_embedding_mxfp8.w, self.mtp.fc_embedding_mxfp8.s, e_norm, pos_buf=pos_buf)
    else:
      e_proj = cuda_bf16_linear(self.mtp.fc_embedding, e_norm, pos_buf=pos_buf)
    m_h = M * cfg.hc_count
    h_in = h_norm.reshape(m_h, cfg.hidden_size)
    if m_h >= 128 and self.mtp.fc_hidden_mxfp8 is not None:
      h_proj = cuda_mxfp8_dense_gemm(self.mtp.fc_hidden_mxfp8.w, self.mtp.fc_hidden_mxfp8.s, h_in, pos_buf=None)
    else:
      h_proj = cuda_bf16_linear(self.mtp.fc_hidden, h_in, pos_buf=None)
    return cuda_mtp_add_broadcast(e_proj, h_proj, hc_count=cfg.hc_count, pos_buf=pos_buf)

  def _mtp_qsa_forward(
    self,
    x: Tensor,
    w: QSAWeights,
    pos_buf: Tensor,
    kv_state: tuple[Tensor, ...],
    use_pb: bool = False,
    batch_meta: bool = False,
    scratch_key: object = 0,
  ) -> tuple[Tensor, tuple[Tensor, ...]]:
    assert w.qkvi_fused is not None and w.o_proj is not None
    assert w.q_norm is not None and w.k_norm is not None and w.idx_q_norm is not None and w.idx_k_norm is not None
    cfg = self.cfg
    B, T, _ = (int(d) for d in x.shape)
    assert B == 1 or batch_meta
    if len(kv_state) == 6:
      kv_k_in, kv_v_in, ring_in, blk_in, ks_in, vs_in = kv_state
    else:
      kv_k_in, kv_v_in, ring_in, blk_in = kv_state
      ks_in = vs_in = None
    pb = pos_buf if (use_pb and not batch_meta) else None

    fused_qkvi = _mxfp8_linear(x, w.qkvi_fused.w, w.qkvi_fused.s, pos_buf=pb)
    if ks_in is not None and vs_in is not None:
      q, gate, iq, kv_k_after, kv_v_after, ring_after, ks_after, vs_after = cuda_qsa_prep_and_cache_update_fused_nvfp4(
        fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
        self.rope_cos, self.rope_sin,
        kv_k_in, kv_v_in, ring_in, ks_in, vs_in,
        pos_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        batch_meta=batch_meta,
      )
    else:
      ks_after = vs_after = None
      q, gate, iq, kv_k_after, kv_v_after, ring_after = cuda_qsa_prep_and_cache_update_fused(
        fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
        self.rope_cos, self.rope_sin,
        kv_k_in, kv_v_in, ring_in,
        pos_buf,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        batch_meta=batch_meta,
      )
    blk_after = cuda_qsa_update_idx_blocks(
      ring_after, blk_in, w.idx_k_norm, self.rope_cos, self.rope_sin, pos_buf,
      T=T, compress_ratio=cfg.indexer_compress_ratio,
      idx_head_dim=cfg.indexer_head_dim, rope_dim=cfg.rope_dim, eps=cfg.rms_norm_eps,
      batch_meta=batch_meta, B_eff=B,
    )
    sel_blocks_after, sel_meta_after = cuda_qsa_indexer_topk(
      iq, blk_after, pos_buf,
      indexer_budget=cfg.indexer_budget, compress_ratio=cfg.indexer_compress_ratio,
      idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
      batch_meta=batch_meta,
      scratch=(self._qsa_dec_scratch_bufs if T <= 8 else self._qsa_pf_scratch_bufs),
      scratch_key=(("mtp", scratch_key) if T <= 8 else 0),
    )
    attn_out = cuda_qsa_flash_attn(
      q, gate, kv_k_after, kv_v_after,
      sel_blocks_after, sel_meta_after, pos_buf,
      h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
      head_dim=cfg.head_dim, compress_ratio=cfg.indexer_compress_ratio,
      block_topk=cfg.indexer_budget // cfg.indexer_compress_ratio,
      batch_meta=batch_meta,
      kv_k_scales=ks_after, kv_v_scales=vs_after,
    )
    out = _mxfp8_linear(attn_out, w.o_proj.w, w.o_proj.s, pos_buf=pb)
    kv_out = (
      (kv_k_after, kv_v_after, ring_after, blk_after, ks_after, vs_after)
      if (ks_after is not None and vs_after is not None)
      else (kv_k_after, kv_v_after, ring_after, blk_after)
    )
    return out, kv_out

  def _mtp_layer_forward(
    self,
    hyper_x: Tensor,
    pos_buf: Tensor,
    kv_state: tuple[Tensor, ...],
    use_pb: bool = False,
    next_norm_w: Tensor | None = None,
    batch_meta: bool = False,
    scratch_key: object = 0,
  ) -> tuple[Tensor, tuple[Tensor, ...], Tensor | None]:
    assert self.mtp is not None and self.mtp.layer.qsa is not None
    layer = self.mtp.layer
    pb = pos_buf if (use_pb and not batch_meta) else None
    mixed, inj_w = self._gated_residual_pre(hyper_x, layer.attn_hc, pos_buf=pb)
    assert inj_w is not None
    sub, kv_after = self._mtp_qsa_forward(
      mixed, layer.qsa, pos_buf, kv_state, use_pb=use_pb, batch_meta=batch_meta, scratch_key=scratch_key,
    )
    if pb is None:
      hyper_x, mlp_xn = self._gated_residual_inject_and_norm(hyper_x, sub, inj_w, layer.mlp_hc.hc_norm_w)
    else:
      hyper_x = self._gated_residual_inject(hyper_x, sub, inj_w, pos_buf=pb)
      mlp_xn = None
    mixed_m, inj_m = self._gated_residual_pre(hyper_x, layer.mlp_hc, pos_buf=pb, pre_normed_xn=mlp_xn)
    assert inj_m is not None
    moe_out = self._moe_forward(0, mixed_m, layer.moe, pos_buf, is_prefill_graph=(pb is not None))
    if (pb is None) and next_norm_w is not None:
      hyper_x, out_xn = self._gated_residual_inject_and_norm(hyper_x, moe_out, inj_m, next_norm_w)
    else:
      hyper_x = self._gated_residual_inject(hyper_x, moe_out, inj_m, pos_buf=pb)
      out_xn = None
    return hyper_x, kv_after, out_xn

  def _mtp_prefill_kv_body(self, nt_t: Tensor, chunk_hx: Tensor, mtp_pb: Tensor,
                           T_chunk: int, use_sl: bool) -> tuple[Tensor, ...]:
    assert self.mtp is not None and self.mtp.layer.qsa is not None and self.embed_tokens_gpu is not None
    assert self.mtp_kv_k is not None and self.mtp_kv_v is not None
    assert self.mtp_idx_k_ring is not None and self.mtp_idx_k_blk is not None
    cfg = self.cfg
    emb = cuda_embed_lookup(self.embed_tokens_gpu, nt_t, pos_buf=mtp_pb)
    mtp_hx = self._mtp_input_fuse(emb, chunk_hx.reshape(T_chunk, -1), pos_buf=mtp_pb).reshape(1, T_chunk, -1)
    mixed, _ = self._gated_residual_pre(mtp_hx, self.mtp.layer.attn_hc, pos_buf=mtp_pb)
    qsa = self.mtp.layer.qsa
    assert qsa.qkvi_fused is not None and qsa.q_norm is not None and qsa.k_norm is not None
    assert qsa.idx_q_norm is not None and qsa.idx_k_norm is not None
    fused_qkvi = _mxfp8_linear(mixed, qsa.qkvi_fused.w, qsa.qkvi_fused.s, pos_buf=mtp_pb)
    if self.kv_format == "nvfp4":
      assert self.mtp_kv_k_scales is not None and self.mtp_kv_v_scales is not None
      q, gate, iq, kv_k, kv_v, ring, k_sc, v_sc = cuda_qsa_prep_and_cache_update_fused_nvfp4(
        fused_qkvi, qsa.q_norm, qsa.k_norm, qsa.idx_q_norm,
        self.rope_cos, self.rope_sin,
        self.mtp_kv_k, self.mtp_kv_v, self.mtp_idx_k_ring,
        self.mtp_kv_k_scales, self.mtp_kv_v_scales,
        mtp_pb,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        use_slot_id=use_sl,
      )
      extra_sc: tuple[Tensor, ...] = (k_sc, v_sc)
    else:
      q, gate, iq, kv_k, kv_v, ring = cuda_qsa_prep_and_cache_update_fused(
        fused_qkvi, qsa.q_norm, qsa.k_norm, qsa.idx_q_norm,
        self.rope_cos, self.rope_sin,
        self.mtp_kv_k, self.mtp_kv_v, self.mtp_idx_k_ring,
        mtp_pb,
        h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
        idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
        eps=cfg.rms_norm_eps,
        use_slot_id=use_sl,
      )
      extra_sc = ()
    blk = cuda_qsa_update_idx_blocks(
      ring, self.mtp_idx_k_blk, qsa.idx_k_norm, self.rope_cos, self.rope_sin, mtp_pb,
      T=T_chunk, compress_ratio=cfg.indexer_compress_ratio,
      idx_head_dim=cfg.indexer_head_dim, rope_dim=cfg.rope_dim, eps=cfg.rms_norm_eps,
      use_slot_id=use_sl,
    )
    return (q, gate, iq, kv_k, kv_v, ring, blk, *extra_sc)

  def _ensure_mtp_pf_runner(self, chunk_hx: Tensor, use_sl: bool) -> _MtpPrefillRunner:
    T_chunk = int(chunk_hx.shape[1])
    hx_b = chunk_hx.uop.buffer._buf
    hx_ptr = int(hx_b.value) if hasattr(hx_b, "value") else int(hx_b)
    key = (T_chunk, bool(use_sl), hx_ptr)
    runner = self._mtp_pf_runners.get(key)
    if runner is None:
      pb_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=self.device).realize()
      nt_buf = Tensor.zeros((T_chunk,), dtype=dtypes.int32, device=self.device).realize()

      @TinyJit
      def _jit_mtp_pf() -> None:
        outs = self._mtp_prefill_kv_body(nt_buf, chunk_hx, pb_buf, T_chunk, bool(use_sl))
        Tensor.realize(*outs)

      runner = _MtpPrefillRunner(self.device, T_chunk, _jit_mtp_pf, pb_buf, nt_buf)
      self._mtp_pf_runners[key] = runner
    return runner

  def _mtp_prefill_kv(self, next_toks_pad: np.ndarray, chunk_hx: Tensor, start_pos: int, mtp_valid: int,
                      slot_id: int = 0, sync: bool = True) -> None:
    """Populate MTP 1-layer QSA KV & indexer blocks for `slot_id` during prompt prefill."""
    assert self.mtp is not None and self.mtp.layer.qsa is not None and self.embed_tokens_gpu is not None
    assert self.mtp_kv_k is not None and self.mtp_kv_v is not None
    assert self.mtp_idx_k_ring is not None and self.mtp_idx_k_blk is not None
    T_chunk = int(chunk_hx.shape[1])
    use_sl = self.batch_size > 1
    if (
      self.use_cuda_graph
      and _cuda is not None
      and _cuda_check is not None
      and self._prefill_runner is not None
      and chunk_hx is self._prefill_runner.chunk_hx_buf
      and mtp_valid > 0
    ):
      runner = self._ensure_mtp_pf_runner(chunk_hx, use_sl)
      runner.run(next_toks_pad, start_pos, mtp_valid, slot_id, sync=sync)
      return
    mtp_pb = Tensor(np.array([start_pos, mtp_valid, int(slot_id), 0], dtype=np.int32), dtype=dtypes.int32, device=self.device).realize()
    nt_t = Tensor(next_toks_pad.astype(np.int32), dtype=dtypes.int32, device=self.device).realize()
    outs = self._mtp_prefill_kv_body(nt_t, chunk_hx, mtp_pb, T_chunk, use_sl)
    Tensor.realize(*outs)
    if sync:
      self._sync_cuda_safe()

  def _moe_forward_verify(self, layer_idx: int, x: Tensor, w: MoEWeights, pos_buf: Tensor,
                          batch_meta: bool = False, prefer_bf16tc: bool = False) -> Tensor:
    assert w.sh_gu_fused is not None and w.sh_down is not None and w.router_sh_w is not None
    assert w.gate_exps is not None and w.up_exps is not None and w.down_exps is not None
    cfg = self.cfg
    B, T, D = x.shape
    M = B * T
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    x2 = x.reshape(M, D)

    m_tc_min = 9 if prefer_bf16tc else 13
    sh_mid = cuda_mxfp8_gate_up_silu(w.sh_gu_fused.w, w.sh_gu_fused.s, x2, pos_buf=None, prefer_bf16tc=prefer_bf16tc)
    sh_out = cuda_mxfp8_dense_gemm(w.sh_down.w, w.sh_down.s, sh_mid, pos_buf=None, prefer_bf16tc=prefer_bf16tc)
    if max(m_tc_min, 12) <= M <= 32 and D % 256 == 0:
      router_sh_logits = cuda_bf16_router_tc(w.router_sh_w, x2)
    elif m_tc_min <= M <= 11 and D % 256 == 0:
      router_sh_logits = cuda_bf16_router_bm4(w.router_sh_w, x2)
    else:
      router_sh_logits = cuda_bf16_linear(w.router_sh_w, x2, pos_buf=None)

    pb_sort = None if batch_meta else pos_buf
    if isinstance(w.gate_exps, MXFP8ExpertStack):
      return self._moe_forward_verify_mxfp8(
        x, w, sh_out, router_sh_logits, pos_buf,
        batch_meta=batch_meta, prefer_bf16tc=prefer_bf16tc,
      )
    if M >= m_tc_min and _supports_hw_fp4(self.device) and D % 64 == 0 and cfg.moe_intermediate_size % 64 == 0:
      tile_m = 16 if M <= 16 else (32 if M <= 32 else 64)
      if pb_sort is None and tile_m in (16, 32) and E == 256 and K == 8 and D % 256 == 0 and cfg.moe_intermediate_size % 256 == 0:
        weights_t, sp_t, tm_t, tc_t, x_bf16 = cuda_router_topk_group_sort_tiles_xbf16(
          router_sh_logits, x2, E=E, K=K, M=M, tile_m=tile_m, norm_topk=cfg.norm_topk_prob,
        )
        mid = cuda_nvfp4_moe_splitgu_bf16tc(
          w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
          w.up_exps.w, w.up_exps.s, w.up_exps.s2,
          x_bf16, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
        d = cuda_nvfp4_moe_down_bf16in(
          w.down_exps.w, w.down_exps.s, w.down_exps.s2,
          mid, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
      else:
        sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
        sp_t, tm_t, tc_t = cuda_moe_group_sort_tiles(sel_t, pb_sort, E=E, K=K, M=M, tile_m=tile_m)
        mid = cuda_nvfp4_moe_tiled_bf16tc_gu(
          w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
          w.up_exps.w, w.up_exps.s, w.up_exps.s2,
          x2, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
        d = cuda_nvfp4_moe_tiled_bf16tc_down(
          w.down_exps.w, w.down_exps.s, w.down_exps.s2,
          mid, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
    elif 2 <= M <= 32 and (pb_sort is None or not self.verify_moe_grouped) and E == 256 and K == 8:
      weights_t, act_e, act_off, sorted_a = cuda_router_topk_group_sort_compact(
        router_sh_logits, E=E, K=K, M=M, norm_topk=cfg.norm_topk_prob,
      )
      mid = cuda_nvfp4_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_compact_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    elif self.verify_moe_grouped:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, pb_sort, E=E, K=K, M=M)
      mid = cuda_nvfp4_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_compact_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    elif 2 <= M <= 32:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, None, E=E, K=K, M=M)
      mid = cuda_nvfp4_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_compact_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    else:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      mid = cuda_nvfp4_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, sel_t, x_share=K,
      )
      d = cuda_nvfp4_sep_gemv(w.down_exps.w, w.down_exps.s, w.down_exps.s2, mid, sel=sel_t, x_share=1)

    out = cuda_moe_weighted_sum_add(
      d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=None
    )
    return out.reshape(B, T, D)

  def _moe_forward_verify_mxfp8(
    self,
    x: Tensor,
    w: MoEWeights,
    sh_out: Tensor,
    router_sh_logits: Tensor,
    pos_buf: Tensor,
    batch_meta: bool = False,
    prefer_bf16tc: bool = False,
  ) -> Tensor:
    assert isinstance(w.gate_exps, MXFP8ExpertStack)
    assert isinstance(w.up_exps, MXFP8ExpertStack)
    assert isinstance(w.down_exps, MXFP8ExpertStack)
    cfg = self.cfg
    B, T, D = x.shape
    M = B * T
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    x2 = x.reshape(M, D)
    pb_sort = None if batch_meta else pos_buf

    if (
      M > 32 and _supports_sm12x_block_scaled_mma(self.device)
      and D % 64 == 0 and cfg.moe_intermediate_size % 64 == 0
    ):
      tile_m = (
        128
        if (M >= 512 and D % 128 == 0 and cfg.moe_intermediate_size % 128 == 0)
        else (32 if M <= 64 else 64)
      )
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      sp_t, tm_t, tc_t = cuda_moe_group_sort_tiles(sel_t, pb_sort, E=E, K=K, M=M, tile_m=tile_m)
      xq, xsc = cuda_quant_mxfp8(x2, pos_buf=pb_sort, rows_per_tok=1)
      if tile_m in (64, 128):
        mq, msc = cuda_mxfp8_moe_grouped_tc_gu_q(
          w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
          xq, xsc, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
      else:
        mid_rank = cuda_mxfp8_moe_grouped_tc_gu(
          w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
          xq, xsc, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
        )
        mq, msc = cuda_quant_mxfp8(mid_rank, pos_buf=pb_sort, rows_per_tok=K)
      d = cuda_mxfp8_moe_grouped_tc_down(
        w.down_exps.w, w.down_exps.s, mq, msc, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m,
      )
    elif 2 <= M <= 32 and (pb_sort is None or not self.verify_moe_grouped) and E == 256 and K == 8:
      weights_t, act_e, act_off, sorted_a = cuda_router_topk_group_sort_compact(
        router_sh_logits, E=E, K=K, M=M, norm_topk=cfg.norm_topk_prob,
      )
      mid = cuda_mxfp8_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_mxfp8_moe_compact_down(
        w.down_exps.w, w.down_exps.s, mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    elif self.verify_moe_grouped or 2 <= M <= 32:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(
        sel_t, (pb_sort if self.verify_moe_grouped else None), E=E, K=K, M=M,
      )
      mid = cuda_mxfp8_moe_compact_gu_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
        x2, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_mxfp8_moe_compact_down(
        w.down_exps.w, w.down_exps.s, mid, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
    else:
      sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=None)
      mid = cuda_mxfp8_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s, x2, sel_t, x_share=K,
      )
      out = cuda_mxfp8_moe_down_wsum_t1(
        w.down_exps.w, w.down_exps.s, mid, sel_t, weights_t, sh_out, router_sh_logits, sh_gate_off=E,
      )
      return out.reshape(B, T, D)

    out = cuda_moe_weighted_sum_add(
      d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=None,
    )
    return out.reshape(B, T, D)

  def _ple_forward_verify_batch(
    self,
    layer_idx: int,
    hyper_x: Tensor,
    ple_w: PLEWeights,
    ple_raw_u8: Tensor,
    meta_buf: Tensor,
    tree_meta_buf: Tensor | None = None,
  ) -> tuple[Tensor, Tensor]:
    cfg = self.cfg
    B, T, _ = hyper_x.shape
    rpt = max(1, self.num_ple_heads)
    if self.ple_fmt == "mxfp8":
      emb = cuda_mxfp8_ple_decode(ple_raw_u8, pos_buf=None, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "bf16":
      emb = cuda_bf16_ple_decode(ple_raw_u8, pos_buf=None, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "nvfp4":
      assert self.ple_scale2_t is not None
      emb = cuda_nvfp4_ple_decode(ple_raw_u8, self.ple_scale2_t, pos_buf=None, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    else:
      raise ValueError(f"Unsupported PLE fmt: {self.ple_fmt}")
    emb = emb.reshape(B, T, cfg.ple_embed_dim)
    k = cuda_grouped_rmsnorm(
      cuda_bf16_linear(ple_w.key_proj, emb, pos_buf=None), ple_w.norm_key, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps,
      pos_buf=None,
    )
    v = cuda_bf16_linear(ple_w.value_proj, emb, pos_buf=None)
    q = cuda_grouped_rmsnorm(hyper_x, ple_w.norm_query, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=None)
    gated, conv_in = cuda_ple_gate_and_norm(k, v, q, ple_w.norm_conv, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps, pos_buf=None)
    if tree_meta_buf is not None:
      conv_out, ple_st_after = cuda_causal_conv1d_silu_ring_verify_tree(
        conv_in, ple_w.conv1d, self.ple_conv_states[layer_idx], self._tree_ple_conv_bufs[layer_idx],
        meta_buf, tree_meta_buf, max_batch=self.batch_size, dilation=cfg.ngram_size,
      )
    else:
      conv_out, ple_st_after = cuda_causal_conv1d_silu_ring_verify_batch(
        conv_in, ple_w.conv1d, self.ple_conv_states[layer_idx], meta_buf,
        max_batch=self.batch_size, dilation=cfg.ngram_size,
      )
    return cuda_add3(hyper_x, gated, conv_out, pos_buf=None), ple_st_after

  def _gdn_forward_verify_batch(
    self,
    layer_idx: int,
    x: Tensor,
    w: GDNWeights,
    meta_buf: Tensor,
    use_ro_gdn: bool = False,
    gdn_prev_meta_buf: Tensor | None = None,
    tree_meta_buf: Tensor | None = None,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    assert w.in_proj_fused is not None and w.out_proj is not None
    assert w.conv1d is not None and w.neg_exp_a is not None and w.dt_bias is not None and w.norm_w is not None
    cfg = self.cfg
    conv_dim = cfg.linear_num_key_heads * 256 + cfg.linear_num_value_heads * 128
    v_dim = cfg.linear_num_value_heads * 128
    h_v = cfg.linear_num_value_heads
    total_dim = conv_dim + v_dim + 2 * h_v

    fused = _mxfp8_linear(x, w.in_proj_fused.w, w.in_proj_fused.s, pos_buf=None, prefer_bf16tc=use_ro_gdn)
    rec_base_after: Tensor | None = None
    if tree_meta_buf is not None:
      assert use_ro_gdn and gdn_prev_meta_buf is not None
      conv_out, conv_st_after = cuda_causal_conv1d_silu_ring_verify_tree(
        fused, w.conv1d, self.gdn_conv_states[layer_idx], self._tree_gdn_conv_bufs[layer_idx],
        meta_buf, tree_meta_buf, max_batch=self.batch_size, dilation=1, x_stride=total_dim,
      )
      core, rec_st_after, rec_base_after = cuda_gdn_recurrence_verify_ro_fused_tree(
        conv_out, fused, fused, w.neg_exp_a, w.dt_bias,
        self.gdn_rec_states[layer_idx], self._gdn_step_caches[layer_idx], meta_buf, gdn_prev_meta_buf, tree_meta_buf,
        h_k=cfg.linear_num_key_heads, h_v=h_v,
        ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
      )
    else:
      conv_out, conv_st_after = cuda_causal_conv1d_silu_ring_verify_batch(
        fused, w.conv1d, self.gdn_conv_states[layer_idx], meta_buf,
        max_batch=self.batch_size, dilation=1, x_stride=total_dim,
      )
      if use_ro_gdn and gdn_prev_meta_buf is not None:
        core, rec_st_after, rec_base_after = cuda_gdn_recurrence_verify_ro_fused(
          conv_out, fused, fused, w.neg_exp_a, w.dt_bias,
          self.gdn_rec_states[layer_idx], self._gdn_step_caches[layer_idx], meta_buf, gdn_prev_meta_buf,
          h_k=cfg.linear_num_key_heads, h_v=h_v,
          ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
        )
      elif use_ro_gdn:
        core, rec_st_after = cuda_gdn_recurrence_verify_ro(
          conv_out, fused, fused, w.neg_exp_a, w.dt_bias,
          self.gdn_rec_states[layer_idx], self._gdn_step_caches[layer_idx], meta_buf,
          h_k=cfg.linear_num_key_heads, h_v=h_v,
          ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
        )
      else:
        core, rec_st_after = cuda_gdn_recurrence_verify_batch(
          conv_out, fused, fused, w.neg_exp_a, w.dt_bias, self.gdn_rec_states[layer_idx], meta_buf,
          max_batch=self.batch_size, h_k=cfg.linear_num_key_heads, h_v=h_v,
          ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
        )
    gated = cuda_rmsnorm_gated_sigmoid(
      core, fused, w.norm_w, eps=cfg.rms_norm_eps, z_stride=total_dim, z_offset=conv_dim, pos_buf=None,
    )
    return _mxfp8_linear(gated, w.out_proj.w, w.out_proj.s, pos_buf=None, prefer_bf16tc=use_ro_gdn), conv_st_after, rec_st_after, rec_base_after

  def _run_layers_verify_batch(
    self,
    cand_toks_buf: Tensor | None,
    ple_raw_buf: Tensor | None,
    meta_buf: Tensor,
    start_layer: int,
    end_layer: int,
    init_hx: Tensor | None = None,
    final_hc_norm_w: Tensor | None = None,
    taps_bf16_buf: Tensor | None = None,
    tap_layer_map: dict[int, int] | None = None,
    t_v_override: int | None = None,
    use_ro_gdn: bool = False,
    gdn_prev_meta_buf: Tensor | None = None,
    tree_meta_buf: Tensor | None = None,
  ) -> tuple[Tensor, list[Tensor], Tensor | None]:
    cfg = self.cfg
    extra_realize: list[Tensor] = []
    if init_hx is not None:
      hyper_x = init_hx
    else:
      assert cand_toks_buf is not None and self.embed_tokens_gpu is not None
      B = int(cand_toks_buf.shape[0])
      t_v_cur = int(cand_toks_buf.shape[1]) if t_v_override is None else int(t_v_override)
      emb = cuda_embed_lookup(self.embed_tokens_gpu, cand_toks_buf.reshape(B * t_v_cur)).reshape(
        B, t_v_cur, cfg.hidden_size
      )
      hyper_x = cuda_expand_hyper_x(emb, hc_count=cfg.hc_count, pos_buf=None)
    M_vb = int(hyper_x.shape[0]) * int(hyper_x.shape[1])
    I_hc = cfg.hc_count * cfg.hidden_size
    use_bf16_xn = bool(17 <= M_vb <= 32 and I_hc % 64 == 0 and cfg.hc_lowrank % 64 == 0)
    cur_xn: Tensor | None = None
    wrote_taps = False
    for i in range(start_layer, end_layer):
      layer = self.layers[i]
      if layer.ple is not None:
        assert ple_raw_buf is not None
        hyper_x, ple_st_after = self._ple_forward_verify_batch(
          i, hyper_x, layer.ple, ple_raw_buf, meta_buf, tree_meta_buf=tree_meta_buf,
        )
        extra_realize.append(ple_st_after)
        cur_xn = None
      mixed, inj_w = self._gated_residual_pre(
        hyper_x, layer.attn_hc, pos_buf=None, pre_normed_xn=cur_xn,
        pre_normed_is_bf16=(cur_xn is not None and cur_xn.dtype == dtypes.uint16),
      )
      assert inj_w is not None
      if taps_bf16_buf is not None and tap_layer_map is not None and i in tap_layer_map:
        taps_bf16_buf = cuda_write_tap_slice_bf16(taps_bf16_buf, mixed, tap_layer_map[i], pos_buf=None)
        wrote_taps = True
      if layer.layer_type == "linear_attention":
        assert layer.gdn is not None
        sub, conv_a, rec_a, rec_b = self._gdn_forward_verify_batch(
          i, mixed, layer.gdn, meta_buf, use_ro_gdn=use_ro_gdn,
          gdn_prev_meta_buf=gdn_prev_meta_buf, tree_meta_buf=tree_meta_buf,
        )
        extra_realize.extend((conv_a, rec_a))
        if rec_b is not None:
          extra_realize.append(rec_b)
      else:
        assert layer.qsa is not None
        sub = self._qsa_forward(
          i, mixed, layer.qsa, meta_buf, is_prefill_graph=False, batch_meta=True, tree_meta_buf=tree_meta_buf,
          prefer_bf16tc=use_ro_gdn,
        )
      hyper_x, mlp_xn = self._gated_residual_inject_and_norm(hyper_x, sub, inj_w, layer.mlp_hc.hc_norm_w, out_bf16=use_bf16_xn)

      mixed_m, inj_m = self._gated_residual_pre(
        hyper_x, layer.mlp_hc, pos_buf=None, pre_normed_xn=mlp_xn,
        pre_normed_is_bf16=(mlp_xn is not None and mlp_xn.dtype == dtypes.uint16),
      )
      assert inj_m is not None
      moe_out = self._moe_forward_verify(i, mixed_m, layer.moe, meta_buf, batch_meta=True, prefer_bf16tc=use_ro_gdn)
      if i + 1 < end_layer:
        next_norm_w = None if (self.layers[i + 1].ple is not None) else self.layers[i + 1].attn_hc.hc_norm_w
      else:
        next_norm_w = final_hc_norm_w
      if next_norm_w is not None:
        hyper_x, cur_xn = self._gated_residual_inject_and_norm(hyper_x, moe_out, inj_m, next_norm_w, out_bf16=use_bf16_xn)
      else:
        hyper_x = self._gated_residual_inject(hyper_x, moe_out, inj_m, pos_buf=None)
        cur_xn = None
    if wrote_taps and taps_bf16_buf is not None:
      extra_realize.append(taps_bf16_buf)
    return hyper_x, extra_realize, cur_xn

  def _batch_mtp_draft_body(
    self,
    v_hyper_x_buf: Tensor,
    mtp_in_toks_buf: Tensor,
    cand_toks_buf: Tensor,
    mtp_sync_meta_buf: Tensor,
    *mtp_step_meta_bufs: Tensor,
  ) -> None:
    assert self.mtp is not None and self.embed_tokens_gpu is not None
    assert self.mtp_kv_k is not None and self.mtp_kv_v is not None
    assert self.mtp_idx_k_ring is not None and self.mtp_idx_k_blk is not None
    cfg = self.cfg
    B = int(v_hyper_x_buf.shape[0])
    T_v = self.t_v
    BT = B * T_v
    if self.kv_format == "nvfp4":
      assert self.mtp_kv_k_scales is not None and self.mtp_kv_v_scales is not None
      mtp_kv: tuple[Tensor, ...] = (
        self.mtp_kv_k, self.mtp_kv_v, self.mtp_idx_k_ring, self.mtp_idx_k_blk,
        self.mtp_kv_k_scales, self.mtp_kv_v_scales,
      )
    else:
      mtp_kv = (self.mtp_kv_k, self.mtp_kv_v, self.mtp_idx_k_ring, self.mtp_idx_k_blk)

    emb0 = cuda_embed_lookup(self.embed_tokens_gpu, mtp_in_toks_buf.reshape(BT), pos_buf=None)
    mtp_in0 = self._mtp_input_fuse(emb0, v_hyper_x_buf.reshape(BT, -1), pos_buf=None).reshape(B, T_v, -1)
    mtp_hx0, mtp_kv, _ = self._mtp_layer_forward(mtp_in0, mtp_sync_meta_buf, mtp_kv, use_pb=False, batch_meta=True)
    cur_hx = cuda_gather_last_valid_row_batch(mtp_hx0, mtp_sync_meta_buf)
    cand_after = cuda_write_tok_from_last_valid_batch(cand_toks_buf, mtp_in_toks_buf, mtp_sync_meta_buf, dst_col=0)

    sample_h0, _ = self._gated_residual_pre(cur_hx.reshape(B, 1, -1), self.mtp.final_hc, pos_buf=None)
    d_logits0 = self._draft_lm_head(sample_h0.reshape(B, cfg.hidden_size))
    d_tok = cuda_argmax_batch_f32(d_logits0, Tensor.empty((B,), dtype=dtypes.int32, device=self.device))
    cand_after = cuda_write_tok_col_batch(cand_after, d_tok, 1)

    for idx_k, step_meta in enumerate(mtp_step_meta_bufs):
      emb_k = cuda_embed_lookup(self.embed_tokens_gpu, d_tok, pos_buf=None)
      mtp_in_k = self._mtp_input_fuse(emb_k, cur_hx, pos_buf=None).reshape(B, 1, -1)
      cur_hx_3d, mtp_kv, cur_final_xn = self._mtp_layer_forward(
        mtp_in_k, step_meta, mtp_kv, use_pb=False, next_norm_w=self.mtp.final_hc.hc_norm_w, batch_meta=True,
        scratch_key=idx_k + 1,
      )
      cur_hx = cur_hx_3d.reshape(B, -1)
      sample_hk, _ = self._gated_residual_pre(cur_hx_3d, self.mtp.final_hc, pos_buf=None, pre_normed_xn=cur_final_xn)
      d_logits_k = self._draft_lm_head(sample_hk.reshape(B, cfg.hidden_size))
      d_tok = cuda_argmax_batch_f32(d_logits_k, Tensor.empty((B,), dtype=dtypes.int32, device=self.device))
      cand_after = cuda_write_tok_col_batch(cand_after, d_tok, idx_k + 2)

    Tensor.realize(cand_after, *mtp_kv)

  def _batch_mtp_verify_pre_body(self, cand_toks_buf: Tensor, verify_meta_buf: Tensor, mid_hx_buf: Tensor) -> None:
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    hyper_x, extra, _ = self._run_layers_verify_batch(
      cand_toks_buf, None, verify_meta_buf, start_layer=0, end_layer=split_idx,
    )
    mid_after = mid_hx_buf.assign(hyper_x)
    Tensor.realize(mid_after, *extra)

  def _batch_mtp_verify_post_body(
    self,
    mid_hx_buf: Tensor,
    ple_raw_buf: Tensor,
    verify_meta_buf: Tensor,
    v_hyper_x_buf: Tensor,
    v_topv_buf: Tensor,
    v_topi_buf: Tensor,
    v_logits_buf: Tensor,
  ) -> None:
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    B = int(mid_hx_buf.shape[0])
    BT = B * self.t_v
    hyper_x, extra, final_xn = self._run_layers_verify_batch(
      None, ple_raw_buf, verify_meta_buf, start_layer=split_idx, end_layer=len(self.layers),
      init_hx=mid_hx_buf, final_hc_norm_w=self.final_hc.hc_norm_w,
    )
    vhx_after = v_hyper_x_buf.assign(hyper_x)
    final_hidden, _ = self._gated_residual_pre(
      hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
      pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
    )
    logits = self._lm_head(final_hidden.reshape(BT, self.cfg.hidden_size), out_buf=v_logits_buf)
    tv_after, ti_after = cuda_topk_batch_f32(logits, v_topv_buf, v_topi_buf, k_out=int(v_topi_buf.shape[1]))
    Tensor.realize(vhx_after, tv_after, ti_after, logits, *extra)

  def _batch_mtp_verify_post_body_res(
    self, mid_hx_buf: Tensor, cand_toks_buf: Tensor, ple_prev_buf: Tensor, verify_meta_buf: Tensor,
    v_hyper_x_buf: Tensor, v_topv_buf: Tensor, v_topi_buf: Tensor, v_logits_buf: Tensor,
  ) -> None:
    ple_raw = self._gather_ple_resident_t(cand_toks_buf, ple_prev_buf)
    self._batch_mtp_verify_post_body(mid_hx_buf, ple_raw, verify_meta_buf, v_hyper_x_buf, v_topv_buf, v_topi_buf, v_logits_buf)

  def _dflash2_verify_pre_body(
    self, cand_toks_buf: Tensor, verify_meta_buf: Tensor, gdn_prev_meta_buf: Tensor, mid_hx_buf: Tensor,
  ) -> None:
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    assert self.dflash2 is not None and all(cl >= split_idx for cl in self.dflash2.tap_capture_layers)
    t_v_cur = int(cand_toks_buf.shape[1])
    hyper_x, extra, _ = self._run_layers_verify_batch(
      cand_toks_buf, None, verify_meta_buf, start_layer=0, end_layer=split_idx,
      t_v_override=t_v_cur, use_ro_gdn=True, gdn_prev_meta_buf=gdn_prev_meta_buf,
    )
    mid_after = mid_hx_buf.assign(hyper_x)
    Tensor.realize(mid_after, *extra)

  def _dflash2_verify_post_body(
    self,
    mid_hx_buf: Tensor,
    ple_raw_buf: Tensor,
    verify_meta_buf: Tensor,
    gdn_prev_meta_buf: Tensor,
    v_taps_bf16_buf: Tensor,
    v_topv_buf: Tensor,
    v_topi_buf: Tensor,
    v_logits_buf: Tensor,
  ) -> None:
    assert self.dflash2 is not None
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    B = int(mid_hx_buf.shape[0])
    t_v_cur = int(mid_hx_buf.shape[1])
    BT = B * t_v_cur
    hyper_x, extra, final_xn = self._run_layers_verify_batch(
      None, ple_raw_buf, verify_meta_buf, start_layer=split_idx, end_layer=len(self.layers),
      init_hx=mid_hx_buf, final_hc_norm_w=self.final_hc.hc_norm_w,
      taps_bf16_buf=v_taps_bf16_buf, tap_layer_map=self.dflash2.tap_layer_map,
      t_v_override=t_v_cur, use_ro_gdn=True, gdn_prev_meta_buf=gdn_prev_meta_buf,
    )
    final_hidden, _ = self._gated_residual_pre(
      hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
      pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
    )
    logits = self._lm_head(final_hidden.reshape(BT, self.cfg.hidden_size), out_buf=v_logits_buf)
    tv_after, ti_after = cuda_topk_batch_f32(logits, v_topv_buf, v_topi_buf, k_out=int(v_topi_buf.shape[1]))
    Tensor.realize(tv_after, ti_after, logits, *extra)

  def _dflash2_verify_post_body_res(
    self,
    mid_hx_buf: Tensor,
    cand_toks_buf: Tensor,
    ple_prev_buf: Tensor,
    verify_meta_buf: Tensor,
    gdn_prev_meta_buf: Tensor,
    v_taps_bf16_buf: Tensor,
    v_topv_buf: Tensor,
    v_topi_buf: Tensor,
    v_logits_buf: Tensor,
  ) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(cand_toks_buf, ple_prev_buf)
    self._dflash2_verify_post_body(
      mid_hx_buf, ple_raw_u8, verify_meta_buf, gdn_prev_meta_buf,
      v_taps_bf16_buf, v_topv_buf, v_topi_buf, v_logits_buf,
    )

  def _dflash2_tree_verify_pre_body(
    self,
    cand_toks_buf: Tensor,
    verify_meta_buf: Tensor,
    gdn_prev_meta_buf: Tensor,
    tree_meta_buf: Tensor,
    mid_hx_buf: Tensor,
  ) -> None:
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    assert self.dflash2 is not None and all(cl >= split_idx for cl in self.dflash2.tap_capture_layers)
    t_v_cur = int(cand_toks_buf.shape[1])
    hyper_x, extra, _ = self._run_layers_verify_batch(
      cand_toks_buf, None, verify_meta_buf, start_layer=0, end_layer=split_idx,
      t_v_override=t_v_cur, use_ro_gdn=True, gdn_prev_meta_buf=gdn_prev_meta_buf,
      tree_meta_buf=tree_meta_buf,
    )
    mid_after = mid_hx_buf.assign(hyper_x)
    Tensor.realize(mid_after, *extra)

  def _dflash2_tree_verify_post_body(
    self,
    mid_hx_buf: Tensor,
    ple_raw_buf: Tensor,
    verify_meta_buf: Tensor,
    gdn_prev_meta_buf: Tensor,
    tree_meta_buf: Tensor,
    v_taps_bf16_buf: Tensor,
    v_topv_buf: Tensor,
    v_topi_buf: Tensor,
    v_logits_buf: Tensor,
  ) -> None:
    assert self.dflash2 is not None
    split_idx = self._ple_split_idx if self._ple_split_idx is not None else 1
    B = int(mid_hx_buf.shape[0])
    t_v_cur = int(mid_hx_buf.shape[1])
    BT = B * t_v_cur
    hyper_x, extra, final_xn = self._run_layers_verify_batch(
      None, ple_raw_buf, verify_meta_buf, start_layer=split_idx, end_layer=len(self.layers),
      init_hx=mid_hx_buf, final_hc_norm_w=self.final_hc.hc_norm_w,
      taps_bf16_buf=v_taps_bf16_buf, tap_layer_map=self.dflash2.tap_layer_map,
      t_v_override=t_v_cur, use_ro_gdn=True, gdn_prev_meta_buf=gdn_prev_meta_buf,
      tree_meta_buf=tree_meta_buf,
    )
    final_hidden, _ = self._gated_residual_pre(
      hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
      pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
    )
    logits = self._lm_head(final_hidden.reshape(BT, self.cfg.hidden_size), out_buf=v_logits_buf)
    tv_after, ti_after = cuda_topk_batch_f32(logits, v_topv_buf, v_topi_buf, k_out=int(v_topi_buf.shape[1]))
    Tensor.realize(tv_after, ti_after, logits, *extra)

  def _dflash2_tree_verify_post_body_res(
    self,
    mid_hx_buf: Tensor,
    cand_toks_buf: Tensor,
    ple_prev_buf: Tensor,
    verify_meta_buf: Tensor,
    gdn_prev_meta_buf: Tensor,
    tree_meta_buf: Tensor,
    v_taps_bf16_buf: Tensor,
    v_topv_buf: Tensor,
    v_topi_buf: Tensor,
    v_logits_buf: Tensor,
  ) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(cand_toks_buf, ple_prev_buf, tree_meta_buf=tree_meta_buf)
    self._dflash2_tree_verify_post_body(
      mid_hx_buf, ple_raw_u8, verify_meta_buf, gdn_prev_meta_buf, tree_meta_buf,
      v_taps_bf16_buf, v_topv_buf, v_topi_buf, v_logits_buf,
    )

  def _run_layers_static_fused(
    self,
    emb_buf: Tensor | None,
    ple_raw_buf: Tensor | None,
    pos_buf: Tensor,
    is_prefill_graph: bool,
    start_layer: int = 0,
    end_layer: int | None = None,
    init_hx: Tensor | None = None,
    final_hc_norm_w: Tensor | None = None,
    per_slot_pos: bool = False,
    batch_meta: bool = False,
    taps_bf16_buf: Tensor | None = None,
    tap_layer_map: dict[int, int] | None = None,
  ) -> tuple[Tensor, Tensor | None]:
    cfg = self.cfg
    pb = pos_buf if is_prefill_graph else None
    if init_hx is not None:
      hyper_x = init_hx
    else:
      assert emb_buf is not None
      hyper_x = cuda_expand_hyper_x(emb_buf, hc_count=cfg.hc_count, pos_buf=pb)
    stop = len(self.layers) if end_layer is None else int(end_layer)
    M_cur = int(hyper_x.shape[0]) * int(hyper_x.shape[1])
    I_hc = cfg.hc_count * cfg.hidden_size
    use_pf_inj_norm_bf16 = (is_prefill_graph and M_cur >= 128 and I_hc % 64 == 0 and cfg.hc_lowrank % 64 == 0)
    cur_xn: Tensor | None = None
    cur_xn_bf16 = False
    for i in range(start_layer, stop):
      layer = self.layers[i]
      if layer.ple is not None:
        assert ple_raw_buf is not None
        hyper_x = self._ple_forward(
          i, hyper_x, layer.ple, ple_raw_buf, pos_buf, use_pb=is_prefill_graph,
          per_slot_pos=per_slot_pos, batch_meta=batch_meta,
        )
        cur_xn = None
        cur_xn_bf16 = False
        if is_prefill_graph:
          hyper_x = hyper_x.realize()

      mixed, inj_w = self._gated_residual_pre(
        hyper_x, layer.attn_hc, pos_buf=pb, pre_normed_xn=cur_xn, pre_normed_is_bf16=cur_xn_bf16,
      )
      assert inj_w is not None
      if taps_bf16_buf is not None and tap_layer_map is not None and i in tap_layer_map:
        taps_bf16_buf = cuda_write_tap_slice_bf16(taps_bf16_buf, mixed, tap_layer_map[i], pos_buf=pb).realize()
      if layer.layer_type == "linear_attention":
        assert layer.gdn is not None
        sub = self._gdn_forward(
          i, mixed, layer.gdn, pos_buf, use_pb=is_prefill_graph,
          per_slot_pos=per_slot_pos, batch_meta=batch_meta,
        )
      else:
        assert layer.qsa is not None
        sub = self._qsa_forward(
          i, mixed, layer.qsa, pos_buf, is_prefill_graph=is_prefill_graph,
          per_slot_pos=per_slot_pos, batch_meta=batch_meta,
        )
      if not is_prefill_graph:
        hyper_x, mlp_xn = self._gated_residual_inject_and_norm(hyper_x, sub, inj_w, layer.mlp_hc.hc_norm_w)
        mlp_xn_bf16 = False
      elif use_pf_inj_norm_bf16:
        hyper_x, mlp_xn = self._gated_residual_inject_and_norm(
          hyper_x, sub, inj_w, layer.mlp_hc.hc_norm_w, out_bf16=True, pos_buf=pb,
        )
        Tensor.realize(hyper_x, mlp_xn)
        mlp_xn_bf16 = True
      else:
        hyper_x = self._gated_residual_inject(hyper_x, sub, inj_w, pos_buf=pb).realize()
        mlp_xn = None
        mlp_xn_bf16 = False

      mixed_m, inj_m = self._gated_residual_pre(
        hyper_x, layer.mlp_hc, pos_buf=pb, pre_normed_xn=mlp_xn, pre_normed_is_bf16=mlp_xn_bf16,
      )
      assert inj_m is not None
      moe_out = self._moe_forward(i, mixed_m, layer.moe, pos_buf, is_prefill_graph=is_prefill_graph)
      if not is_prefill_graph:
        if i + 1 < stop:
          next_norm_w = None if (self.layers[i + 1].ple is not None) else self.layers[i + 1].attn_hc.hc_norm_w
        else:
          next_norm_w = final_hc_norm_w
      elif use_pf_inj_norm_bf16 and (i + 1 < stop) and (self.layers[i + 1].ple is None):
        next_norm_w = self.layers[i + 1].attn_hc.hc_norm_w
      else:
        next_norm_w = None
      if next_norm_w is not None:
        hyper_x, cur_xn = self._gated_residual_inject_and_norm(
          hyper_x, moe_out, inj_m, next_norm_w, out_bf16=use_pf_inj_norm_bf16, pos_buf=pb,
        )
        cur_xn_bf16 = use_pf_inj_norm_bf16
        if is_prefill_graph:
          Tensor.realize(hyper_x, cur_xn)
      else:
        hyper_x = self._gated_residual_inject(hyper_x, moe_out, inj_m, pos_buf=pb)
        cur_xn = None
        cur_xn_bf16 = False
        if is_prefill_graph:
          hyper_x = hyper_x.realize()
    return hyper_x, cur_xn

  def _run_layers_static(self, emb_buf: Tensor | None, ple_raw_buf: Tensor | None, pos_buf: Tensor,
                         is_prefill_graph: bool, start_layer: int = 0, end_layer: int | None = None,
                         init_hx: Tensor | None = None, per_slot_pos: bool = False,
                         batch_meta: bool = False, taps_bf16_buf: Tensor | None = None,
                         tap_layer_map: dict[int, int] | None = None) -> Tensor:
    hyper_x, _ = self._run_layers_static_fused(
      emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=is_prefill_graph,
      start_layer=start_layer, end_layer=end_layer, init_hx=init_hx,
      per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      taps_bf16_buf=taps_bf16_buf, tap_layer_map=tap_layer_map,
    )
    return hyper_x

  def _decode_graph_body(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                         logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    hyper_x, final_xn = self._run_layers_static_fused(
      emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=False, final_hc_norm_w=self.final_hc.hc_norm_w,
    )
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
    logits = self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size))
    tv_after, ti_after = cuda_topk_batch_f32(logits, top_vals_buf, top_idx_buf, k_out=int(top_idx_buf.shape[1]))
    logits_after = logits_buf.assign(logits)
    Tensor.realize(tv_after, ti_after, logits_after)

  def _decode_res_graph_body(self, emb_buf: Tensor, tok_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                             logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(tok_buf, ple_prev_buf)
    self._decode_graph_body(emb_buf, ple_raw_u8, pos_buf, logits_buf, top_vals_buf, top_idx_buf)

  def _decode_pre_body(self, emb_buf: Tensor, pos_buf: Tensor, mid_hx_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    hyper_x = self._run_layers_static(
      emb_buf, None, pos_buf, is_prefill_graph=False, start_layer=0, end_layer=self._ple_split_idx
    )
    mid_hx_buf.assign(hyper_x).realize()

  def _decode_post_body(self, mid_hx_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                        logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    hyper_x, final_xn = self._run_layers_static_fused(
      None, ple_raw_buf, pos_buf, is_prefill_graph=False,
      start_layer=self._ple_split_idx, end_layer=len(self.layers),
      init_hx=mid_hx_buf, final_hc_norm_w=self.final_hc.hc_norm_w,
    )
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
    logits = self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size))
    tv_after, ti_after = cuda_topk_batch_f32(logits, top_vals_buf, top_idx_buf, k_out=int(top_idx_buf.shape[1]))
    logits_after = logits_buf.assign(logits)
    Tensor.realize(tv_after, ti_after, logits_after)

  def _compact_decode_graph_body(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                                 logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    B = int(emb_buf.shape[0])
    hyper_x, final_xn = self._run_layers_static_fused(
      emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=False,
      final_hc_norm_w=self.final_hc.hc_norm_w, batch_meta=True,
    )
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
    logits = self._lm_head(final_hidden.reshape(B, self.cfg.hidden_size))
    tv_after, ti_after = cuda_topk_batch_f32(logits, top_vals_buf, top_idx_buf, k_out=int(top_idx_buf.shape[1]))
    logits_after = logits_buf.assign(logits)
    Tensor.realize(tv_after, ti_after, logits_after)

  def _compact_decode_res_graph_body(self, emb_buf: Tensor, toks_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                                     logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(toks_buf, ple_prev_buf)
    self._compact_decode_graph_body(emb_buf, ple_raw_u8, pos_buf, logits_buf, top_vals_buf, top_idx_buf)

  def _compact_decode_pre_body(self, emb_buf: Tensor, pos_buf: Tensor, mid_hx_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    hyper_x = self._run_layers_static(
      emb_buf, None, pos_buf, is_prefill_graph=False,
      start_layer=0, end_layer=self._ple_split_idx, batch_meta=True,
    )
    mid_hx_buf.assign(hyper_x).realize()

  def _compact_decode_post_body(self, mid_hx_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                                logits_buf: Tensor, top_vals_buf: Tensor, top_idx_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    B = int(mid_hx_buf.shape[0])
    hyper_x, final_xn = self._run_layers_static_fused(
      None, ple_raw_buf, pos_buf, is_prefill_graph=False,
      start_layer=self._ple_split_idx, end_layer=len(self.layers),
      init_hx=mid_hx_buf, final_hc_norm_w=self.final_hc.hc_norm_w, batch_meta=True,
    )
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
    logits = self._lm_head(final_hidden.reshape(B, self.cfg.hidden_size))
    tv_after, ti_after = cuda_topk_batch_f32(logits, top_vals_buf, top_idx_buf, k_out=int(top_idx_buf.shape[1]))
    logits_after = logits_buf.assign(logits)
    Tensor.realize(tv_after, ti_after, logits_after)

  def _prefill_graph_body(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                          last_hx_buf: Tensor) -> None:
    hyper_x = self._run_layers_static(emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=True)
    last_after = cuda_gather_last_row(hyper_x, pos_buf, last_hx_buf)
    last_after.realize()

  def _prefill_graph_body_mtp(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                              last_hx_buf: Tensor, chunk_hx_buf: Tensor) -> None:
    hyper_x = self._run_layers_static(emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=True)
    last_after = cuda_gather_last_row(hyper_x, pos_buf, last_hx_buf)
    chunk_after = chunk_hx_buf.assign(hyper_x)
    Tensor.realize(last_after, chunk_after)

  def _prefill_graph_body_dflash2(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                                  last_hx_buf: Tensor, chunk_taps_bf16_buf: Tensor) -> None:
    assert self.dflash2 is not None
    hyper_x = self._run_layers_static(
      emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=True,
      taps_bf16_buf=chunk_taps_bf16_buf, tap_layer_map=self.dflash2.tap_layer_map,
    )
    last_after = cuda_gather_last_row(hyper_x, pos_buf, last_hx_buf)
    last_after.realize()

  def _prefill_graph_body_mtp_dflash2(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                                      last_hx_buf: Tensor, chunk_hx_buf: Tensor,
                                      chunk_taps_bf16_buf: Tensor) -> None:
    assert self.dflash2 is not None
    hyper_x = self._run_layers_static(
      emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=True,
      taps_bf16_buf=chunk_taps_bf16_buf, tap_layer_map=self.dflash2.tap_layer_map,
    )
    last_after = cuda_gather_last_row(hyper_x, pos_buf, last_hx_buf)
    chunk_after = chunk_hx_buf.assign(hyper_x)
    Tensor.realize(last_after, chunk_after)

  def _prefill_res_graph_body(self, emb_buf: Tensor, toks_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                              last_hx_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(toks_buf, ple_prev_buf, pos_buf=pos_buf)
    self._prefill_graph_body(emb_buf, ple_raw_u8, pos_buf, last_hx_buf)

  def _prefill_res_graph_body_mtp(self, emb_buf: Tensor, toks_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                                  last_hx_buf: Tensor, chunk_hx_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(toks_buf, ple_prev_buf, pos_buf=pos_buf)
    self._prefill_graph_body_mtp(emb_buf, ple_raw_u8, pos_buf, last_hx_buf, chunk_hx_buf)

  def _prefill_res_graph_body_dflash2(self, emb_buf: Tensor, toks_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                                      last_hx_buf: Tensor, chunk_taps_bf16_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(toks_buf, ple_prev_buf, pos_buf=pos_buf)
    self._prefill_graph_body_dflash2(emb_buf, ple_raw_u8, pos_buf, last_hx_buf, chunk_taps_bf16_buf)

  def _prefill_res_graph_body_mtp_dflash2(self, emb_buf: Tensor, toks_buf: Tensor, ple_prev_buf: Tensor, pos_buf: Tensor,
                                          last_hx_buf: Tensor, chunk_hx_buf: Tensor,
                                          chunk_taps_bf16_buf: Tensor) -> None:
    ple_raw_u8 = self._gather_ple_resident_t(toks_buf, ple_prev_buf, pos_buf=pos_buf)
    self._prefill_graph_body_mtp_dflash2(emb_buf, ple_raw_u8, pos_buf, last_hx_buf, chunk_hx_buf, chunk_taps_bf16_buf)

  def _head_body(self, last_hx: Tensor) -> Tensor:
    final_hidden, _ = self._gated_residual_pre(last_hx, self.final_hc, pos_buf=None)
    return self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size)).realize()

  def _ensure_decode_runner(self) -> Qwen4DecodeGraphRunner:
    if self._decode_runner is None:
      self._decode_runner = Qwen4DecodeGraphRunner(
        self.device, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, num_ple_heads=self.num_ple_heads,
        ple_row_bytes=self.ple_row_bytes,
        ple_n_prev=(self._ple_n_prev if self.ple_resident_gpu else 0),
      )
    if self.ple_resident_gpu:
      if self._decode_jit is None:
        self._decode_jit = TinyJit(self._decode_res_graph_body)
    elif self._ple_split_idx is not None:
      if self._decode_jit_pre is None:
        self._decode_jit_pre = TinyJit(self._decode_pre_body)
      if self._decode_jit_post is None:
        self._decode_jit_post = TinyJit(self._decode_post_body)
    elif self._decode_jit is None:
      self._decode_jit = TinyJit(self._decode_graph_body)
    return self._decode_runner

  def _ensure_prefill_runner(self) -> tuple[Qwen4PrefillGraphRunner, TinyJit, TinyJit]:
    want_chunk_hx = self.mtp is not None
    n_df2_taps = self.dflash2.num_taps if self.dflash2 is not None else 0
    is_res = self.ple_resident_gpu
    if self._prefill_runner is None:
      self._prefill_runner = Qwen4PrefillGraphRunner(
        self.device, self.prefill_chunk_size, self.cfg.hidden_size,
        hc_count=self.cfg.hc_count, num_ple_heads=self.num_ple_heads,
        ple_row_bytes=self.ple_row_bytes, save_chunk_hx=want_chunk_hx,
        num_dflash2_taps=n_df2_taps,
        ple_n_prev=(self._ple_n_prev if is_res else 0),
      )
    if self._prefill_jit is None:
      if is_res:
        if n_df2_taps > 0 and want_chunk_hx:
          self._prefill_jit = TinyJit(self._prefill_res_graph_body_mtp_dflash2)
        elif n_df2_taps > 0:
          self._prefill_jit = TinyJit(self._prefill_res_graph_body_dflash2)
        elif want_chunk_hx:
          self._prefill_jit = TinyJit(self._prefill_res_graph_body_mtp)
        else:
          self._prefill_jit = TinyJit(self._prefill_res_graph_body)
      else:
        if n_df2_taps > 0 and want_chunk_hx:
          self._prefill_jit = TinyJit(self._prefill_graph_body_mtp_dflash2)
        elif n_df2_taps > 0:
          self._prefill_jit = TinyJit(self._prefill_graph_body_dflash2)
        elif want_chunk_hx:
          self._prefill_jit = TinyJit(self._prefill_graph_body_mtp)
        else:
          self._prefill_jit = TinyJit(self._prefill_graph_body)
    if self._head_jit is None:
      self._head_jit = TinyJit(self._head_body)
    return self._prefill_runner, self._prefill_jit, self._head_jit

  def _ensure_compact_decode_runner(
    self, b_eff: int,
  ) -> tuple[Qwen4BatchDecodeGraphRunner, TinyJit | None, TinyJit | None, TinyJit | None]:
    b_eff = int(b_eff)
    assert 1 <= b_eff <= self.batch_size
    entry = self._compact_decode_runners.get(b_eff)
    if entry is None:
      is_res = self.ple_resident_gpu
      runner = Qwen4BatchDecodeGraphRunner(
        self.device, b_eff, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, num_ple_heads=self.num_ple_heads,
        ple_row_bytes=self.ple_row_bytes, batch_meta=True,
        ple_n_prev=(self._ple_n_prev if is_res else 0),
      )
      if is_res:
        entry = (runner, TinyJit(self._compact_decode_res_graph_body), None, None)
      elif self._ple_split_idx is not None:
        entry = (runner, None, TinyJit(self._compact_decode_pre_body), TinyJit(self._compact_decode_post_body))
      else:
        entry = (runner, TinyJit(self._compact_decode_graph_body), None, None)
      self._compact_decode_runners[b_eff] = entry
    return entry

  def _ensure_batch_mtp_runner(
    self, b_eff: int,
  ) -> tuple[Qwen4BatchMTPGraphRunner, TinyJit, TinyJit, TinyJit]:
    assert self.mtp is not None and self.mtp_k >= 1
    b_eff = int(b_eff)
    assert 1 <= b_eff <= self.batch_size
    entry = self._batch_mtp_runners.get(b_eff)
    if entry is None:
      runner = Qwen4BatchMTPGraphRunner(
        self.device, b_eff, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, k_draft=self.mtp_k,
        num_ple_heads=self.num_ple_heads, ple_row_bytes=self.ple_row_bytes,
        ple_n_prev=self._ple_n_prev if self.ple_resident_gpu else 0,
      )
      entry = (
        runner,
        TinyJit(self._batch_mtp_draft_body),
        TinyJit(self._batch_mtp_verify_pre_body),
        TinyJit(self._batch_mtp_verify_post_body_res if self.ple_resident_gpu else self._batch_mtp_verify_post_body),
      )
      self._batch_mtp_runners[b_eff] = entry
    return entry

  def _ensure_dflash2_verify_runner(
    self, b_eff: int, t_v: int | None = None,
  ) -> tuple[Qwen4DFlash2VerifyGraphRunner, TinyJit, TinyJit]:
    assert self.dflash2 is not None
    b_eff = int(b_eff)
    t_v_use = self.t_v if t_v is None else int(t_v)
    assert 1 <= b_eff <= self.batch_size and 2 <= t_v_use <= self.t_v
    key = (b_eff, t_v_use)
    entry = self._dflash2_verify_runners.get(key)
    if entry is None:
      is_res = self.ple_resident_gpu
      runner = Qwen4DFlash2VerifyGraphRunner(
        self.device, b_eff, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, t_v=t_v_use, num_taps=self.dflash2.num_taps,
        num_ple_heads=self.num_ple_heads, ple_row_bytes=self.ple_row_bytes,
        ple_n_prev=(self._ple_n_prev if is_res else 0),
      )
      entry = (
        runner,
        TinyJit(self._dflash2_verify_pre_body),
        TinyJit(self._dflash2_verify_post_body_res if is_res else self._dflash2_verify_post_body),
      )
      self._dflash2_verify_runners[key] = entry
    return entry

  def _ensure_dflash2_tree_verify_runner(
    self, b_eff: int, t_v: int = 8,
  ) -> tuple[Qwen4DFlash2VerifyGraphRunner, TinyJit, TinyJit]:
    assert self.dflash2 is not None and self.dflash2.block_size == 8 and int(t_v) in (4, 8) and self.t_v >= int(t_v)
    b_eff = int(b_eff)
    t_v_i = int(t_v)
    assert 1 <= b_eff <= self.batch_size
    self._ensure_tree_ikv_bufs()
    key = (b_eff, t_v_i)
    entry = self._dflash2_tree_verify_runners.get(key)
    if entry is None:
      is_res = self.ple_resident_gpu
      runner = Qwen4DFlash2VerifyGraphRunner(
        self.device, b_eff, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, t_v=t_v_i, num_taps=self.dflash2.num_taps,
        num_ple_heads=self.num_ple_heads, ple_row_bytes=self.ple_row_bytes,
        tree_mode=True, ple_n_prev=(self._ple_n_prev if is_res else 0),
      )
      entry = (
        runner,
        TinyJit(self._dflash2_tree_verify_pre_body),
        TinyJit(self._dflash2_tree_verify_post_body_res if is_res else self._dflash2_tree_verify_post_body),
      )
      self._dflash2_tree_verify_runners[key] = entry
    return entry

  def _build_tree_commit_outs(self, cmeta_buf: Tensor, v_taps_buf: Tensor, b_eff: int, t_v: int = 8) -> list[Tensor]:
    cfg = self.cfg
    t_v_i = int(t_v)
    outs: list[Tensor] = []
    for li, layer in enumerate(self.layers):
      if layer.ple is not None:
        outs.append(cuda_conv1d_ring_tree_commit(
          self.ple_conv_states[li], self._tree_ple_conv_bufs[li], cmeta_buf, t_per_req=t_v_i,
        ))
      if layer.layer_type == "linear_attention":
        outs.append(cuda_conv1d_ring_tree_commit(
          self.gdn_conv_states[li], self._tree_gdn_conv_bufs[li], cmeta_buf, t_per_req=t_v_i,
        ))
        continue
      assert layer.qsa is not None and layer.qsa.idx_k_norm is not None
      k_sc = self.kv_k_scales[li] if self.kv_format == "nvfp4" else None
      v_sc = self.kv_v_scales[li] if self.kv_format == "nvfp4" else None
      kv_k_a, kv_v_a, k_sc_a, v_sc_a = cuda_qsa_tree_commit_kv(
        self.kv_k_caches[li], self.kv_v_caches[li], cmeta_buf,
        kv_k_scales=k_sc, kv_v_scales=v_sc,
      )
      outs.extend((kv_k_a, kv_v_a))
      if k_sc_a is not None and v_sc_a is not None:
        outs.extend((k_sc_a, v_sc_a))
      ring_a = cuda_qsa_tree_commit_idx_ring(
        self.idx_k_rings[li], self._tree_ikv_bufs[li], cmeta_buf, t_per_req=t_v_i,
      )
      blk_a = cuda_qsa_update_idx_blocks(
        ring_a, self.idx_k_blk_caches[li], layer.qsa.idx_k_norm,
        self.rope_cos, self.rope_sin, cmeta_buf,
        T=t_v_i, compress_ratio=cfg.indexer_compress_ratio,
        idx_head_dim=cfg.indexer_head_dim, rope_dim=cfg.rope_dim,
        eps=cfg.rms_norm_eps, batch_meta=True, B_eff=b_eff,
      )
      outs.extend((ring_a, blk_a))
    outs.append(cuda_taps_tree_commit(v_taps_buf, cmeta_buf))
    return outs

  def _ensure_tree_commit_graph(
    self, b_eff: int, v_taps_buf: Tensor, t_v: int = 8,
  ) -> tuple[SimpleCUDAGraph, Tensor, np.ndarray, ctypes.c_void_p | None]:
    b_eff = int(b_eff)
    t_v_i = int(t_v)
    tap_raw = v_taps_buf.uop.buffer._buf
    tap_ptr = int(tap_raw.value) if hasattr(tap_raw, "value") else int(tap_raw)
    key = (b_eff, t_v_i, tap_ptr)
    entry = self._tree_commit_graphs.get(key)
    if entry is None:
      self._ensure_tree_ikv_bufs()
      dev_obj = Device[self.device]
      cmeta_buf = Tensor.zeros((b_eff, 4), dtype=dtypes.int32, device=self.device).realize()
      h_cmeta, p_cmeta = _alloc_pinned_np(dev_obj, (b_eff, 4), np.int32)

      @TinyJit
      def _jit_tree_commit():
        outs = self._build_tree_commit_outs(cmeta_buf, v_taps_buf, b_eff, t_v=t_v_i)
        if outs:
          Tensor.realize(*outs)

      cgraph = SimpleCUDAGraph(self.device, _jit_tree_commit)
      entry = (cgraph, cmeta_buf, h_cmeta, p_cmeta)
      self._tree_commit_graphs[key] = entry
    return entry

  def _ensure_tree_commit_dev_graph(
    self, b_eff: int, t_v: int, v_runner: Qwen4DFlash2VerifyGraphRunner,
  ) -> SimpleCUDAGraph:
    assert v_runner.accept_cmeta_buf is not None
    t_v_i = int(t_v)
    tap_raw = v_runner.v_taps_bf16_buf.uop.buffer._buf
    tap_ptr = int(tap_raw.value) if hasattr(tap_raw, "value") else int(tap_raw)
    cm_raw = v_runner.accept_cmeta_buf.uop.buffer._buf
    cm_ptr = int(cm_raw.value) if hasattr(cm_raw, "value") else int(cm_raw)
    key = (int(b_eff), t_v_i, tap_ptr, cm_ptr)
    cg = self._tree_commit_dev_graphs.get(key)
    if cg is None:
      self._ensure_tree_ikv_bufs()
      cmeta_buf = v_runner.accept_cmeta_buf
      v_taps_buf = v_runner.v_taps_bf16_buf

      @TinyJit
      def _jit_tree_commit_dev():
        outs = self._build_tree_commit_outs(cmeta_buf, v_taps_buf, int(b_eff), t_v=t_v_i)
        if outs:
          Tensor.realize(*outs)

      cg = SimpleCUDAGraph(self.device, _jit_tree_commit_dev)
      self._tree_commit_dev_graphs[key] = cg
    return cg

  def _ensure_dflash2_tree_accept_graph(self, b_eff: int, t_v: int) -> SimpleCUDAGraph:
    assert self.dflash2 is not None and int(t_v) in (4, 8)
    key = (int(b_eff), int(t_v))
    ag = self._dflash2_tree_accept_graphs.get(key)
    if ag is None:
      v_runner, _, _ = self._ensure_dflash2_tree_verify_runner(key[0], t_v=key[1])
      acc_params_buf, acc_packed_buf = v_runner.ensure_accept_buffers()
      assert v_runner.accept_cmeta_buf is not None
      _t_toks_d, _t_meta_d, t_cids_buf, t_cprobs_buf = self.dflash2.get_draft_tree_device_buffers(
        key[0], draft_depth=key[1] - 1,
      )
      ingest_meta_buf = self.dflash2.get_ingest_batch_meta_buf(key[0], key[1])

      @TinyJit
      def _jit_tree_accept():
        p_out, cm_out, im_out = cuda_dflash2_accept_tree(
          v_runner.cand_toks_buf, v_runner.tree_meta_buf, v_runner.v_topv_buf, v_runner.v_topi_buf,
          t_cids_buf, t_cprobs_buf, acc_params_buf,
          acc_packed_buf, v_runner.accept_cmeta_buf, ingest_meta_buf,
        )
        Tensor.realize(p_out, cm_out, im_out)

      ag = SimpleCUDAGraph(self.device, _jit_tree_accept)
      self._dflash2_tree_accept_graphs[key] = ag
    return ag

  def _run_tree_commit(
    self,
    slot_ids: list[int],
    anchors: list[int],
    n_keeps: list[int],
    path_packs: list[int],
    v_taps_buf: Tensor,
    t_v: int = 8,
    sync: bool = False,
  ) -> None:
    self._ensure_tree_ikv_bufs()
    B = len(slot_ids)
    t_v_i = int(t_v)
    if self.use_cuda_graph:
      from tinygrad.runtime.autogen import cuda
      from tinygrad.runtime.ops_cuda import check

      cgraph, cmeta_buf, h_cmeta, _ = self._ensure_tree_commit_graph(B, v_taps_buf, t_v=t_v_i)
      for r in range(B):
        anc_i = int(anchors[r])
        h_cmeta[r, 0] = anc_i
        h_cmeta[r, 1] = int(n_keeps[r]) if anc_i >= 0 else 0
        h_cmeta[r, 2] = int(slot_ids[r])
        h_cmeta[r, 3] = int(path_packs[r]) if anc_i >= 0 else -1
      dev = Device[self.device]
      stream = dev.streams[0]
      check(cuda.cuCtxSetCurrent(dev.context))
      check(cuda.cuMemcpyHtoDAsync_v2(cmeta_buf.uop.buffer._buf, h_cmeta.ctypes.data, h_cmeta.nbytes, stream))
      cgraph.run()
      if sync:
        check(cuda.cuStreamSynchronize(stream))
    else:
      rows = [
        [
          int(anchors[r]),
          int(n_keeps[r]) if int(anchors[r]) >= 0 else 0,
          int(slot_ids[r]),
          int(path_packs[r]) if int(anchors[r]) >= 0 else -1,
        ]
        for r in range(B)
      ]
      cmeta_t = Tensor(np.array(rows, dtype=np.int32), dtype=dtypes.int32, device=self.device).realize()
      outs = self._build_tree_commit_outs(cmeta_t, v_taps_buf, B, t_v=t_v_i)
      if outs:
        Tensor.realize(*outs)

  def _ensure_dflash2_accept_graph(self, b_eff: int, t_v: int) -> SimpleCUDAGraph:
    assert self.dflash2 is not None
    key = (int(b_eff), int(t_v))
    ag = self._dflash2_accept_graphs.get(key)
    if ag is None:
      v_runner, _, _ = self._ensure_dflash2_verify_runner(key[0], t_v=key[1])
      acc_params_buf, acc_packed_buf = v_runner.ensure_accept_buffers()
      _, cids_buf, cprobs_buf = self.dflash2.get_draft_device_buffers(key[0], draft_depth=key[1] - 1)
      ingest_meta_buf = self.dflash2.get_ingest_batch_meta_buf(key[0], key[1])

      @TinyJit
      def _jit_accept():
        p_out, m_out = cuda_dflash2_accept_block(
          v_runner.cand_toks_buf, v_runner.v_topv_buf, v_runner.v_topi_buf,
          cids_buf, cprobs_buf, acc_params_buf, acc_packed_buf, ingest_meta_buf,
        )
        Tensor.realize(p_out, m_out)

      ag = SimpleCUDAGraph(self.device, _jit_accept)
      self._dflash2_accept_graphs[key] = ag
    return ag

  def _can_device_accept(self, slot_params: list[dict[str, Any]], is_native_draft: bool, top_k_out: int) -> bool:
    if not (self.use_cuda_graph and self.use_device_accept and is_native_draft and top_k_out > 0):
      return False
    for p_r in slot_params:
      if float(p_r.get("repetition_penalty", 1.0)) != 1.0 or float(p_r.get("presence_penalty", 0.0)) != 0.0:
        return False
      temp, alt_temp, _, tc, to = _extract_temp_switch(p_r)
      needs_samp = (temp > 0.0) or (alt_temp > 0.0 and alt_temp != temp and (tc is not None or to is not None))
      if needs_samp and not (1 <= int(p_r.get("top_k", 0)) <= top_k_out):
        return False
    return True

  @staticmethod
  def _pack_dflash2_accept_params(
    padded_sids: list[int],
    padded_anchors: list[int],
    padded_temps: list[float],
    padded_top_ps: list[float],
    padded_min_ps: list[float],
    padded_top_ks: list[int],
    padded_seeds: list[int],
    has_q_flags: list[int],
    padded_alt_temps: list[float] | None = None,
    padded_in_thinking: list[int] | None = None,
    padded_think_close_ids: list[int] | None = None,
    padded_think_open_ids: list[int] | None = None,
  ) -> np.ndarray:
    b_eff = len(padded_sids)
    out = np.zeros((b_eff, 13), dtype=np.int32)
    out_f = out.view(np.float32)
    out_u = out.view(np.uint32)
    for r in range(b_eff):
      anc = int(padded_anchors[r])
      out[r, 0] = int(padded_sids[r])
      out[r, 1] = anc
      if anc < 0:
        out[r, 11] = -1
        out[r, 12] = -1
        continue
      t_val = float(padded_temps[r])
      alt_val = float(padded_alt_temps[r]) if padded_alt_temps is not None else t_val
      in_thk = int(padded_in_thinking[r]) if padded_in_thinking is not None else 0
      tc_id = int(padded_think_close_ids[r]) if padded_think_close_ids is not None else -1
      to_id = int(padded_think_open_ids[r]) if padded_think_open_ids is not None else -1
      needs_rng = (t_val > 0.0) or (alt_val > 0.0 and alt_val != t_val and (tc_id >= 0 or to_id >= 0))
      out_f[r, 2] = np.float32(t_val)
      out_f[r, 3] = np.float32(padded_top_ps[r])
      out_f[r, 4] = np.float32(padded_min_ps[r])
      out[r, 5] = int(padded_top_ks[r])
      out[r, 6] = int(has_q_flags[r]) if t_val > 0.0 else 0
      sd = int(padded_seeds[r]) if needs_rng else 0
      out_u[r, 7] = np.uint32(sd & 0xFFFFFFFF)
      out_u[r, 8] = np.uint32((sd >> 32) & 0xFFFFFFFF)
      out_f[r, 9] = np.float32(alt_val)
      out[r, 10] = in_thk
      out[r, 11] = tc_id
      out[r, 12] = to_id
    return out

  def _ensure_gdn_commit_graph(self, b_eff: int) -> tuple[SimpleCUDAGraph, Tensor, np.ndarray, ctypes.c_void_p | None]:
    b_eff = int(b_eff)
    entry = self._gdn_commit_graphs.get(b_eff)
    if entry is None:
      dev_obj = Device[self.device]
      cmeta_buf = Tensor.zeros((b_eff, 5), dtype=dtypes.int32, device=self.device).realize()
      h_cmeta, p_cmeta = _alloc_pinned_np(dev_obj, (b_eff, 5), np.int32)
      cfg = self.cfg
      gdn_ids = sorted(self._gdn_step_caches.keys())

      @TinyJit
      def _jit_commit():
        outs = [
          cuda_gdn_recurrence_commit(
            self.gdn_rec_states[li], self._gdn_step_caches[li], cmeta_buf,
            h_k=cfg.linear_num_key_heads, h_v=cfg.linear_num_value_heads,
          )
          for li in gdn_ids
        ]
        if outs:
          Tensor.realize(*outs)

      cgraph = SimpleCUDAGraph(self.device, _jit_commit)
      entry = (cgraph, cmeta_buf, h_cmeta, p_cmeta)
      self._gdn_commit_graphs[b_eff] = entry
    return entry

  def _run_gdn_commit(
    self,
    slot_ids: list[int],
    anchors: list[int],
    n_keeps: list[int],
    sync: bool = False,
    src_rs: list[int] | None = None,
    banks: list[int] | None = None,
    path_packs: list[int] | None = None,
  ) -> None:
    if not self._gdn_step_caches:
      return
    B = len(slot_ids)
    sr_list = list(range(B)) if src_rs is None else src_rs
    bk_list = [0] * B if banks is None else banks
    pp_list = [-1] * B if path_packs is None else path_packs
    if self.use_cuda_graph:
      from tinygrad.runtime.autogen import cuda
      from tinygrad.runtime.ops_cuda import check

      cgraph, cmeta_buf, h_cmeta, _ = self._ensure_gdn_commit_graph(B)
      for r in range(B):
        h_cmeta[r, 0] = int(anchors[r])
        h_cmeta[r, 1] = int(n_keeps[r])
        h_cmeta[r, 2] = int(slot_ids[r])
        h_cmeta[r, 3] = (int(sr_list[r]) & 0xFFFF) | ((int(bk_list[r]) & 1) << 16)
        h_cmeta[r, 4] = int(pp_list[r])
      dev = Device[self.device]
      stream = dev.streams[0]
      check(cuda.cuCtxSetCurrent(dev.context))
      check(cuda.cuMemcpyHtoDAsync_v2(cmeta_buf.uop.buffer._buf, h_cmeta.ctypes.data, h_cmeta.nbytes, stream))
      cgraph.run()
      if sync:
        check(cuda.cuStreamSynchronize(stream))
    else:
      cmeta_np = np.array(
        [
          [
            int(anchors[r]), int(n_keeps[r]), int(slot_ids[r]),
            (int(sr_list[r]) & 0xFFFF) | ((int(bk_list[r]) & 1) << 16), int(pp_list[r]),
          ]
          for r in range(B)
        ],
        dtype=np.int32,
      )
      cmeta_t = Tensor(cmeta_np, dtype=dtypes.int32, device=self.device).realize()
      cfg = self.cfg
      outs = [
        cuda_gdn_recurrence_commit(
          self.gdn_rec_states[li], self._gdn_step_caches[li], cmeta_t,
          h_k=cfg.linear_num_key_heads, h_v=cfg.linear_num_value_heads,
        )
        for li in sorted(self._gdn_step_caches.keys())
      ]
      if outs:
        Tensor.realize(*outs)

  def flush_pending_gdn_commit(self, sync: bool = False) -> None:
    """Flush any deferred DFlash2 GDN commits into canonical gdn_rec_states."""
    if not self._gdn_pending:
      return
    items = sorted(self._gdn_pending.items())
    n = len(items)
    if n == 1:
      b_eff = 1
    elif n == 2 and self.batch_size >= 2:
      b_eff = 2
    else:
      b_eff = self.batch_size
    sids = [int(sid) for sid, _ in items] + [0] * (b_eff - n)
    ancs = [int(v[0]) for _, v in items] + [-1] * (b_eff - n)
    nks = [int(v[1]) for _, v in items] + [0] * (b_eff - n)
    srs = [int(v[2]) for _, v in items] + [0] * (b_eff - n)
    bks = [int(v[3]) for _, v in items] + [0] * (b_eff - n)
    pps = [int(v[4]) for _, v in items] + [-1] * (b_eff - n)
    self._run_gdn_commit(sids, ancs, nks, sync=sync, src_rs=srs, banks=bks, path_packs=pps)
    self._gdn_pending.clear()

  def _prepare_gdn_verify_meta(
    self, active_slots: list[int], padded_sids: list[int], padded_anchors: list[int],
  ) -> tuple[np.ndarray, int]:
    active_set = set(active_slots)
    if any(sid not in active_set for sid in self._gdn_pending):
      self.flush_pending_gdn_commit(sync=False)
    cur_bank = self._gdn_cache_bank
    if any(v[3] == cur_bank for v in self._gdn_pending.values()):
      self.flush_pending_gdn_commit(sync=False)
    n_p = len(padded_sids)
    gpmeta_cache = getattr(self, "_df2_gpmeta_bufs", None)
    if gpmeta_cache is None:
      gpmeta_cache = {}
      self._df2_gpmeta_bufs = gpmeta_cache
    gpmeta = gpmeta_cache.get(n_p)
    if gpmeta is None or gpmeta.shape != (n_p, 5):
      gpmeta = np.empty((n_p, 5), dtype=np.int32)
      gpmeta_cache[n_p] = gpmeta
    bk_shift = (cur_bank & 1) << 1
    for r, (sid, anc) in enumerate(zip(padded_sids, padded_anchors)):
      if anc >= 0 and sid in self._gdn_pending:
        p_anc, p_nk, p_r, p_bk, p_pp = self._gdn_pending[sid]
        gpmeta[r, 0] = p_anc
        gpmeta[r, 1] = p_nk
        gpmeta[r, 2] = p_r
        gpmeta[r, 3] = (p_bk & 1) | bk_shift
        gpmeta[r, 4] = p_pp
      else:
        gpmeta[r, 0] = -1
        gpmeta[r, 1] = 0
        gpmeta[r, 2] = 0
        gpmeta[r, 3] = bk_shift
        gpmeta[r, 4] = -1
    return gpmeta, cur_bank

  def decode_slot_step(
    self,
    slot: int,
    token_id: int,
    return_logits: bool = False,
  ) -> tuple[int, np.ndarray | None]:
    """Run one single-slot B=1 decode step on any cache slot `slot` (0..batch_size-1)."""
    assert 0 <= slot < self.batch_size
    self.flush_pending_gdn_commit(sync=False)
    if self._mtp_active_slots[slot]:
      self.sync_state_slot_to_base(slot)
    assert self.seq_positions[slot] < self.cfg.max_context, (
      f"Slot {slot} exceeded max_context={self.cfg.max_context}"
    )
    tok_i = int(token_id)
    pos_i = int(self.seq_positions[slot])
    self._ensure_slot_rope_ready(slot, pos_i + 1)
    emb_np = self._embed_np(np.asarray([[tok_i]], dtype=np.int64))
    logits_np: np.ndarray | None = None

    if self.use_cuda_graph:
      runner = self._ensure_decode_runner()
      if self.ple_resident_gpu:
        assert self._decode_jit is not None
        ple_prev_arr = self._get_ple_prev_arr([slot])
        assert ple_prev_arr is not None
        t0 = time.perf_counter()
        next_tok, logits_np = runner.step_resident(
          self._decode_jit, emb_np, tok_i, ple_prev_arr, pos_i, return_logits=return_logits, slot_id=slot,
        )
        t1 = time.perf_counter()
        self._last_ple_wall_s = 0.0
        self._last_post_ple_s = t1 - t0
      elif self._ple_split_idx is not None:
        assert self._decode_jit_pre is not None and self._decode_jit_post is not None
        next_tok, logits_np, ple_wall_s, post_ple_s = runner.step_overlapped(
          self._decode_jit_pre, self._decode_jit_post, emb_np,
          lambda: self._lookup_ple_raw([[tok_i]], slot=slot),
          pos_i, return_logits=return_logits, slot_id=slot,
        )
        self._last_ple_wall_s = ple_wall_s
        self._last_post_ple_s = post_ple_s
      else:
        assert self._decode_jit is not None
        t0 = time.perf_counter()
        ple_raw_np = self._lookup_ple_raw([[tok_i]], slot=slot)
        t1 = time.perf_counter()
        next_tok, logits_np = runner.step(
          self._decode_jit, emb_np, ple_raw_np, pos_i, return_logits=return_logits, slot_id=slot,
        )
        t2 = time.perf_counter()
        self._last_ple_wall_s = t1 - t0
        self._last_post_ple_s = t2 - t1
      self._last_slot_topk = runner.read_topk()
      self._last_decode_runner = runner
      self._last_decode_logits_eager = None
    else:
      pos_arr = np.array([pos_i, 1, slot, 0], dtype=np.int32)
      self._prefill_pos_buf.assign(Tensor(pos_arr, dtype=dtypes.int32, device=self.device)).realize()
      emb_t = Tensor(emb_np, dtype=dtypes.float32, device=self.device)
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr([slot])
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(np.array([[tok_i]], dtype=np.int32), dtype=dtypes.int32, device=self.device),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device),
        )
      else:
        ple_raw = self._lookup_ple_raw([[tok_i]], slot=slot)
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      hx = self._run_layers_static(emb_t, ple_t, self._prefill_pos_buf, is_prefill_graph=False)
      logits_arr = self._head_body(hx).numpy().reshape(-1)
      next_tok = int(np.argmax(logits_arr))
      k_top = min(64, logits_arr.size)
      top_i = np.argpartition(logits_arr, -k_top)[-k_top:]
      order = np.argsort(-logits_arr[top_i], kind="stable")
      top_i = top_i[order].astype(np.int32)
      self._last_slot_topk = (logits_arr[top_i].astype(np.float32), top_i)
      self._last_decode_runner = None
      self._last_decode_logits_eager = logits_arr.reshape(1, -1)
      if return_logits:
        logits_np = logits_arr.copy()

    self.seq_positions[slot] = pos_i + 1
    if slot == 0:
      self.seq_pos = self.seq_positions[0]
    self.token_histories[slot].append(tok_i)
    self._slot_mtp_synced_pos[slot] = -1
    self._invalidate_slot_last_hx(slot)
    return next_tok, (logits_np.reshape(-1) if logits_np is not None else None)

  def decode_slots_batch_step(
    self,
    slot_ids: list[int],
    token_ids: list[int],
    return_logits: bool = False,
  ) -> tuple[list[int], tuple[np.ndarray, np.ndarray], np.ndarray | None]:
    """Run one compact batch_meta decode step across any active subset of slots with GPU Top-64."""
    self.flush_pending_gdn_commit(sync=False)
    n_act = len(slot_ids)
    assert 1 <= n_act <= self.batch_size and len(token_ids) == n_act
    if n_act == 1:
      nt, lg = self.decode_slot_step(slot_ids[0], token_ids[0], return_logits=return_logits)
      assert self._last_slot_topk is not None
      tv, ti = self._last_slot_topk
      return [nt], (tv.reshape(1, -1), ti.reshape(1, -1)), (lg.reshape(1, -1) if lg is not None else None)

    for sid in slot_ids:
      assert 0 <= sid < self.batch_size
      if self._mtp_active_slots[sid]:
        self.sync_state_slot_to_base(sid)
      assert self.seq_positions[sid] < self.cfg.max_context, (
        f"Slot {sid} exceeded max_context={self.cfg.max_context}"
      )
      self._ensure_slot_rope_ready(sid, int(self.seq_positions[sid]) + 1)

    b_eff = 2 if (n_act <= 2 and self.batch_size >= 2) else self.batch_size
    padded_sids = [int(s) for s in slot_ids] + [0] * (b_eff - n_act)
    padded_toks = [int(t) for t in token_ids] + [0] * (b_eff - n_act)
    padded_pos = [int(self.seq_positions[s]) for s in slot_ids] + [-1] * (b_eff - n_act)
    emb_np = self._embed_np(np.asarray([[t] for t in padded_toks], dtype=np.int64))
    toks_i32 = np.asarray([[t] for t in padded_toks], dtype=np.int32)
    toks_2d = [[t] for t in padded_toks]

    if self.use_cuda_graph:
      runner, jit_single, jit_pre, jit_post = self._ensure_compact_decode_runner(b_eff)
      if self.ple_resident_gpu:
        assert jit_single is not None
        ple_prev_arr = self._get_ple_prev_arr(padded_sids)
        assert ple_prev_arr is not None
        t0 = time.perf_counter()
        next_toks_all, logits_all = runner.step_resident(
          jit_single, emb_np, toks_i32, ple_prev_arr, padded_pos, return_logits=return_logits, slot_ids=padded_sids,
        )
        t1 = time.perf_counter()
        self._last_ple_wall_s = 0.0
        self._last_post_ple_s = t1 - t0
      elif self._ple_split_idx is not None:
        assert jit_pre is not None and jit_post is not None
        next_toks_all, logits_all, ple_wall_s, post_ple_s = runner.step_overlapped(
          jit_pre, jit_post, emb_np,
          lambda: self._lookup_ple_raw(toks_2d, slot_ids=padded_sids),
          padded_pos, return_logits=return_logits, slot_ids=padded_sids,
        )
        self._last_ple_wall_s = ple_wall_s
        self._last_post_ple_s = post_ple_s
      else:
        assert jit_single is not None
        t0 = time.perf_counter()
        ple_raw_np = self._lookup_ple_raw(toks_2d, slot_ids=padded_sids)
        t1 = time.perf_counter()
        next_toks_all, logits_all = runner.step(
          jit_single, emb_np, ple_raw_np, padded_pos, return_logits=return_logits, slot_ids=padded_sids,
        )
        t2 = time.perf_counter()
        self._last_ple_wall_s = t1 - t0
        self._last_post_ple_s = t2 - t1
      tv_all, ti_all = runner.read_topk()
      next_toks = next_toks_all[:n_act]
      topk_pair = (tv_all[:n_act].copy(), ti_all[:n_act].copy())
      logits_out = logits_all[:n_act].copy() if logits_all is not None else None
      self._last_decode_runner = runner
      self._last_decode_logits_eager = None
    else:
      meta_arr = np.zeros((b_eff, 4), dtype=np.int32)
      for r in range(b_eff):
        meta_arr[r, 0] = padded_pos[r]
        meta_arr[r, 1] = 1 if padded_pos[r] >= 0 else 0
        meta_arr[r, 2] = padded_sids[r]
        meta_arr[r, 3] = 0
      meta_t = Tensor(meta_arr, dtype=dtypes.int32, device=self.device).realize()
      emb_t = Tensor(emb_np, dtype=dtypes.float32, device=self.device).realize()
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr(padded_sids)
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(toks_i32, dtype=dtypes.int32, device=self.device).realize(),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device).realize(),
        )
      else:
        ple_raw_np = self._lookup_ple_raw(toks_2d, slot_ids=padded_sids)
        ple_t = (
          Tensor(ple_raw_np.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device).realize()
          if ple_raw_np is not None
          else Tensor.zeros((b_eff * max(self.num_ple_heads, 1), self.ple_row_bytes), dtype=dtypes.uint8, device=self.device).realize()
        )
      hx, final_xn = self._run_layers_static_fused(
        emb_t, ple_t, meta_t, is_prefill_graph=False, final_hc_norm_w=self.final_hc.hc_norm_w, batch_meta=True,
      )
      final_hidden, _ = self._gated_residual_pre(hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
      logits_np_all = self._lm_head(final_hidden.reshape(b_eff, self.cfg.hidden_size)).numpy()
      k_top = min(64, logits_np_all.shape[1])
      tv_rows = np.empty((n_act, k_top), dtype=np.float32)
      ti_rows = np.empty((n_act, k_top), dtype=np.int32)
      next_toks = []
      for r in range(n_act):
        row = logits_np_all[r]
        top_i = np.argpartition(row, -k_top)[-k_top:]
        order = np.argsort(-row[top_i], kind="stable")
        top_i = top_i[order].astype(np.int32)
        tv_rows[r] = row[top_i]
        ti_rows[r] = top_i
        next_toks.append(int(top_i[0]))
      topk_pair = (tv_rows, ti_rows)
      self._last_decode_runner = None
      self._last_decode_logits_eager = logits_np_all[:n_act]
      logits_out = logits_np_all[:n_act].copy() if return_logits else None

    for sid, tok in zip(slot_ids, token_ids):
      self.seq_positions[sid] += 1
      self.token_histories[sid].append(int(tok))
      self._slot_mtp_synced_pos[sid] = -1
      self._invalidate_slot_last_hx(sid)
    self.seq_pos = self.seq_positions[0]
    return next_toks, topk_pair, logits_out

  def read_last_decode_logits(self, n_act: int) -> np.ndarray:
    """Lazily return full [n_act, vocab_size] logits from the most recent decode_slot(s)_step."""
    runner = getattr(self, "_last_decode_runner", None)
    if runner is not None:
      return runner.read_logits()[:n_act]
    eager = getattr(self, "_last_decode_logits_eager", None)
    assert eager is not None, "No decode logits available"
    return eager[:n_act]

  def decode_token_greedy(self, token_id: int) -> int:
    assert self.batch_size == 1
    next_tok, _ = self.decode_slot_step(0, token_id, return_logits=False)
    return next_tok

  @staticmethod
  def _df2_chunk_needed(start_pos_i: int, n_valid: int, target_ends: Sequence[int], win: int) -> bool:
    end_pos_i = int(start_pos_i) + int(n_valid)
    return any(int(start_pos_i) < int(te) and end_pos_i > (int(te) - int(win)) for te in target_ends)

  def sync_prefill_slot_for_checkpoint(
    self,
    slot: int,
    *,
    sync_mtp: bool = False,
    sync_dflash2: bool = False,
  ) -> None:
    """Synchronize an in-flight prefill slot and populate last_hyper_x so capture_slot_checkpoint can run mid-prompt."""
    assert 0 <= slot < self.batch_size
    do_mtp_sync = bool(sync_mtp and self.mtp is not None)
    do_df2_sync = bool(sync_dflash2 and self.dflash2 is not None)
    if self.use_cuda_graph and self._prefill_runner is not None:
      pf_runner = self._prefill_runner
      was_in_flight = pf_runner._in_flight
      last_hx = pf_runner.sync()
      if (do_mtp_sync or do_df2_sync) and not was_in_flight:
        self._sync_cuda_safe()
      hx_np = last_hx.numpy().reshape(-1).copy()
      self._slot_last_hyper_x[slot] = hx_np
      self._slot_mtp_synced_pos[slot] = (self.seq_positions[slot] - 1) if do_mtp_sync else -1
      if slot == 0:
        self._last_hyper_x = hx_np
    else:
      self._sync_cuda_safe()

  def _bridge_mtp_split_token(self, slot: int, next_tok: int, start_pos_i: int) -> None:
    if (
      self.mtp is not None
      and start_pos_i > 0
      and self._slot_mtp_synced_pos[slot] == start_pos_i - 1
      and self._slot_last_hyper_x[slot] is not None
    ):
      hx_np = self._slot_last_hyper_x[slot]
      assert hx_np is not None
      hx_t = Tensor(hx_np.reshape(1, 1, -1), dtype=dtypes.float32, device=self.device).realize()
      self._mtp_prefill_kv(
        np.array([int(next_tok)], dtype=np.int32), hx_t,
        start_pos=start_pos_i - 1, mtp_valid=1, slot_id=slot,
      )
      self._slot_mtp_synced_pos[slot] = start_pos_i

  def prefill_slot(
    self,
    slot: int,
    tokens: list[int],
    reset_slot: bool = True,
    sync_mtp: bool = False,
    sync_dflash2: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    image_embeds: np.ndarray | None = None,
    mrope_cos: np.ndarray | None = None,
    mrope_sin: np.ndarray | None = None,
    next_rope_pos: int | None = None,
    checkpoint_positions: Sequence[int] | None = None,
    on_checkpoint: Callable[[int], None] | None = None,
  ) -> Tensor:
    """Prefill a single prompt sequence directly into cache slot `slot` (0..batch_size-1)."""
    T = len(tokens)
    assert 0 <= slot < self.batch_size and T > 0
    self.flush_pending_gdn_commit(sync=False)
    base_pos = 0 if reset_slot else int(self.seq_positions[slot])
    assert base_pos + T <= self.cfg.max_context, (
      f"Slot {slot} exceeded max_context={self.cfg.max_context} (pos={base_pos}, T={T})"
    )
    if image_embeds is not None:
      assert image_embeds.ndim == 2 and int(image_embeds.shape[1]) == self.cfg.hidden_size
      n_img_expected = sum(1 for t in tokens if int(t) == self.cfg.image_token_id)
      assert int(image_embeds.shape[0]) == n_img_expected, (
        f"image_embeds rows ({image_embeds.shape[0]}) != <|image_pad|> count ({n_img_expected})"
      )

    if (not reset_slot) and self._mtp_active_slots[slot]:
      self.sync_state_slot_to_base(slot)
    if reset_slot:
      self.seq_positions[slot] = 0
      self.token_histories[slot] = []
      self._copy_indices.pop(slot, None)
      self._mtp_slots[slot] = 0
      self._mtp_base_positions[slot] = 0
      self._mtp_prev_emitted_slots[slot] = []
      self._mtp_active_slots[slot] = False
      self._dflash2_active_slots[slot] = False
      self._slot_last_hyper_x[slot] = None
      self._slot_mtp_synced_pos[slot] = -1
      if self.dflash2 is not None and slot < self.dflash2.max_batch:
        self.dflash2.reset_slot(slot)
      if slot == 0:
        self.seq_pos = 0
        self._last_hyper_x = None

    if mrope_cos is not None or mrope_sin is not None or (reset_slot and self._slot_rope_dirty[slot]):
      if self.use_cuda_graph and self._prefill_runner is not None and self._prefill_runner._in_flight:
        self._prefill_runner.sync()
      if mrope_cos is not None or mrope_sin is not None:
        assert mrope_cos is not None and mrope_sin is not None
        assert mrope_cos.shape == (T, self.cfg.rope_dim) and mrope_sin.shape == (T, self.cfg.rope_dim)
        self._set_slot_mrope(slot, mrope_cos, mrope_sin, next_rope_pos=next_rope_pos, start_pos=base_pos)
      elif reset_slot and self._slot_rope_dirty[slot]:
        self._reset_slot_rope(slot)
    elif (not reset_slot) and mrope_cos is None:
      self._ensure_slot_rope_ready(slot, base_pos + T)

    do_mtp_sync = bool(sync_mtp and self.mtp is not None)
    do_df2_sync = bool(sync_dflash2 and self.dflash2 is not None)
    total_end_pos = base_pos + T
    cp_list = sorted({int(cp) for cp in (checkpoint_positions or ()) if base_pos < int(cp) < total_end_pos})
    target_df2_ends = [*cp_list, total_end_pos]
    img_emb_off = 0

    def _scatter_chunk_embeds(sub_toks: list[int]) -> np.ndarray:
      nonlocal img_emb_off
      emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
      if image_embeds is not None:
        mask = (np.asarray(sub_toks, dtype=np.int64) == self.cfg.image_token_id)
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
          emb_np[0, mask, :] = image_embeds[img_emb_off:img_emb_off + cnt]
          img_emb_off += cnt
      return emb_np

    if self.use_cuda_graph:
      pf_runner, pf_jit, head_jit = self._ensure_prefill_runner()
      chunk = self.prefill_chunk_size
      cp_offs = [cp - base_pos for cp in cp_list]
      chunk_slices: list[tuple[int, int, int | None]] = []
      s_off = 0
      cp_idx = 0
      while s_off < T:
        next_cp_off = cp_offs[cp_idx] if cp_idx < len(cp_offs) else T
        s_end = min(T, s_off + chunk, next_cp_off)
        hit_cp = cp_list[cp_idx] if (cp_idx < len(cp_offs) and s_end == next_cp_off and s_end < T) else None
        chunk_slices.append((s_off, s_end, hit_cp))
        if hit_cp is not None:
          cp_idx += 1
        s_off = s_end
      buf_slot = 0
      launched = False

      def _maybe_sync_mtp_chunk(off_i: int, end_i: int, n_val: int, start_pos_i: int, at_split: bool) -> None:
        if do_mtp_sync:
          assert pf_runner.chunk_hx_buf is not None
          mtp_valid = (n_val - 1) if (end_i >= T or at_split) else n_val
          if mtp_valid > 0:
            next_pad = np.zeros((chunk,), dtype=np.int32)
            next_pad[:mtp_valid] = tokens[off_i + 1:off_i + 1 + mtp_valid]
            self._mtp_prefill_kv(
              next_pad, pf_runner.chunk_hx_buf, start_pos=start_pos_i, mtp_valid=mtp_valid,
              slot_id=slot, sync=False,
            )
        if do_df2_sync:
          assert self.dflash2 is not None and pf_runner.chunk_taps_bf16_buf is not None
          if self._df2_chunk_needed(start_pos_i, n_val, target_df2_ends, self.dflash2.win):
            self.dflash2.ingest_taps(
              slot, pf_runner.chunk_taps_bf16_buf, start_pos_i, n_val, src_batch_idx=0, sync=False,
            )

      def _abort_if_cancelled() -> None:
        if cancel_check is not None and cancel_check():
          if launched:
            pf_runner.sync()
          self.seq_positions[slot] = 0
          self.token_histories[slot] = []
          self._copy_indices.pop(slot, None)
          self._slot_last_hyper_x[slot] = None
          self._slot_mtp_synced_pos[slot] = -1
          if self.dflash2 is not None and slot < self.dflash2.max_batch:
            self.dflash2.reset_slot(slot)
          if self._slot_rope_dirty[slot]:
            self._reset_slot_rope(slot)
          if slot == 0:
            self.seq_pos = 0
            self._last_hyper_x = None
          raise PrefillCancelledError(f"Prefill cancelled on slot {slot}")

      if self.ple_resident_gpu:
        for off, end, hit_cp in chunk_slices:
          _abort_if_cancelled()
          sub_toks = tokens[off:end]
          n_valid = len(sub_toks)
          start_pos_i = self.seq_positions[slot]
          if do_mtp_sync and off > 0:
            self._bridge_mtp_split_token(slot, tokens[off], start_pos_i)
          emb_np = _scatter_chunk_embeds(sub_toks)
          ple_prev_arr = self._get_ple_prev_arr([slot])
          assert ple_prev_arr is not None
          toks_np = np.asarray(sub_toks, dtype=np.int32).reshape(1, n_valid)
          pf_runner.stage_slot_resident(
            buf_slot, emb_np, toks_np, ple_prev_arr, start_pos=start_pos_i, n_valid=n_valid, slot_id=slot,
          )
          pf_runner.launch_slot(pf_jit, buf_slot)
          launched = True
          _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i, hit_cp is not None)
          self.seq_positions[slot] += n_valid
          self.token_histories[slot].extend(sub_toks)
          buf_slot ^= 1
          if hit_cp is not None:
            self.sync_prefill_slot_for_checkpoint(slot, sync_mtp=sync_mtp, sync_dflash2=sync_dflash2)
            if on_checkpoint is not None:
              on_checkpoint(hit_cp)
      elif self.ple_storage is not None and self.ple_meta is not None and len(chunk_slices) > 1:
        n_prev = len(self.ple_meta["multipliers"]) - 1
        hist_cur = list(self.token_histories[slot][-n_prev:]) if n_prev > 0 else []
        chunk_rids: list[np.ndarray] = []
        for off, end, _hit_cp in chunk_slices:
          sub = tokens[off:end]
          rids = batch_row_ids(
            [sub], [hist_cur],
            eos=self.ple_meta["eos"], multipliers=self.ple_meta["multipliers"],
            sizes=self.ple_meta["sizes"], offsets=self.ple_meta["offsets"],
          )
          chunk_rids.append(rids)
          if n_prev > 0:
            hist_cur = (hist_cur + sub)[-n_prev:]
        with PLEPrefetcher(self.ple_storage, chunk_rids, max_ahead=2) as prefetcher:
          for off, end, hit_cp in chunk_slices:
            _abort_if_cancelled()
            sub_toks = tokens[off:end]
            n_valid = len(sub_toks)
            start_pos_i = self.seq_positions[slot]
            if do_mtp_sync and off > 0:
              self._bridge_mtp_split_token(slot, tokens[off], start_pos_i)
            emb_np = _scatter_chunk_embeds(sub_toks)
            ple_raw_np = prefetcher.next()
            pf_runner.stage_slot(buf_slot, emb_np, ple_raw_np, start_pos=start_pos_i, n_valid=n_valid, slot_id=slot)
            pf_runner.launch_slot(pf_jit, buf_slot)
            launched = True
            _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i, hit_cp is not None)
            self.seq_positions[slot] += n_valid
            self.token_histories[slot].extend(sub_toks)
            buf_slot ^= 1
            if hit_cp is not None:
              self.sync_prefill_slot_for_checkpoint(slot, sync_mtp=sync_mtp, sync_dflash2=sync_dflash2)
              if on_checkpoint is not None:
                on_checkpoint(hit_cp)
      else:
        for off, end, hit_cp in chunk_slices:
          _abort_if_cancelled()
          sub_toks = tokens[off:end]
          n_valid = len(sub_toks)
          start_pos_i = self.seq_positions[slot]
          if do_mtp_sync and off > 0:
            self._bridge_mtp_split_token(slot, tokens[off], start_pos_i)
          emb_np = _scatter_chunk_embeds(sub_toks)
          ple_raw_np = self._lookup_ple_raw([sub_toks], slot=slot)
          pf_runner.stage_slot(buf_slot, emb_np, ple_raw_np, start_pos=start_pos_i, n_valid=n_valid, slot_id=slot)
          pf_runner.launch_slot(pf_jit, buf_slot)
          launched = True
          _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i, hit_cp is not None)
          self.seq_positions[slot] += n_valid
          self.token_histories[slot].extend(sub_toks)
          buf_slot ^= 1
          if hit_cp is not None:
            self.sync_prefill_slot_for_checkpoint(slot, sync_mtp=sync_mtp, sync_dflash2=sync_dflash2)
            if on_checkpoint is not None:
              on_checkpoint(hit_cp)
      if slot == 0:
        self.seq_pos = self.seq_positions[0]
      self.sync_prefill_slot_for_checkpoint(slot, sync_mtp=sync_mtp, sync_dflash2=sync_dflash2)
      assert pf_runner.last_hx_buf is not None
      return head_jit(pf_runner.last_hx_buf)

    cp_set = set(cp_list)
    logits: Tensor | None = None
    last_hx_eager: Tensor | None = None
    taps_1 = (
      Tensor.zeros((1, 1, self.dflash2.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
      if (do_df2_sync and self.dflash2 is not None) else None
    )
    for idx_t, tok in enumerate(tokens):
      if cancel_check is not None and cancel_check():
        self.seq_positions[slot] = 0
        self.token_histories[slot] = []
        self._copy_indices.pop(slot, None)
        self._slot_last_hyper_x[slot] = None
        self._slot_mtp_synced_pos[slot] = -1
        if self._slot_rope_dirty[slot]:
          self._reset_slot_rope(slot)
        if slot == 0:
          self.seq_pos = 0
          self._last_hyper_x = None
        raise PrefillCancelledError(f"Prefill cancelled on slot {slot}")
      cur_pos_i = int(self.seq_positions[slot])
      if do_mtp_sync and idx_t > 0:
        self._bridge_mtp_split_token(slot, tok, cur_pos_i)
      pos_arr = np.array([cur_pos_i, 1, slot, 0], dtype=np.int32)
      self._prefill_pos_buf.assign(Tensor(pos_arr, dtype=dtypes.int32, device=self.device)).realize()
      emb_arr = self._embed_np(np.asarray([[tok]], dtype=np.int64))
      if image_embeds is not None and int(tok) == self.cfg.image_token_id:
        emb_arr[0, 0, :] = image_embeds[img_emb_off]
        img_emb_off += 1
      emb_t = Tensor(emb_arr, dtype=dtypes.float32, device=self.device)
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr([slot])
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(np.array([[int(tok)]], dtype=np.int32), dtype=dtypes.int32, device=self.device),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device),
        )
      else:
        ple_raw = self._lookup_ple_raw([[tok]], slot=slot)
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      hx = self._run_layers_static(
        emb_t, ple_t, self._prefill_pos_buf, is_prefill_graph=False,
        taps_bf16_buf=taps_1,
        tap_layer_map=(self.dflash2.tap_layer_map if (taps_1 is not None and self.dflash2 is not None) else None),
      ).realize()
      last_hx_eager = hx
      next_abs_pos = cur_pos_i + 1
      at_split = next_abs_pos in cp_set
      if do_mtp_sync and (not at_split) and (idx_t + 1 < T):
        next_pad = np.array([tokens[idx_t + 1]], dtype=np.int32)
        self._mtp_prefill_kv(next_pad, hx, start_pos=cur_pos_i, mtp_valid=1, slot_id=slot)
      if taps_1 is not None and self.dflash2 is not None:
        if self._df2_chunk_needed(cur_pos_i, 1, target_df2_ends, self.dflash2.win):
          self.dflash2.ingest_taps(slot, taps_1, cur_pos_i, 1, src_batch_idx=0)
      self.seq_positions[slot] = next_abs_pos
      self.token_histories[slot].append(int(tok))
      if at_split:
        hx_np = hx.numpy().reshape(-1).copy()
        self._slot_last_hyper_x[slot] = hx_np
        self._slot_mtp_synced_pos[slot] = (next_abs_pos - 1) if do_mtp_sync else -1
        if slot == 0:
          self.seq_pos = self.seq_positions[0]
          self._last_hyper_x = hx_np
        if on_checkpoint is not None:
          on_checkpoint(next_abs_pos)
      if idx_t + 1 >= T:
        logits = self._head_body(hx)
    if last_hx_eager is not None:
      hx_np = last_hx_eager.numpy().reshape(-1).copy()
      self._slot_last_hyper_x[slot] = hx_np
      self._slot_mtp_synced_pos[slot] = (self.seq_positions[slot] - 1) if do_mtp_sync else -1
      if slot == 0:
        self._last_hyper_x = hx_np
    if slot == 0:
      self.seq_pos = self.seq_positions[0]
    assert logits is not None
    return logits

  def prefill_slot_one_chunk(
    self,
    slot: int,
    tokens: list[int],
    offset: int,
    reset_slot: bool = False,
    sync_mtp: bool = False,
    sync_dflash2: bool = False,
    preloaded_ple_raw: np.ndarray | None = None,
    image_embeds: np.ndarray | None = None,
    mrope_cos: np.ndarray | None = None,
    mrope_sin: np.ndarray | None = None,
    next_rope_pos: int | None = None,
    max_end: int | None = None,
    dflash2_target_ends: Sequence[int] | None = None,
  ) -> tuple[int, Tensor | None]:
    """Run one prefill chunk (<= prefill_chunk_size tokens) on `slot` for decode-interleaved chunked prefill."""
    T = len(tokens)
    assert 0 <= slot < self.batch_size and 0 <= offset < T
    self.flush_pending_gdn_commit(sync=False)
    if offset == 0:
      base_pos = 0 if reset_slot else int(self.seq_positions[slot])
      assert base_pos + T <= self.cfg.max_context, (
        f"Slot {slot} exceeded max_context={self.cfg.max_context} (pos={base_pos}, T={T})"
      )
      if image_embeds is not None:
        assert image_embeds.ndim == 2 and int(image_embeds.shape[1]) == self.cfg.hidden_size
        n_img_expected = sum(1 for t in tokens if int(t) == self.cfg.image_token_id)
        assert int(image_embeds.shape[0]) == n_img_expected, (
          f"image_embeds rows ({image_embeds.shape[0]}) != <|image_pad|> count ({n_img_expected})"
        )
      if (not reset_slot) and self._mtp_active_slots[slot]:
        self.sync_state_slot_to_base(slot)
      if reset_slot:
        self.seq_positions[slot] = 0
        self.token_histories[slot] = []
        self._copy_indices.pop(slot, None)
        self._mtp_slots[slot] = 0
        self._mtp_base_positions[slot] = 0
        self._mtp_prev_emitted_slots[slot] = []
        self._mtp_active_slots[slot] = False
        self._dflash2_active_slots[slot] = False
        self._slot_last_hyper_x[slot] = None
        self._slot_mtp_synced_pos[slot] = -1
        if self.dflash2 is not None and slot < self.dflash2.max_batch:
          self.dflash2.reset_slot(slot)
        if slot == 0:
          self.seq_pos = 0
          self._last_hyper_x = None
      if mrope_cos is not None or mrope_sin is not None or (reset_slot and self._slot_rope_dirty[slot]):
        if self.use_cuda_graph and self._prefill_runner is not None and self._prefill_runner._in_flight:
          self._prefill_runner.sync()
        if mrope_cos is not None or mrope_sin is not None:
          assert mrope_cos is not None and mrope_sin is not None
          assert mrope_cos.shape == (T, self.cfg.rope_dim) and mrope_sin.shape == (T, self.cfg.rope_dim)
          self._set_slot_mrope(slot, mrope_cos, mrope_sin, next_rope_pos=next_rope_pos, start_pos=base_pos)
        elif reset_slot and self._slot_rope_dirty[slot]:
          self._reset_slot_rope(slot)
      elif mrope_cos is None and (not reset_slot):
        self._ensure_slot_rope_ready(slot, base_pos + T)

    do_mtp_sync = bool(sync_mtp and self.mtp is not None)
    do_df2_sync = bool(sync_dflash2 and self.dflash2 is not None)
    chunk = self.prefill_chunk_size
    end = min(T, offset + chunk, int(max_end)) if max_end is not None else min(T, offset + chunk)
    at_split_cap = (max_end is not None and end == int(max_end) and end < T)
    sub_toks = tokens[offset:end]
    n_valid = len(sub_toks)
    start_pos_i = int(self.seq_positions[slot])
    total_end_pos = start_pos_i + (T - offset)
    target_df2_ends = tuple(int(te) for te in dflash2_target_ends) if dflash2_target_ends else (total_end_pos,)
    img_off = (
      int(np.count_nonzero(np.asarray(tokens[:offset], dtype=np.int64) == self.cfg.image_token_id))
      if (image_embeds is not None and offset > 0) else 0
    )

    if self.use_cuda_graph:
      pf_runner, pf_jit, head_jit = self._ensure_prefill_runner()
      if offset == 0 and pf_runner._in_flight:
        pf_runner.sync()
      if do_mtp_sync and offset > 0:
        self._bridge_mtp_split_token(slot, tokens[offset], start_pos_i)
      emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
      if image_embeds is not None:
        mask = (np.asarray(sub_toks, dtype=np.int64) == self.cfg.image_token_id)
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
          assert img_off + cnt <= int(image_embeds.shape[0])
          emb_np[0, mask, :] = image_embeds[img_off:img_off + cnt]
      buf_slot = self._one_chunk_buf_slot
      self._one_chunk_buf_slot ^= 1
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr([slot])
        assert ple_prev_arr is not None
        toks_np = np.asarray(sub_toks, dtype=np.int32).reshape(1, n_valid)
        pf_runner.stage_slot_resident(
          buf_slot, emb_np, toks_np, ple_prev_arr, start_pos=start_pos_i, n_valid=n_valid, slot_id=slot,
        )
      else:
        ple_raw_np = preloaded_ple_raw if preloaded_ple_raw is not None else self._lookup_ple_raw([sub_toks], slot=slot)
        pf_runner.stage_slot(buf_slot, emb_np, ple_raw_np, start_pos=start_pos_i, n_valid=n_valid, slot_id=slot)
      pf_runner.launch_slot(pf_jit, buf_slot)
      if do_mtp_sync:
        assert pf_runner.chunk_hx_buf is not None
        mtp_valid = (n_valid - 1) if (end >= T or at_split_cap) else n_valid
        if mtp_valid > 0:
          next_pad = np.zeros((chunk,), dtype=np.int32)
          next_pad[:mtp_valid] = tokens[offset + 1:offset + 1 + mtp_valid]
          self._mtp_prefill_kv(
            next_pad, pf_runner.chunk_hx_buf, start_pos=start_pos_i, mtp_valid=mtp_valid,
            slot_id=slot, sync=False,
          )
      if do_df2_sync:
        assert self.dflash2 is not None and pf_runner.chunk_taps_bf16_buf is not None
        if self._df2_chunk_needed(start_pos_i, n_valid, target_df2_ends, self.dflash2.win):
          self.dflash2.ingest_taps(
            slot, pf_runner.chunk_taps_bf16_buf, start_pos_i, n_valid, src_batch_idx=0, sync=False,
          )
      self.seq_positions[slot] += n_valid
      self.token_histories[slot].extend(sub_toks)
      if slot == 0:
        self.seq_pos = self.seq_positions[0]
      if end >= T:
        was_in_flight = pf_runner._in_flight
        last_hx = pf_runner.sync()
        if (do_mtp_sync or do_df2_sync) and not was_in_flight:
          self._sync_cuda_safe()
        hx_np = last_hx.numpy().reshape(-1).copy()
        self._slot_last_hyper_x[slot] = hx_np
        self._slot_mtp_synced_pos[slot] = (self.seq_positions[slot] - 1) if do_mtp_sync else -1
        if slot == 0:
          self._last_hyper_x = hx_np
        return end, head_jit(last_hx)
      return end, None

    last_hx_eager: Tensor | None = None
    taps_1 = (
      Tensor.zeros((1, 1, self.dflash2.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
      if (do_df2_sync and self.dflash2 is not None) else None
    )
    img_cur = img_off
    for idx_rel, tok in enumerate(sub_toks):
      idx_abs = offset + idx_rel
      cur_pos_i = int(self.seq_positions[slot])
      if do_mtp_sync and idx_abs > 0:
        self._bridge_mtp_split_token(slot, tok, cur_pos_i)
      pos_arr = np.array([cur_pos_i, 1, slot, 0], dtype=np.int32)
      self._prefill_pos_buf.assign(Tensor(pos_arr, dtype=dtypes.int32, device=self.device)).realize()
      emb_arr = self._embed_np(np.asarray([[tok]], dtype=np.int64))
      if image_embeds is not None and int(tok) == self.cfg.image_token_id:
        emb_arr[0, 0, :] = image_embeds[img_cur]
        img_cur += 1
      emb_t = Tensor(emb_arr, dtype=dtypes.float32, device=self.device)
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr([slot])
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(np.array([[int(tok)]], dtype=np.int32), dtype=dtypes.int32, device=self.device),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device),
        )
      else:
        ple_raw = self._lookup_ple_raw([[tok]], slot=slot)
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      hx = self._run_layers_static(
        emb_t, ple_t, self._prefill_pos_buf, is_prefill_graph=False,
        taps_bf16_buf=taps_1,
        tap_layer_map=(self.dflash2.tap_layer_map if (taps_1 is not None and self.dflash2 is not None) else None),
      ).realize()
      last_hx_eager = hx
      if do_mtp_sync and (not (at_split_cap and idx_rel + 1 == n_valid)) and idx_abs + 1 < T:
        next_pad = np.array([tokens[idx_abs + 1]], dtype=np.int32)
        self._mtp_prefill_kv(next_pad, hx, start_pos=cur_pos_i, mtp_valid=1, slot_id=slot)
      if taps_1 is not None and self.dflash2 is not None:
        if self._df2_chunk_needed(cur_pos_i, 1, target_df2_ends, self.dflash2.win):
          self.dflash2.ingest_taps(slot, taps_1, cur_pos_i, 1, src_batch_idx=0)
      self.seq_positions[slot] = cur_pos_i + 1
      self.token_histories[slot].append(int(tok))
    if slot == 0:
      self.seq_pos = self.seq_positions[0]
    if end >= T or at_split_cap:
      assert last_hx_eager is not None
      hx_np = last_hx_eager.numpy().reshape(-1).copy()
      self._slot_last_hyper_x[slot] = hx_np
      self._slot_mtp_synced_pos[slot] = (self.seq_positions[slot] - 1) if do_mtp_sync else -1
      if slot == 0:
        self._last_hyper_x = hx_np
      if end >= T:
        return end, self._head_body(last_hx_eager)
    return end, None

  def decode_batch_greedy(
    self,
    token_ids: list[int],
    active_mask: list[bool] | None = None,
    return_logits: bool = False,
  ) -> tuple[list[int], np.ndarray | None]:
    """Run one heterogeneous multi-way batched decode step across all `batch_size` slots (batch_meta)."""
    self.flush_pending_gdn_commit(sync=False)
    B = self.batch_size
    assert len(token_ids) == B
    active = [True] * B if active_mask is None else [bool(a) for a in active_mask]
    assert len(active) == B
    for b in range(B):
      if self._mtp_active_slots[b]:
        self.sync_state_slot_to_base(b)
    slot_ids = list(range(B))
    slot_positions: list[int] = []
    safe_toks: list[int] = []
    for b in range(B):
      if active[b]:
        assert self.seq_positions[b] < self.cfg.max_context, f"Slot {b} exceeded max_context={self.cfg.max_context}"
        self._ensure_slot_rope_ready(b, int(self.seq_positions[b]) + 1)
        slot_positions.append(int(self.seq_positions[b]))
        safe_toks.append(int(token_ids[b]))
      else:
        slot_positions.append(-1)
        safe_toks.append(0)

    emb_np = self._embed_np(np.asarray([[t] for t in safe_toks], dtype=np.int64))
    toks_i32 = np.asarray([[t] for t in safe_toks], dtype=np.int32)
    batch_toks_2d = [[t] for t in safe_toks]

    if self.use_cuda_graph:
      runner, jit_single, jit_pre, jit_post = self._ensure_compact_decode_runner(B)
      if self.ple_resident_gpu:
        assert jit_single is not None
        ple_prev_arr = self._get_ple_prev_arr(slot_ids)
        assert ple_prev_arr is not None
        t0 = time.perf_counter()
        next_toks, logits_np = runner.step_resident(
          jit_single, emb_np, toks_i32, ple_prev_arr, slot_positions, return_logits=return_logits, slot_ids=slot_ids,
        )
        t1 = time.perf_counter()
        self._last_ple_wall_s = 0.0
        self._last_post_ple_s = t1 - t0
      elif self._ple_split_idx is not None:
        assert jit_pre is not None and jit_post is not None
        next_toks, logits_np, ple_wall_s, post_ple_s = runner.step_overlapped(
          jit_pre, jit_post, emb_np,
          lambda: self._lookup_ple_raw(batch_toks_2d, slot_ids=slot_ids),
          slot_positions, return_logits=return_logits, slot_ids=slot_ids,
        )
        self._last_ple_wall_s = ple_wall_s
        self._last_post_ple_s = post_ple_s
      else:
        assert jit_single is not None
        t0 = time.perf_counter()
        ple_raw_np = self._lookup_ple_raw(batch_toks_2d, slot_ids=slot_ids)
        t1 = time.perf_counter()
        next_toks, logits_np = runner.step(
          jit_single, emb_np, ple_raw_np, slot_positions, return_logits=return_logits, slot_ids=slot_ids,
        )
        t2 = time.perf_counter()
        self._last_ple_wall_s = t1 - t0
        self._last_post_ple_s = t2 - t1
    else:
      t0 = time.perf_counter()
      meta_arr = np.zeros((B, 4), dtype=np.int32)
      for b, p in enumerate(slot_positions):
        meta_arr[b, 0] = p
        meta_arr[b, 1] = 1 if p >= 0 else 0
        meta_arr[b, 2] = b
        meta_arr[b, 3] = 0
      pos_t = Tensor(meta_arr, dtype=dtypes.int32, device=self.device).realize()
      emb_t = Tensor(emb_np, dtype=dtypes.float32, device=self.device).realize()
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr(slot_ids)
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(toks_i32, dtype=dtypes.int32, device=self.device).realize(),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device).realize(),
        )
        t1 = time.perf_counter()
      else:
        ple_raw_np = self._lookup_ple_raw(batch_toks_2d, slot_ids=slot_ids)
        t1 = time.perf_counter()
        ple_t = (
          Tensor(ple_raw_np.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device).realize()
          if ple_raw_np is not None
          else Tensor.zeros((B * max(self.num_ple_heads, 1), self.ple_row_bytes), dtype=dtypes.uint8, device=self.device).realize()
        )
      hx, final_xn = self._run_layers_static_fused(
        emb_t, ple_t, pos_t, is_prefill_graph=False, final_hc_norm_w=self.final_hc.hc_norm_w, batch_meta=True,
      )
      final_hidden, _ = self._gated_residual_pre(hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn)
      logits = self._lm_head(final_hidden.reshape(B, self.cfg.hidden_size))
      out_toks = Tensor.zeros((B,), dtype=dtypes.int32, device=self.device)
      toks_after = cuda_argmax_batch_f32(logits, out_toks)
      Tensor.realize(toks_after, logits)
      t2 = time.perf_counter()
      self._last_ple_wall_s = t1 - t0
      self._last_post_ple_s = t2 - t1
      next_toks = [int(v) for v in toks_after.numpy().tolist()]
      logits_np = logits.numpy() if return_logits else None

    for b in range(B):
      if active[b]:
        self.seq_positions[b] += 1
        self.token_histories[b].append(int(token_ids[b]))
        self._slot_mtp_synced_pos[b] = -1
        self._invalidate_slot_last_hx(b)
    self.seq_pos = self.seq_positions[0]
    return next_toks, logits_np

  def generate_batch_greedy(
    self,
    prompts: list[list[int]],
    max_new_tokens: int = 128,
    stop_ids: set[int] | None = None,
    ignore_eos: bool = False,
  ) -> dict:
    """Multi-way concurrent greedy generation across B prompts (heterogeneous lengths, overlapped CUDA Graph)."""
    B = len(prompts)
    assert B >= 1 and max_new_tokens > 0 and all(len(p) > 0 for p in prompts)
    stop = set() if ignore_eos else ({self.cfg.eos_token_id, self.cfg.eot_token_id} if stop_ids is None else set(stop_ids))

    self.reset(batch_size=B)
    t_pf0 = time.perf_counter()
    cur_toks: list[int] = []
    for b, p_ids in enumerate(prompts):
      lg = self.prefill_slot(b, p_ids, reset_slot=True)
      cur_toks.append(int(np.argmax(lg.numpy()[0])))
    t_pf1 = time.perf_counter()

    generated: list[list[int]] = [[t] for t in cur_toks]
    active: list[bool] = [(t not in stop) and (self.seq_positions[b] < self.cfg.max_context) for b, t in enumerate(cur_toks)]
    step_times: list[float] = []
    step_active_counts: list[int] = []
    ple_times: list[float] = []
    gpu_times: list[float] = []

    for _ in range(max_new_tokens - 1):
      n_act = sum(active)
      if n_act == 0:
        break
      ts0 = time.perf_counter()
      next_toks, _ = self.decode_batch_greedy(cur_toks, active_mask=active, return_logits=False)
      ts1 = time.perf_counter()
      step_times.append(ts1 - ts0)
      step_active_counts.append(n_act)
      ple_times.append(self._last_ple_wall_s)
      gpu_times.append(self._last_post_ple_s)
      for b in range(B):
        if active[b]:
          nt = int(next_toks[b])
          generated[b].append(nt)
          cur_toks[b] = nt
          if nt in stop or self.seq_positions[b] >= self.cfg.max_context:
            active[b] = False

    pf_s = t_pf1 - t_pf0
    total_pf_toks = sum(len(p) for p in prompts)
    c_entry = self._compact_decode_runners.get(B)
    b_runner = c_entry[0] if c_entry is not None else None
    n_warm = 0
    if b_runner is not None and b_runner.is_captured:
      n_warm = 3 if (len(step_times) > 3 and max(step_times[:3]) > 2.0 * float(np.median(step_times[3:]))) else 0
    steady_times = step_times[n_warm:] if len(step_times) > n_warm else step_times
    steady_acts = step_active_counts[n_warm:] if len(step_active_counts) > n_warm else step_active_counts
    steady_ple = ple_times[n_warm:] if len(ple_times) > n_warm else ple_times
    steady_gpu = gpu_times[n_warm:] if len(gpu_times) > n_warm else gpu_times
    dec_steady_s = sum(steady_times)
    steady_active_toks = sum(steady_acts)

    return {
      "batch_size": B,
      "tokens": generated,
      "prompt_lens": [len(p) for p in prompts],
      "prefill_s": pf_s,
      "prefill_tok_s": total_pf_toks / max(pf_s, 1e-9),
      "decode_steps": len(step_times),
      "decode_steady_steps": len(steady_times),
      "decode_steady_s": dec_steady_s,
      "decode_steady_total_tok_s": steady_active_toks / max(dec_steady_s, 1e-9) if steady_times else 0.0,
      "decode_steady_per_stream_tok_s": (len(steady_times) / max(dec_steady_s, 1e-9)) if steady_times else 0.0,
      "decode_steady_step_ms": (dec_steady_s * 1e3 / len(steady_times)) if steady_times else 0.0,
      "decode_steady_step_med_ms": round(float(np.median(steady_times)) * 1e3, 2) if steady_times else 0.0,
      "decode_steady_ple_ms": (sum(steady_ple) * 1e3 / len(steady_ple)) if steady_ple else 0.0,
      "decode_steady_gpu_ms": (sum(steady_gpu) * 1e3 / len(steady_gpu)) if steady_gpu else 0.0,
      "graph_nodes_pre": b_runner.num_graph_nodes_pre if b_runner is not None else 0,
      "graph_nodes_post": b_runner.num_graph_nodes_post if b_runner is not None else 0,
      "stripped_nodes": b_runner.num_stripped_nodes if b_runner is not None else 0,
    }

  def forward_tokens(self, batch_tokens: list[list[int]], reset: bool = False) -> Tensor:
    B = len(batch_tokens)
    assert B == 1 and len(batch_tokens[0]) > 0
    T = len(batch_tokens[0])
    assert all(len(r) == T for r in batch_tokens)
    assert reset or B == self.batch_size
    base_pos = 0 if reset else self.seq_pos
    assert base_pos + T <= self.cfg.max_context, f"Exceeded max_context={self.cfg.max_context} (pos={base_pos}, T={T})"
    if reset:
      self.reset(B)
    else:
      self.sync_state_slot_to_zero()
      self._ensure_slot_rope_ready(0, base_pos + T)

    if T == 1 and self.use_cuda_graph and self.mtp is None:
      runner = self._ensure_decode_runner()
      tok = int(batch_tokens[0][0])
      emb_np = self._embed_np(np.asarray([[tok]], dtype=np.int64))
      if self.ple_resident_gpu:
        assert self._decode_jit is not None
        ple_prev_arr = self._get_ple_prev_arr([0])
        assert ple_prev_arr is not None
        runner.step_resident(
          self._decode_jit, emb_np, tok, ple_prev_arr, self.seq_pos, return_logits=False, slot_id=0,
        )
      elif self._ple_split_idx is not None:
        assert self._decode_jit_pre is not None and self._decode_jit_post is not None
        runner.step_overlapped(
          self._decode_jit_pre, self._decode_jit_post, emb_np,
          lambda: self._lookup_ple_raw([[tok]]),
          self.seq_pos, return_logits=False,
        )
      else:
        assert self._decode_jit is not None
        ple_raw_np = self._lookup_ple_raw([[tok]])
        runner.step(self._decode_jit, emb_np, ple_raw_np, self.seq_pos, return_logits=False)
      self.seq_pos += 1
      self.seq_positions[0] = self.seq_pos
      self.token_histories[0].append(tok)
      self._invalidate_slot_last_hx(0)
      return runner.logits_buf

    if self.use_cuda_graph:
      pf_runner, pf_jit, head_jit = self._ensure_prefill_runner()
      chunk = self.prefill_chunk_size
      slot = 0
      def _maybe_sync_mtp_chunk(off_i: int, end_i: int, n_val: int, start_pos_i: int) -> None:
        if self.mtp is None:
          return
        assert pf_runner.chunk_hx_buf is not None
        mtp_valid = (n_val - 1) if (end_i >= T) else n_val
        if mtp_valid > 0:
          next_pad = np.zeros((chunk,), dtype=np.int32)
          next_pad[:mtp_valid] = batch_tokens[0][off_i + 1:off_i + 1 + mtp_valid]
          self._mtp_prefill_kv(
            next_pad, pf_runner.chunk_hx_buf, start_pos=start_pos_i, mtp_valid=mtp_valid, sync=False,
          )

      if self.ple_resident_gpu:
        for off in range(0, T, chunk):
          end = min(T, off + chunk)
          sub_toks = batch_tokens[0][off:end]
          n_valid = len(sub_toks)
          start_pos_i = self.seq_pos
          emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
          ple_prev_arr = self._get_ple_prev_arr([0])
          assert ple_prev_arr is not None
          toks_np = np.asarray(sub_toks, dtype=np.int32).reshape(1, n_valid)
          pf_runner.stage_slot_resident(
            slot, emb_np, toks_np, ple_prev_arr, start_pos=start_pos_i, n_valid=n_valid, slot_id=0,
          )
          pf_runner.launch_slot(pf_jit, slot)
          _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i)
          self.seq_pos += n_valid
          self.token_histories[0].extend(sub_toks)
          slot ^= 1
      elif self.ple_storage is not None and self.ple_meta is not None and T > chunk:
        n_prev = len(self.ple_meta["multipliers"]) - 1
        hist_cur = list(self.token_histories[0][-n_prev:]) if n_prev > 0 else []
        chunk_rids: list[np.ndarray] = []
        for off in range(0, T, chunk):
          sub = batch_tokens[0][off:min(T, off + chunk)]
          rids = batch_row_ids(
            [sub], [hist_cur],
            eos=self.ple_meta["eos"], multipliers=self.ple_meta["multipliers"],
            sizes=self.ple_meta["sizes"], offsets=self.ple_meta["offsets"],
          )
          chunk_rids.append(rids)
          if n_prev > 0:
            hist_cur = (hist_cur + sub)[-n_prev:]
        with PLEPrefetcher(self.ple_storage, chunk_rids, max_ahead=2) as prefetcher:
          for off in range(0, T, chunk):
            end = min(T, off + chunk)
            sub_toks = batch_tokens[0][off:end]
            n_valid = len(sub_toks)
            start_pos_i = self.seq_pos
            emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
            ple_raw_np = prefetcher.next()
            pf_runner.stage_slot(slot, emb_np, ple_raw_np, start_pos=start_pos_i, n_valid=n_valid)
            pf_runner.launch_slot(pf_jit, slot)
            _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i)
            self.seq_pos += n_valid
            self.token_histories[0].extend(sub_toks)
            slot ^= 1
      else:
        for off in range(0, T, chunk):
          end = min(T, off + chunk)
          sub_toks = batch_tokens[0][off:end]
          n_valid = len(sub_toks)
          start_pos_i = self.seq_pos
          emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
          ple_raw_np = self._lookup_ple_raw([sub_toks])
          pf_runner.stage_slot(slot, emb_np, ple_raw_np, start_pos=start_pos_i, n_valid=n_valid)
          pf_runner.launch_slot(pf_jit, slot)
          _maybe_sync_mtp_chunk(off, end, n_valid, start_pos_i)
          self.seq_pos += n_valid
          self.token_histories[0].extend(sub_toks)
          slot ^= 1
      self.seq_positions[0] = self.seq_pos
      was_in_flight = pf_runner._in_flight
      last_hx = pf_runner.sync()
      if self.mtp is not None and not was_in_flight:
        self._sync_cuda_safe()
      if self.mtp is not None:
        hx_np = last_hx.numpy().reshape(-1).copy()
        self._last_hyper_x = hx_np
        self._slot_last_hyper_x[0] = hx_np
        self._slot_mtp_synced_pos[0] = self.seq_positions[0] - 1
      return head_jit(last_hx)

    logits: Tensor | None = None
    last_hx_eager: Tensor | None = None
    for idx_t, tok in enumerate(batch_tokens[0]):
      pos_arr = np.array([self.seq_pos, 1, 0, 0], dtype=np.int32)
      self._prefill_pos_buf.assign(Tensor(pos_arr, dtype=dtypes.int32, device=self.device)).realize()
      emb_t = Tensor(self._embed_np(np.asarray([[tok]], dtype=np.int64)), dtype=dtypes.float32, device=self.device)
      if self.ple_resident_gpu:
        ple_prev_arr = self._get_ple_prev_arr([0])
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          Tensor(np.array([[int(tok)]], dtype=np.int32), dtype=dtypes.int32, device=self.device),
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device),
        )
      else:
        ple_raw = self._lookup_ple_raw([[tok]])
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      hx = self._run_layers_static(emb_t, ple_t, self._prefill_pos_buf, is_prefill_graph=False)
      last_hx_eager = hx
      if self.mtp is not None and idx_t + 1 < T:
        next_pad = np.array([batch_tokens[0][idx_t + 1]], dtype=np.int32)
        self._mtp_prefill_kv(next_pad, hx, start_pos=self.seq_pos, mtp_valid=1)
      self.seq_pos += 1
      self.seq_positions[0] = self.seq_pos
      self.token_histories[0].append(int(tok))
      logits = self._head_body(hx)
    if self.mtp is not None and last_hx_eager is not None:
      hx_np = last_hx_eager.numpy().reshape(-1).copy()
      self._last_hyper_x = hx_np
      self._slot_last_hyper_x[0] = hx_np
      self._slot_mtp_synced_pos[0] = self.seq_positions[0] - 1
    assert logits is not None
    return logits

  def generate_greedy(self, prompt_tokens: list[int], max_new_tokens: int = 128,
                      stop_ids: set[int] | None = None) -> dict:
    assert len(prompt_tokens) > 0 and max_new_tokens > 0
    stop = {self.cfg.eos_token_id, self.cfg.eot_token_id} if stop_ids is None else set(stop_ids)

    t_pf0 = time.perf_counter()
    logits = self.forward_tokens([prompt_tokens], reset=True)
    next_tok = int(np.argmax(logits.numpy()[0]))
    t_pf1 = time.perf_counter()

    generated: list[int] = [next_tok]
    step_times: list[float] = []
    ple_times: list[float] = []
    gpu_times: list[float] = []
    if next_tok not in stop:
      for _ in range(max_new_tokens - 1):
        ts0 = time.perf_counter()
        if self.use_cuda_graph and self.batch_size == 1:
          next_tok = self.decode_token_greedy(next_tok)
          ple_times.append(self._last_ple_wall_s)
          gpu_times.append(self._last_post_ple_s)
        else:
          lg = self.forward_tokens([[next_tok]], reset=False)
          next_tok = int(np.argmax(lg.numpy()[0]))
          ple_times.append(0.0)
          gpu_times.append(time.perf_counter() - ts0)
        ts1 = time.perf_counter()
        step_times.append(ts1 - ts0)
        generated.append(next_tok)
        if next_tok in stop:
          break

    pf_s = t_pf1 - t_pf0
    dec_all_s = sum(step_times)
    n_warm = 0
    if self._decode_runner is not None and self._decode_runner.is_captured:
      n_warm = 3 if (len(step_times) > 3 and max(step_times[:3]) > 2.0 * float(np.median(step_times[3:]))) else 0
    steady_times = step_times[n_warm:] if len(step_times) > n_warm else step_times
    steady_ple = ple_times[n_warm:] if len(ple_times) > n_warm else ple_times
    steady_gpu = gpu_times[n_warm:] if len(gpu_times) > n_warm else gpu_times
    dec_steady_s = sum(steady_times)

    return {
      "tokens": generated,
      "prompt_len": len(prompt_tokens),
      "prefill_s": pf_s,
      "prefill_tok_s": len(prompt_tokens) / max(pf_s, 1e-9),
      "prefill_graph_nodes": self._prefill_runner.num_graph_nodes if self._prefill_runner is not None else 0,
      "decode_steps": len(step_times),
      "decode_all_s": dec_all_s,
      "decode_all_tok_s": len(step_times) / max(dec_all_s, 1e-9) if step_times else 0.0,
      "decode_steady_steps": len(steady_times),
      "decode_steady_s": dec_steady_s,
      "decode_steady_tok_s": len(steady_times) / max(dec_steady_s, 1e-9) if steady_times else 0.0,
      "decode_steady_ple_ms": (sum(steady_ple) * 1e3 / len(steady_ple)) if steady_ple else 0.0,
      "decode_steady_gpu_ms": (sum(steady_gpu) * 1e3 / len(steady_gpu)) if steady_gpu else 0.0,
      "decode_steady_gpu_med_ms": round(float(np.median(steady_gpu)) * 1e3, 2) if steady_gpu else 0.0,
      "overlap": (self._ple_split_idx is not None and not self.ple_resident_gpu),
      "graph_nodes_pre": self._decode_runner.num_graph_nodes_pre if self._decode_runner is not None else 0,
      "graph_nodes_post": self._decode_runner.num_graph_nodes_post if self._decode_runner is not None else 0,
      "stripped_nodes": self._decode_runner.num_stripped_nodes if self._decode_runner is not None else 0,
    }

  def seed_mtp(self, first_tok: int) -> None:
    """Seed slot 0 for MTP immediately after prompt prefill with first predicted token."""
    if self._slot_last_hyper_x[0] is None and self._last_hyper_x is not None:
      self._slot_last_hyper_x[0] = self._last_hyper_x
    self.seed_mtp_slot(0, first_tok)

  def mtp_decode_step(
    self,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seen_tokens: set[int] | None = None,
    rng: np.random.Generator | None = None,
  ) -> tuple[list[int], int, dict[str, float]]:
    """Run one 3-graph overlapped K-draft + T_v-verify lossless MTP step on slot 0."""
    self.flush_pending_gdn_commit(sync=False)
    params = {
      0: {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repetition_penalty": repetition_penalty,
        "presence_penalty": presence_penalty,
        "seen_tokens": seen_tokens,
        "rng": rng,
      },
    }
    emitted_by_slot, acc_by_slot, timing = self.mtp_decode_batch_step([0], params_by_slot=params)
    return emitted_by_slot[0], acc_by_slot[0], timing

  def seed_mtp_slot(self, slot: int, first_tok: int) -> None:
    """Seed any cache slot (0..batch_size-1) for Multi-Way Batched MTP immediately after prefill."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    assert self.mtp is not None and self.mtp_v_hyper_x_slots is not None
    assert 0 <= slot < self.batch_size
    hx = self._slot_last_hyper_x[slot]
    assert hx is not None, f"Slot {slot} has no saved last_hyper_x; run prefill_slot(..., sync_mtp=True) first"

    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    hx_arr = np.ascontiguousarray(hx, dtype=np.float32).reshape(-1)
    hyper_dim = self.cfg.hc_count * self.cfg.hidden_size
    assert hx_arr.size == hyper_dim
    row_bytes = self.t_v * hyper_dim * 4
    dst_ptr = int(self.mtp_v_hyper_x_slots.uop.buffer._buf) + slot * row_bytes
    check(cuda.cuMemcpyHtoDAsync_v2(dst_ptr, hx_arr.ctypes.data, hx_arr.nbytes, stream))
    check(cuda.cuStreamSynchronize(stream))

    self._mtp_slots[slot] = 0
    self._mtp_base_positions[slot] = max(int(self.seq_positions[slot]) - 1, 0)
    self._mtp_prev_emitted_slots[slot] = [int(first_tok)]
    self._mtp_active_slots[slot] = True

  def mtp_decode_batch_step(
    self,
    slot_ids: list[int],
    params_by_slot: dict[int, dict[str, Any]] | None = None,
  ) -> tuple[dict[int, list[int]], dict[int, int], dict[str, float]]:
    """Run one 3-graph overlapped Multi-Way Batched MTP step across any subset of active slots."""
    self.flush_pending_gdn_commit(sync=False)
    assert self.mtp is not None and self.mtp_v_hyper_x_slots is not None
    n_act = len(slot_ids)
    assert 1 <= n_act <= self.batch_size
    for sid in slot_ids:
      assert 0 <= sid < self.batch_size and self._mtp_active_slots[sid], f"Slot {sid} is not MTP-seeded"
      assert self.seq_positions[sid] + self.t_v <= self.cfg.max_context, (
        f"Slot {sid} exceeded max_context={self.cfg.max_context}"
      )
      self._ensure_slot_rope_ready(sid, int(self.seq_positions[sid]) + self.t_v)

    if n_act == 1:
      b_eff = 1
    elif n_act == 2 and self.batch_size >= 2:
      b_eff = 2
    else:
      b_eff = self.batch_size

    runner, draft_jit, vpre_jit, vpost_jit = self._ensure_batch_mtp_runner(b_eff)
    padded_sids = [int(s) for s in slot_ids] + [0] * (b_eff - n_act)
    padded_pos = [int(self.seq_positions[s]) for s in slot_ids] + [-1] * (b_eff - n_act)
    padded_prev = [int(self._mtp_slots[s]) for s in slot_ids] + [0] * (b_eff - n_act)
    padded_mbase = [int(self._mtp_base_positions[s]) for s in slot_ids] + [0] * (b_eff - n_act)
    padded_pe = [list(self._mtp_prev_emitted_slots[s]) for s in slot_ids] + [[0]] * (b_eff - n_act)

    cand, topv, topi, timing = runner.step(
      draft_jit, vpre_jit, vpost_jit,
      vhx_slots_gpu=self.mtp_v_hyper_x_slots,
      slot_ids=padded_sids,
      seq_positions=padded_pos,
      prev_slots=padded_prev,
      mtp_base_positions=padded_mbase,
      prev_emitted_list=padded_pe,
      ple_lookup_fn=None if self.ple_resident_gpu else lambda cand_arr: self._lookup_ple_raw(cand_arr.tolist(), slot_ids=padded_sids),
      ple_prev_arr=self._get_ple_prev_arr(padded_sids) if self.ple_resident_gpu else None,
    )

    v_logits_full: np.ndarray | None = None
    emitted_by_slot: dict[int, list[int]] = {}
    acc_by_slot: dict[int, int] = {}
    params_map = params_by_slot or {}

    for r, sid in enumerate(slot_ids):
      p = params_map.get(sid) or {}
      temperature, alt_temp, in_thinking, think_close_id, think_open_id = _extract_temp_switch(p)
      top_p = float(p.get("top_p", 1.0))
      top_k = int(p.get("top_k", 0))
      min_p = float(p.get("min_p", 0.0))
      rep_pen = float(p.get("repetition_penalty", 1.0))
      pres_pen = float(p.get("presence_penalty", 0.0))
      seen_tokens = p.get("seen_tokens")
      rng = p.get("rng")

      has_switch = (alt_temp != temperature) and (think_close_id is not None or think_open_id is not None)
      any_samp = (temperature > 0.0) or (has_switch and alt_temp > 0.0)
      no_penalties = (rep_pen == 1.0) and (pres_pen == 0.0)
      if (not any_samp) and no_penalties:
        n_acc = 0
        for k in range(self.mtp_k):
          if int(cand[r, k + 1]) == int(topi[r, k, 0]):
            n_acc += 1
          else:
            break
        emitted = [int(topi[r, j, 0]) for j in range(n_acc + 1)]
      elif any_samp and no_penalties and 1 <= top_k <= runner.top_k_out:
        if rng is None:
          rng = np.random.default_rng()
        n_acc = 0
        emitted = []
        rejected = False
        cur_thk = in_thinking
        for k in range(self.mtp_k):
          d_id = int(cand[r, k + 1])
          cur_temp = temperature if (not has_switch or cur_thk == in_thinking) else alt_temp
          if cur_temp <= 0.0:
            t_pred = int(topi[r, k, 0])
            emitted.append(t_pred)
            if t_pred == d_id:
              n_acc += 1
              if has_switch:
                cur_thk = _next_in_thinking(cur_thk, d_id, think_close_id, think_open_id)
            else:
              rejected = True
              break
            continue
          idx_k, probs_k = _filtered_distribution_from_topk(
            topv[r, k], topi[r, k],
            temperature=cur_temp, top_p=top_p, top_k=top_k, min_p=min_p,
          )
          pos_arr = np.flatnonzero(idx_k == d_id)
          p_d = float(probs_k[pos_arr[0]]) if pos_arr.size > 0 else 0.0
          if float(rng.random()) < p_d:
            emitted.append(d_id)
            n_acc += 1
            if has_switch:
              cur_thk = _next_in_thinking(cur_thk, d_id, think_close_id, think_open_id)
          else:
            if pos_arr.size > 0:
              probs_k = probs_k.copy()
              probs_k[pos_arr[0]] = 0.0
              s_rem = float(np.sum(probs_k))
              if s_rem > 1e-12:
                probs_k /= s_rem
              else:
                probs_k[pos_arr[0]] = 1.0
            corr = int(idx_k[int(rng.choice(idx_k.size, p=probs_k))])
            emitted.append(corr)
            rejected = True
            break
        if not rejected:
          cur_temp_b = temperature if (not has_switch or cur_thk == in_thinking) else alt_temp
          if cur_temp_b <= 0.0:
            bonus = int(topi[r, self.mtp_k, 0])
          else:
            bonus = sample_from_topk(
              topv[r, self.mtp_k], topi[r, self.mtp_k],
              temperature=cur_temp_b, top_p=top_p, top_k=top_k, min_p=min_p, rng=rng,
            )
          emitted.append(bonus)
      else:
        if v_logits_full is None:
          v_logits_full = runner.read_vlogits()
        if any_samp and rng is None:
          rng = np.random.default_rng()
        local_seen = set(seen_tokens) if seen_tokens is not None else None
        n_acc = 0
        emitted = []
        rejected = False
        cur_thk = in_thinking
        for k in range(self.mtp_k):
          d_id = int(cand[r, k + 1])
          cur_temp = temperature if (not has_switch or cur_thk == in_thinking) else alt_temp
          idx_k, probs_k = _filtered_distribution(
            v_logits_full[r, k], temperature=cur_temp, top_p=top_p, top_k=top_k, min_p=min_p,
            repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=local_seen,
          )
          if cur_temp <= 0.0:
            t_pred = int(idx_k[0])
            emitted.append(t_pred)
            if t_pred == d_id:
              n_acc += 1
              if local_seen is not None:
                local_seen.add(d_id)
              if has_switch:
                cur_thk = _next_in_thinking(cur_thk, d_id, think_close_id, think_open_id)
            else:
              rejected = True
              break
            continue
          pos_arr = np.flatnonzero(idx_k == d_id)
          p_d = float(probs_k[pos_arr[0]]) if pos_arr.size > 0 else 0.0
          if float(rng.random()) < p_d:
            emitted.append(d_id)
            n_acc += 1
            if local_seen is not None:
              local_seen.add(d_id)
            if has_switch:
              cur_thk = _next_in_thinking(cur_thk, d_id, think_close_id, think_open_id)
          else:
            if pos_arr.size > 0:
              probs_k = probs_k.copy()
              probs_k[pos_arr[0]] = 0.0
              s_rem = float(np.sum(probs_k))
              if s_rem > 1e-12:
                probs_k /= s_rem
              else:
                probs_k[pos_arr[0]] = 1.0
            corr = int(idx_k[int(rng.choice(idx_k.size, p=probs_k))])
            emitted.append(corr)
            rejected = True
            break
        if not rejected:
          cur_temp_b = temperature if (not has_switch or cur_thk == in_thinking) else alt_temp
          bonus = sample_logits(
            v_logits_full[r, self.mtp_k], temperature=cur_temp_b, top_p=top_p, top_k=top_k, min_p=min_p,
            repetition_penalty=rep_pen, presence_penalty=pres_pen, seen_tokens=local_seen, rng=rng,
          )
          emitted.append(bonus)

      prev_seq_pos = int(self.seq_positions[sid])
      self.token_histories[sid].extend(int(cand[r, j]) for j in range(n_acc + 1))
      self.seq_positions[sid] = prev_seq_pos + n_acc + 1
      self._mtp_slots[sid] = n_acc
      self._mtp_base_positions[sid] = prev_seq_pos
      self._mtp_prev_emitted_slots[sid] = emitted
      self._slot_mtp_synced_pos[sid] = -1
      self._invalidate_slot_last_hx(sid)
      if sid == 0:
        self.seq_pos = self.seq_positions[0]
      emitted_by_slot[sid] = emitted
      acc_by_slot[sid] = n_acc

    return emitted_by_slot, acc_by_slot, timing

  def _ensure_ckpt_pinned_buf(self, min_bytes: int = 0) -> np.ndarray:
    """Allocate the reusable pinned host staging buffer (strictly capped at self._ckpt_pin_cap)."""
    cap = int(self._ckpt_pin_cap)
    want = min(max(int(min_bytes), int(self._ckpt_pin_default_bytes), 4096), cap)
    want = min(((want + 4095) // 4096) * 4096, cap)
    if self._ckpt_pin_u8 is None or self._ckpt_pin_u8.nbytes < want:
      dev = Device[self.device]
      if self._ckpt_pin_ptr is not None:
        self._sync_cuda_safe()
        _free_pinned_ptr(dev, self._ckpt_pin_ptr)
        self._ckpt_pin_ptr = None
        self._ckpt_pin_u8 = None
      self._ckpt_pin_u8, self._ckpt_pin_ptr = _alloc_pinned_np(dev, (want,), np.uint8)
    return self._ckpt_pin_u8

  def estimate_slot_checkpoint_bytes(self, slot: int) -> int:
    """Compute exact host byte size of capture_slot_checkpoint(slot) without allocating or DMAing."""
    assert 0 <= slot < self.batch_size
    pos = int(self.seq_positions[slot])
    if pos <= 0:
      return 0
    cfg = self.cfg
    cr = cfg.indexer_compress_ratio
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    idx_hd = cfg.indexer_head_dim
    n_blks = pos // cr
    tail = pos % cr
    nbytes = 0

    last_hx = self._slot_last_hyper_x[slot]
    if last_hx is not None:
      nbytes += int(last_hx.nbytes)

    gdn_conv_len = cfg.linear_conv_kernel_dim - 1
    ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
    for st in self.gdn_conv_states.values():
      nbytes += gdn_conv_len * int(st.shape[2]) * 4
    for st in self.gdn_rec_states.values():
      elems = 1
      for d in st.shape[1:]:
        elems *= int(d)
      nbytes += elems * 4
    for st in self.ple_conv_states.values():
      nbytes += ple_conv_len * int(st.shape[2]) * 4

    n_qsa = len(self.kv_k_caches)
    kv_tok_bytes = (hd // 2 + hd // 16) if self.kv_format == "nvfp4" else (hd * 2)
    if n_qsa > 0:
      per_qsa = 2 * h_kv * pos * kv_tok_bytes + n_blks * idx_hd * 2 + tail * idx_hd * 2
      nbytes += n_qsa * per_qsa

    has_mtp = (
      self.mtp is not None
      and self.mtp_kv_k is not None
      and self.mtp_kv_v is not None
      and self.mtp_idx_k_blk is not None
      and self.mtp_idx_k_ring is not None
      and self._slot_mtp_synced_pos[slot] == pos - 1
      and last_hx is not None
    )
    if has_mtp:
      mtp_pos = pos - 1
      mtp_blks = mtp_pos // cr
      mtp_tail = mtp_pos % cr
      nbytes += 2 * h_kv * mtp_pos * kv_tok_bytes + mtp_blks * idx_hd * 2 + mtp_tail * idx_hd * 2

    if (
      self.dflash2 is not None
      and slot < self.dflash2.max_batch
      and self.dflash2.ring_end[slot] == pos
    ):
      df = self.dflash2
      ring_rows = pos if (pos < df.win and df.ring_from[slot] == 0) else df.win
      nbytes += df.n_layers * 2 * ring_rows * df.kv_heads * df.head_dim * 2

    if slot < len(self._slot_rope_dirty) and self._slot_rope_dirty[slot]:
      nbytes += 2 * min(pos, max(tail, 1)) * cfg.rope_dim * 4

    return nbytes

  def capture_slot_checkpoint(self, slot: int, *, max_bytes: int | None = None) -> PrefixCheckpoint | None:
    """Capture a bit-exact host PrefixCheckpoint of `slot`'s GDN, PLE, QSA KV/idx, and optional MTP KV state."""
    assert _cuda is not None and _cuda_check is not None, "CUDA runtime is required for checkpoint capture"

    assert 0 <= slot < self.batch_size
    pos = int(self.seq_positions[slot])
    assert pos > 0 and len(self.token_histories[slot]) == pos
    if max_bytes is not None and self.estimate_slot_checkpoint_bytes(slot) > int(max_bytes):
      return None
    self.flush_pending_gdn_commit(sync=False)

    if self._mtp_active_slots[slot] and self._mtp_slots[slot] > 0:
      phys = self.batch_size + slot * (self.t_v - 1) + (int(self._mtp_slots[slot]) - 1)
    else:
      phys = slot

    dev = Device[self.device]
    stream = dev.streams[0]
    _cuda_check(_cuda.cuCtxSetCurrent(dev.context))

    cfg = self.cfg
    cr = cfg.indexer_compress_ratio
    max_ctx = cfg.max_context
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    idx_hd = cfg.indexer_head_dim
    max_blocks = max_ctx // cr
    n_blks = pos // cr
    tail = pos % cr
    nbytes = 0

    pin_u8 = self._ensure_ckpt_pinned_buf()
    pin_cap = int(pin_u8.nbytes)
    pin_base = int(pin_u8.ctypes.data)
    pin_off = 0
    dma_in_flight = False
    pending: list[tuple[np.ndarray, int, int, int]] = []

    def _flush_d2h() -> None:
      nonlocal pin_off, dma_in_flight
      if not pending:
        return
      _cuda_check(_cuda.cuStreamSynchronize(stream))
      dma_in_flight = False
      for dst_u8, dst_off, off, nb in pending:
        dst_u8[dst_off:dst_off + nb] = pin_u8[off:off + nb]
      pending.clear()
      pin_off = 0

    def _enqueue_d2h(src_gpu_ptr: int, dst_arr: np.ndarray) -> None:
      nonlocal pin_off, dma_in_flight
      nb_total = int(dst_arr.nbytes)
      if nb_total == 0:
        return
      dst_u8 = dst_arr.view(np.uint8).reshape(-1)
      pos_b = 0
      while pos_b < nb_total:
        rem = nb_total - pos_b
        avail = pin_cap - pin_off
        if avail <= 0 or (rem <= pin_cap and rem > avail):
          _flush_d2h()
          avail = pin_cap
        chunk = min(rem, avail)
        _cuda_check(_cuda.cuMemcpyDtoHAsync_v2(pin_base + pin_off, src_gpu_ptr + pos_b, chunk, stream))
        dma_in_flight = True
        pending.append((dst_u8, pos_b, pin_off, chunk))
        pin_off = (pin_off + chunk + 255) & ~255
        pos_b += chunk

    gdn_conv: dict[int, np.ndarray] = {}
    gdn_rec: dict[int, np.ndarray] = {}
    ple_conv: dict[int, np.ndarray] = {}
    kv_k: dict[int, np.ndarray] = {}
    kv_v: dict[int, np.ndarray] = {}
    kv_k_scales: dict[int, np.ndarray] | None = {} if self.kv_format == "nvfp4" else None
    kv_v_scales: dict[int, np.ndarray] | None = {} if self.kv_format == "nvfp4" else None
    idx_k_blk: dict[int, np.ndarray] = {}
    idx_k_ring_tail: dict[int, np.ndarray] = {}
    mtp_kv_k_arr: np.ndarray | None = None
    mtp_kv_v_arr: np.ndarray | None = None
    mtp_kv_ks_arr: np.ndarray | None = None
    mtp_kv_vs_arr: np.ndarray | None = None
    mtp_blk_arr: np.ndarray | None = None
    mtp_ring_arr: np.ndarray | None = None
    last_hx = self._slot_last_hyper_x[slot].copy() if self._slot_last_hyper_x[slot] is not None else None
    if last_hx is not None:
      nbytes += last_hx.nbytes
    df2_ring_arr: np.ndarray | None = None
    df2_ring_from = 0
    df2_ring_end = 0
    rope_dirty = bool(slot < len(self._slot_rope_dirty) and self._slot_rope_dirty[slot])
    rope_delta = int(self._slot_rope_deltas[slot]) if rope_dirty else 0
    rope_tail_cos: np.ndarray | None = None
    rope_tail_sin: np.ndarray | None = None

    gdn_conv_len = cfg.linear_conv_kernel_dim - 1
    ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size

    def _enqueue_ring_d2h(st: Tensor, s_len: int) -> np.ndarray:
      ring_sz = int(st.shape[1])
      c_dim = int(st.shape[2])
      arr = np.zeros((s_len, c_dim), dtype=np.float32)
      n_valid = min(pos, s_len)
      if n_valid > 0:
        r_start = (pos - n_valid) % ring_sz
        first = min(n_valid, ring_sz - r_start)
        slot_base = int(st.uop.buffer._buf) + slot * ring_sz * c_dim * 4
        row_bytes_f = c_dim * 4
        _enqueue_d2h(slot_base + r_start * row_bytes_f, arr[s_len - n_valid : s_len - n_valid + first])
        rem = n_valid - first
        if rem > 0:
          _enqueue_d2h(slot_base, arr[s_len - rem : s_len])
      return arr

    try:
      for li, st in self.gdn_conv_states.items():
        arr = _enqueue_ring_d2h(st, gdn_conv_len)
        gdn_conv[li] = arr
        nbytes += arr.nbytes

      for li, st in self.gdn_rec_states.items():
        row_shape = tuple(int(d) for d in st.shape[1:])
        arr = np.empty(row_shape, dtype=np.float32)
        rec_phys = slot if (int(st.shape[0]) <= self.batch_size or self._dflash2_active_slots[slot]) else phys
        _enqueue_d2h(int(st.uop.buffer._buf) + rec_phys * arr.nbytes, arr)
        gdn_rec[li] = arr
        nbytes += arr.nbytes

      for li, st in self.ple_conv_states.items():
        arr = _enqueue_ring_d2h(st, ple_conv_len)
        ple_conv[li] = arr
        nbytes += arr.nbytes

      is_nvfp4_kv = (self.kv_format == "nvfp4")
      head_stride_bytes = max_ctx * (hd // 2) if is_nvfp4_kv else max_ctx * hd * 2
      sc_head_stride_bytes = max_ctx * (hd // 16)
      for li, kc in self.kv_k_caches.items():
        vc = self.kv_v_caches[li]
        k_arr = np.empty((h_kv, pos, hd // 2 if is_nvfp4_kv else hd), dtype=(np.uint8 if is_nvfp4_kv else np.float16))
        v_arr = np.empty((h_kv, pos, hd // 2 if is_nvfp4_kv else hd), dtype=(np.uint8 if is_nvfp4_kv else np.float16))
        k_base = int(kc.uop.buffer._buf)
        v_base = int(vc.uop.buffer._buf)
        for h in range(h_kv):
          off_b = (slot * h_kv + h) * head_stride_bytes
          _enqueue_d2h(k_base + off_b, k_arr[h])
          _enqueue_d2h(v_base + off_b, v_arr[h])
        kv_k[li] = k_arr
        kv_v[li] = v_arr
        nbytes += k_arr.nbytes + v_arr.nbytes
        if is_nvfp4_kv:
          assert kv_k_scales is not None and kv_v_scales is not None
          ks_arr = np.empty((h_kv, pos, hd // 16), dtype=np.uint8)
          vs_arr = np.empty((h_kv, pos, hd // 16), dtype=np.uint8)
          ks_base = int(self.kv_k_scales[li].uop.buffer._buf)
          vs_base = int(self.kv_v_scales[li].uop.buffer._buf)
          for h in range(h_kv):
            off_s = (slot * h_kv + h) * sc_head_stride_bytes
            _enqueue_d2h(ks_base + off_s, ks_arr[h])
            _enqueue_d2h(vs_base + off_s, vs_arr[h])
          kv_k_scales[li] = ks_arr
          kv_v_scales[li] = vs_arr
          nbytes += ks_arr.nbytes + vs_arr.nbytes

        bc = self.idx_k_blk_caches[li]
        b_arr = np.empty((n_blks, idx_hd), dtype=np.float16)
        if n_blks > 0:
          b_off = slot * max_blocks * idx_hd * 2
          _enqueue_d2h(int(bc.uop.buffer._buf) + b_off, b_arr)
        idx_k_blk[li] = b_arr
        nbytes += b_arr.nbytes

        rc = self.idx_k_rings[li]
        ring_size = int(rc.shape[1])
        r_arr = np.empty((tail, idx_hd), dtype=np.float16)
        if tail > 0:
          r0 = (pos - tail) % ring_size
          r_off = (slot * ring_size + r0) * idx_hd * 2
          _enqueue_d2h(int(rc.uop.buffer._buf) + r_off, r_arr)
        idx_k_ring_tail[li] = r_arr
        nbytes += r_arr.nbytes

      has_mtp = (
        self.mtp is not None
        and self.mtp_kv_k is not None
        and self.mtp_kv_v is not None
        and self.mtp_idx_k_blk is not None
        and self.mtp_idx_k_ring is not None
        and self._slot_mtp_synced_pos[slot] == pos - 1
        and last_hx is not None
      )
      if has_mtp:
        assert self.mtp_kv_k is not None and self.mtp_kv_v is not None
        assert self.mtp_idx_k_blk is not None and self.mtp_idx_k_ring is not None
        mtp_pos = pos - 1
        mtp_blks = mtp_pos // cr
        mtp_tail = mtp_pos % cr
        mtp_kv_k_arr = np.empty((h_kv, mtp_pos, hd // 2 if is_nvfp4_kv else hd), dtype=(np.uint8 if is_nvfp4_kv else np.float16))
        mtp_kv_v_arr = np.empty((h_kv, mtp_pos, hd // 2 if is_nvfp4_kv else hd), dtype=(np.uint8 if is_nvfp4_kv else np.float16))
        if mtp_pos > 0:
          mk_base = int(self.mtp_kv_k.uop.buffer._buf)
          mv_base = int(self.mtp_kv_v.uop.buffer._buf)
          for h in range(h_kv):
            off_b = (slot * h_kv + h) * head_stride_bytes
            _enqueue_d2h(mk_base + off_b, mtp_kv_k_arr[h])
            _enqueue_d2h(mv_base + off_b, mtp_kv_v_arr[h])
        if is_nvfp4_kv:
          assert self.mtp_kv_k_scales is not None and self.mtp_kv_v_scales is not None
          mtp_kv_ks_arr = np.empty((h_kv, mtp_pos, hd // 16), dtype=np.uint8)
          mtp_kv_vs_arr = np.empty((h_kv, mtp_pos, hd // 16), dtype=np.uint8)
          if mtp_pos > 0:
            mks_base = int(self.mtp_kv_k_scales.uop.buffer._buf)
            mvs_base = int(self.mtp_kv_v_scales.uop.buffer._buf)
            for h in range(h_kv):
              off_s = (slot * h_kv + h) * sc_head_stride_bytes
              _enqueue_d2h(mks_base + off_s, mtp_kv_ks_arr[h])
              _enqueue_d2h(mvs_base + off_s, mtp_kv_vs_arr[h])
          nbytes += mtp_kv_ks_arr.nbytes + mtp_kv_vs_arr.nbytes
        mtp_blk_arr = np.empty((mtp_blks, idx_hd), dtype=np.float16)
        if mtp_blks > 0:
          mb_off = slot * max_blocks * idx_hd * 2
          _enqueue_d2h(int(self.mtp_idx_k_blk.uop.buffer._buf) + mb_off, mtp_blk_arr)
        m_ring_size = int(self.mtp_idx_k_ring.shape[1])
        mtp_ring_arr = np.empty((mtp_tail, idx_hd), dtype=np.float16)
        if mtp_tail > 0:
          mr0 = (mtp_pos - mtp_tail) % m_ring_size
          mr_off = (slot * m_ring_size + mr0) * idx_hd * 2
          _enqueue_d2h(int(self.mtp_idx_k_ring.uop.buffer._buf) + mr_off, mtp_ring_arr)
        nbytes += mtp_kv_k_arr.nbytes + mtp_kv_v_arr.nbytes + mtp_blk_arr.nbytes + mtp_ring_arr.nbytes

      if (
        self.dflash2 is not None
        and slot < self.dflash2.max_batch
        and self.dflash2.ring_end[slot] == pos
      ):
        df = self.dflash2
        ring_base = int(df.ring_bf16.uop.buffer._buf)
        elem_row_bytes = df.kv_heads * df.head_dim * 2
        kv_plane_bytes = df.win * elem_row_bytes
        slot_bytes = df.n_layers * 2 * kv_plane_bytes
        if pos < df.win and df.ring_from[slot] == 0:
          df2_ring_arr = np.empty((df.n_layers, 2, pos, df.kv_heads, df.head_dim), dtype=np.uint16)
          for li in range(df.n_layers):
            for kv in range(2):
              _enqueue_d2h(ring_base + slot * slot_bytes + (li * 2 + kv) * kv_plane_bytes, df2_ring_arr[li, kv])
        else:
          df2_ring_arr = np.empty((df.n_layers, 2, df.win, df.kv_heads, df.head_dim), dtype=np.uint16)
          _enqueue_d2h(ring_base + slot * slot_bytes, df2_ring_arr)
        df2_ring_from = int(df.ring_from[slot])
        df2_ring_end = int(df.ring_end[slot])
        nbytes += df2_ring_arr.nbytes

      if rope_dirty:
        r_tail_n = min(pos, max(tail, 1))
        rdim = int(cfg.rope_dim)
        rope_tail_cos = np.empty((r_tail_n, rdim), dtype=np.float32)
        rope_tail_sin = np.empty((r_tail_n, rdim), dtype=np.float32)
        rc_base = int(self.rope_cos.uop.buffer._buf)
        rs_base = int(self.rope_sin.uop.buffer._buf)
        row_base = (slot * max_ctx + (pos - r_tail_n)) if self.rope_cos.ndim == 3 else (pos - r_tail_n)
        rope_off_b = row_base * rdim * 4
        _enqueue_d2h(rc_base + rope_off_b, rope_tail_cos)
        _enqueue_d2h(rs_base + rope_off_b, rope_tail_sin)
        nbytes += rope_tail_cos.nbytes + rope_tail_sin.nbytes

      _flush_d2h()
    finally:
      if dma_in_flight:
        try:
          _cuda.cuCtxSetCurrent(dev.context)
          _cuda.cuStreamSynchronize(stream)
        except Exception:
          pass
    return PrefixCheckpoint(
      tokens=tuple(int(t) for t in self.token_histories[slot]),
      gdn_conv=gdn_conv,
      gdn_rec=gdn_rec,
      ple_conv=ple_conv,
      kv_k=kv_k,
      kv_v=kv_v,
      idx_k_blk=idx_k_blk,
      idx_k_ring_tail=idx_k_ring_tail,
      mtp_kv_k=mtp_kv_k_arr,
      mtp_kv_v=mtp_kv_v_arr,
      mtp_idx_k_blk=mtp_blk_arr,
      mtp_idx_k_ring_tail=mtp_ring_arr,
      dflash2_ring_u16=df2_ring_arr,
      dflash2_ring_from=df2_ring_from,
      dflash2_ring_end=df2_ring_end,
      last_hyper_x=last_hx,
      nbytes=nbytes,
      kv_format=self.kv_format,
      kv_k_scales=kv_k_scales,
      kv_v_scales=kv_v_scales,
      mtp_kv_k_scales=mtp_kv_ks_arr,
      mtp_kv_v_scales=mtp_kv_vs_arr,
      rope_delta=rope_delta,
      rope_tail_cos=rope_tail_cos,
      rope_tail_sin=rope_tail_sin,
    )

  def restore_slot_checkpoint(
    self,
    slot: int,
    ckpt: PrefixCheckpoint,
    next_token: int | None = None,
    sync_mtp: bool = True,
    sync_dflash2: bool = False,
  ) -> Tensor | None:
    """Restore a PrefixCheckpoint into `slot` (bit-exact target + optional MTP/DFlash2 KV bridge)."""
    assert _cuda is not None and _cuda_check is not None, "CUDA runtime is required for checkpoint restore"

    assert 0 <= slot < self.batch_size
    assert ckpt.kv_format == self.kv_format, (
      f"PrefixCheckpoint kv_format={ckpt.kv_format!r} does not match model kv_format={self.kv_format!r}"
    )
    self._gdn_pending.pop(slot, None)
    self.flush_pending_gdn_commit(sync=False)
    pos = len(ckpt.tokens)
    assert 0 < pos <= self.cfg.max_context

    self._mtp_slots[slot] = 0
    self._mtp_base_positions[slot] = 0
    self._mtp_prev_emitted_slots[slot] = []
    self._mtp_active_slots[slot] = False
    self._dflash2_active_slots[slot] = False
    if self._slot_rope_dirty[slot]:
      self._reset_slot_rope(slot)
    ckpt_rdelta = int(getattr(ckpt, "rope_delta", 0))
    ckpt_rcos = getattr(ckpt, "rope_tail_cos", None)
    ckpt_rsin = getattr(ckpt, "rope_tail_sin", None)
    if ckpt_rdelta != 0 or ckpt_rcos is not None:
      win_n = min(self.cfg.max_context - pos, 512)
      r_tail_n = int(ckpt_rcos.shape[0]) if (ckpt_rcos is not None and ckpt_rsin is not None) else 0
      if win_n > 0:
        t_cos, t_sin = self._compute_shifted_base_rope(pos + ckpt_rdelta, win_n)
        if r_tail_n > 0:
          cos_c = np.concatenate([np.ascontiguousarray(ckpt_rcos, dtype=np.float32), t_cos], axis=0)
          sin_c = np.concatenate([np.ascontiguousarray(ckpt_rsin, dtype=np.float32), t_sin], axis=0)
          self._write_rope_segment(slot, pos - r_tail_n, cos_c, sin_c)
        else:
          self._write_rope_segment(slot, pos, t_cos, t_sin)
      elif r_tail_n > 0:
        assert ckpt_rcos is not None and ckpt_rsin is not None
        self._write_rope_segment(slot, pos - r_tail_n, ckpt_rcos, ckpt_rsin)
      written_end = pos + win_n
      self._slot_rope_dirty[slot] = True
      self._slot_rope_deltas[slot] = ckpt_rdelta
      self._slot_rope_written_end[slot] = written_end
      self._slot_rope_dirty_end[slot] = max(int(self._slot_rope_dirty_end[slot]), written_end)

    dev = Device[self.device]
    stream = dev.streams[0]
    _cuda_check(_cuda.cuCtxSetCurrent(dev.context))

    cfg = self.cfg
    cr = cfg.indexer_compress_ratio
    max_ctx = cfg.max_context
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    idx_hd = cfg.indexer_head_dim
    max_blocks = max_ctx // cr
    n_blks = pos // cr
    tail = pos % cr

    pin_u8 = self._ensure_ckpt_pinned_buf()
    pin_cap = int(pin_u8.nbytes)
    pin_base = int(pin_u8.ctypes.data)
    pin_off = 0
    dma_in_flight = False

    def _sync_h2d() -> None:
      nonlocal pin_off, dma_in_flight
      if dma_in_flight:
        _cuda_check(_cuda.cuStreamSynchronize(stream))
        dma_in_flight = False
      pin_off = 0

    def _enqueue_h2d(dst_gpu_ptr: int, src_arr: np.ndarray) -> None:
      nonlocal pin_off, dma_in_flight
      src_c = np.ascontiguousarray(src_arr)
      nb_total = int(src_c.nbytes)
      if nb_total == 0:
        return
      src_u8 = src_c.view(np.uint8).reshape(-1)
      pos_b = 0
      while pos_b < nb_total:
        rem = nb_total - pos_b
        avail = pin_cap - pin_off
        if avail <= 0 or (rem <= pin_cap and rem > avail):
          _sync_h2d()
          avail = pin_cap
        chunk = min(rem, avail)
        pin_u8[pin_off:pin_off + chunk] = src_u8[pos_b:pos_b + chunk]
        _cuda_check(_cuda.cuMemcpyHtoDAsync_v2(dst_gpu_ptr + pos_b, pin_base + pin_off, chunk, stream))
        dma_in_flight = True
        pin_off = (pin_off + chunk + 255) & ~255
        pos_b += chunk

    restore_mtp = bool(
      sync_mtp and self.mtp is not None and ckpt.has_mtp
      and self.mtp_kv_k is not None and self.mtp_kv_v is not None
      and self.mtp_idx_k_blk is not None and self.mtp_idx_k_ring is not None
    )
    restore_df2 = bool(
      sync_dflash2 and self.dflash2 is not None and slot < self.dflash2.max_batch and ckpt.has_dflash2
    )

    def _enqueue_ring_h2d(st: Tensor, arr: np.ndarray) -> None:
      s_len = int(arr.shape[0])
      ring_sz = int(st.shape[1])
      c_dim = int(st.shape[2])
      n_valid = min(pos, s_len)
      if n_valid <= 0:
        return
      r_start = (pos - n_valid) % ring_sz
      first = min(n_valid, ring_sz - r_start)
      slot_base = int(st.uop.buffer._buf) + slot * ring_sz * c_dim * 4
      row_bytes_f = c_dim * 4
      _enqueue_h2d(slot_base + r_start * row_bytes_f, arr[s_len - n_valid : s_len - n_valid + first])
      rem = n_valid - first
      if rem > 0:
        _enqueue_h2d(slot_base, arr[s_len - rem : s_len])

    try:
      for li, arr in ckpt.gdn_conv.items():
        _enqueue_ring_h2d(self.gdn_conv_states[li], arr)
      for li, arr in ckpt.gdn_rec.items():
        st = self.gdn_rec_states[li]
        _enqueue_h2d(int(st.uop.buffer._buf) + slot * arr.nbytes, arr)
      for li, arr in ckpt.ple_conv.items():
        _enqueue_ring_h2d(self.ple_conv_states[li], arr)

      is_nvfp4_kv = (self.kv_format == "nvfp4")
      head_stride_bytes = max_ctx * (hd // 2) if is_nvfp4_kv else max_ctx * hd * 2
      sc_head_stride_bytes = max_ctx * (hd // 16)
      for li, k_arr in ckpt.kv_k.items():
        v_arr = ckpt.kv_v[li]
        k_base = int(self.kv_k_caches[li].uop.buffer._buf)
        v_base = int(self.kv_v_caches[li].uop.buffer._buf)
        for h in range(h_kv):
          off_b = (slot * h_kv + h) * head_stride_bytes
          _enqueue_h2d(k_base + off_b, k_arr[h])
          _enqueue_h2d(v_base + off_b, v_arr[h])
        if is_nvfp4_kv:
          assert ckpt.kv_k_scales is not None and ckpt.kv_v_scales is not None
          ks_arr = ckpt.kv_k_scales[li]
          vs_arr = ckpt.kv_v_scales[li]
          ks_base = int(self.kv_k_scales[li].uop.buffer._buf)
          vs_base = int(self.kv_v_scales[li].uop.buffer._buf)
          for h in range(h_kv):
            off_s = (slot * h_kv + h) * sc_head_stride_bytes
            _enqueue_h2d(ks_base + off_s, ks_arr[h])
            _enqueue_h2d(vs_base + off_s, vs_arr[h])

        b_arr = ckpt.idx_k_blk[li]
        if n_blks > 0:
          b_off = slot * max_blocks * idx_hd * 2
          _enqueue_h2d(int(self.idx_k_blk_caches[li].uop.buffer._buf) + b_off, b_arr)
        r_arr = ckpt.idx_k_ring_tail[li]
        if tail > 0:
          rc = self.idx_k_rings[li]
          ring_size = int(rc.shape[1])
          r0 = (pos - tail) % ring_size
          r_off = (slot * ring_size + r0) * idx_hd * 2
          _enqueue_h2d(int(rc.uop.buffer._buf) + r_off, r_arr)

      if restore_mtp:
        assert ckpt.mtp_kv_k is not None and ckpt.mtp_kv_v is not None
        assert ckpt.mtp_idx_k_blk is not None and ckpt.mtp_idx_k_ring_tail is not None
        assert self.mtp_kv_k is not None and self.mtp_kv_v is not None
        assert self.mtp_idx_k_blk is not None and self.mtp_idx_k_ring is not None
        mtp_pos = pos - 1
        mtp_blks = mtp_pos // cr
        mtp_tail = mtp_pos % cr
        if mtp_pos > 0:
          mk_base = int(self.mtp_kv_k.uop.buffer._buf)
          mv_base = int(self.mtp_kv_v.uop.buffer._buf)
          for h in range(h_kv):
            off_b = (slot * h_kv + h) * head_stride_bytes
            _enqueue_h2d(mk_base + off_b, ckpt.mtp_kv_k[h])
            _enqueue_h2d(mv_base + off_b, ckpt.mtp_kv_v[h])
          if is_nvfp4_kv:
            assert ckpt.mtp_kv_k_scales is not None and ckpt.mtp_kv_v_scales is not None
            assert self.mtp_kv_k_scales is not None and self.mtp_kv_v_scales is not None
            mks_base = int(self.mtp_kv_k_scales.uop.buffer._buf)
            mvs_base = int(self.mtp_kv_v_scales.uop.buffer._buf)
            for h in range(h_kv):
              off_s = (slot * h_kv + h) * sc_head_stride_bytes
              _enqueue_h2d(mks_base + off_s, ckpt.mtp_kv_k_scales[h])
              _enqueue_h2d(mvs_base + off_s, ckpt.mtp_kv_v_scales[h])
        if mtp_blks > 0:
          mb_off = slot * max_blocks * idx_hd * 2
          _enqueue_h2d(int(self.mtp_idx_k_blk.uop.buffer._buf) + mb_off, ckpt.mtp_idx_k_blk)
        if mtp_tail > 0:
          m_ring_size = int(self.mtp_idx_k_ring.shape[1])
          mr0 = (mtp_pos - mtp_tail) % m_ring_size
          mr_off = (slot * m_ring_size + mr0) * idx_hd * 2
          _enqueue_h2d(int(self.mtp_idx_k_ring.uop.buffer._buf) + mr_off, ckpt.mtp_idx_k_ring_tail)

      if restore_df2:
        assert self.dflash2 is not None and ckpt.dflash2_ring_u16 is not None
        df = self.dflash2
        df2_arr = ckpt.dflash2_ring_u16
        ring_base = int(df.ring_bf16.uop.buffer._buf)
        elem_row_bytes = df.kv_heads * df.head_dim * 2
        kv_plane_bytes = df.win * elem_row_bytes
        slot_bytes = df.n_layers * 2 * kv_plane_bytes
        if int(df2_arr.shape[2]) == df.win:
          _enqueue_h2d(ring_base + slot * slot_bytes, df2_arr)
        else:
          for li in range(df.n_layers):
            for kv in range(2):
              _enqueue_h2d(ring_base + slot * slot_bytes + (li * 2 + kv) * kv_plane_bytes, df2_arr[li, kv])

      _sync_h2d()
    finally:
      if dma_in_flight:
        try:
          _cuda.cuCtxSetCurrent(dev.context)
          _cuda.cuStreamSynchronize(stream)
        except Exception:
          pass
    if restore_df2:
      assert self.dflash2 is not None
      self.dflash2.ring_from[slot] = int(ckpt.dflash2_ring_from)
      self.dflash2.ring_end[slot] = int(ckpt.dflash2_ring_end)
    elif self.dflash2 is not None and slot < self.dflash2.max_batch:
      self.dflash2.reset_slot(slot)
    self.seq_positions[slot] = pos
    self.token_histories[slot] = list(ckpt.tokens)
    self._copy_indices.pop(slot, None)
    self._slot_last_hyper_x[slot] = ckpt.last_hyper_x.copy() if ckpt.last_hyper_x is not None else None
    if slot == 0:
      self.seq_pos = pos
      self._last_hyper_x = self._slot_last_hyper_x[0]

    if restore_mtp:
      assert ckpt.last_hyper_x is not None
      hx_t = Tensor(ckpt.last_hyper_x.reshape(1, 1, -1), dtype=dtypes.float32, device=self.device).realize()
      if next_token is not None:
        self._mtp_prefill_kv(
          np.array([int(next_token)], dtype=np.int32), hx_t, start_pos=pos - 1, mtp_valid=1, slot_id=slot,
        )
        self._slot_mtp_synced_pos[slot] = pos
        return None
      self._slot_mtp_synced_pos[slot] = pos - 1
      return self._head_body(hx_t)

    self._slot_mtp_synced_pos[slot] = -1
    if next_token is None and ckpt.last_hyper_x is not None:
      hx_t = Tensor(ckpt.last_hyper_x.reshape(1, 1, -1), dtype=dtypes.float32, device=self.device).realize()
      return self._head_body(hx_t)
    return None

  def generate_mtp(self, prompt_tokens: list[int], max_new_tokens: int = 128,
                   stop_ids: set[int] | None = None) -> dict:
    """Greedy lossless generation using built-in 1-layer Hybrid MTP speculative decoding."""
    assert self.mtp is not None and len(prompt_tokens) > 0 and max_new_tokens > 0
    stop = {self.cfg.eos_token_id, self.cfg.eot_token_id} if stop_ids is None else set(stop_ids)

    t_pf0 = time.perf_counter()
    logits = self.forward_tokens([prompt_tokens], reset=True)
    first_tok = int(np.argmax(logits.numpy()[0]))
    t_pf1 = time.perf_counter()

    generated: list[int] = [first_tok]
    step_times: list[float] = []
    draft_times: list[float] = []
    ple_times: list[float] = []
    vpost_times: list[float] = []
    acc_counts: list[int] = []
    emit_counts: list[int] = []

    hit_stop = False
    if first_tok not in stop and max_new_tokens > 1:
      if self.seq_pos + self.t_v <= self.cfg.max_context:
        self.seed_mtp(first_tok)
        while len(generated) < max_new_tokens:
          if self.seq_pos + self.t_v > self.cfg.max_context:
            break
          emitted, n_acc, timing = self.mtp_decode_step()
          step_times.append(timing["step_s"])
          draft_times.append(timing["draft_s"])
          ple_times.append(timing["ple_overlap_s"])
          vpost_times.append(timing["verify_post_s"])
          acc_counts.append(n_acc)

          added, hit_stop = _append_step_tokens(generated, emitted, stop, max_new_tokens)
          emit_counts.append(added)
          if hit_stop:
            break
      while (not hit_stop) and len(generated) < max_new_tokens and self.seq_pos < self.cfg.max_context:
        ts0 = time.perf_counter()
        nt, _ = self.decode_slot_step(0, generated[-1], return_logits=False)
        ts1 = time.perf_counter()
        step_times.append(ts1 - ts0)
        draft_times.append(0.0)
        ple_times.append(self._last_ple_wall_s)
        vpost_times.append(self._last_post_ple_s)
        acc_counts.append(0)
        generated.append(nt)
        emit_counts.append(1)
        if nt in stop:
          hit_stop = True
          break

    pf_s = t_pf1 - t_pf0
    m_entry = self._batch_mtp_runners.get(1)
    m_runner = m_entry[0] if m_entry is not None else None
    n_warm = 0
    if m_runner is not None and m_runner.is_captured:
      if len(step_times) > 3 and max(step_times[:3]) > 2.0 * float(np.median(step_times[3:])):
        n_warm = 3
    st_s = step_times[n_warm:] if len(step_times) > n_warm else step_times
    st_d = draft_times[n_warm:] if len(draft_times) > n_warm else draft_times
    st_p = ple_times[n_warm:] if len(ple_times) > n_warm else ple_times
    st_v = vpost_times[n_warm:] if len(vpost_times) > n_warm else vpost_times
    st_a = acc_counts[n_warm:] if len(acc_counts) > n_warm else acc_counts
    st_e = emit_counts[n_warm:] if len(emit_counts) > n_warm else emit_counts

    steady_toks = sum(st_e)
    steady_time = sum(st_s)
    return {
      "tokens": generated,
      "prompt_len": len(prompt_tokens),
      "prefill_s": pf_s,
      "prefill_tok_s": len(prompt_tokens) / max(pf_s, 1e-9),
      "mtp_k": self.mtp_k,
      "decode_steps": len(step_times),
      "steady_steps": len(st_s),
      "steady_tokens": steady_toks,
      "decode_steady_s": steady_time,
      "decode_steady_tok_s": steady_toks / max(steady_time, 1e-9) if st_s else 0.0,
      "avg_accepted": (sum(acc_counts) / len(acc_counts)) if acc_counts else 0.0,
      "steady_avg_accepted": (sum(st_a) / len(st_a)) if st_a else 0.0,
      "steady_avg_emitted": (steady_toks / len(st_s)) if st_s else 0.0,
      "draft_ms": (sum(st_d) * 1e3 / len(st_d)) if st_d else 0.0,
      "ple_overlap_ms": (sum(st_p) * 1e3 / len(st_p)) if st_p else 0.0,
      "verify_post_ms": (sum(st_v) * 1e3 / len(st_v)) if st_v else 0.0,
      "step_ms": (steady_time * 1e3 / len(st_s)) if st_s else 0.0,
      "step_med_ms": round(float(np.median(st_s)) * 1e3, 2) if st_s else 0.0,
      "graph_nodes_draft": m_runner.num_nodes_draft if m_runner is not None else 0,
      "graph_nodes_vpre": m_runner.num_nodes_vpre if m_runner is not None else 0,
      "graph_nodes_vpost": m_runner.num_nodes_vpost if m_runner is not None else 0,
      "stripped_nodes": m_runner.num_stripped_nodes if m_runner is not None else 0,
    }

  def _dflash2_tree_step_common(
    self,
    slot_ids: list[int],
    padded_sids: list[int],
    padded_pends: list[int],
    padded_anchors: list[int],
    padded_prev_slots: list[int],
    slot_params: list[dict[str, Any]],
    *,
    cur_tv: int = 8,
    sync_commit: bool = False,
    use_batch_ingest: bool = False,
  ) -> tuple[dict[int, list[int]], dict[int, int], dict[str, float]]:
    cur_tv_i = int(cur_tv)
    assert self.dflash2 is not None and self.dflash2.block_size == 8 and cur_tv_i in (4, 8) and self.t_v >= cur_tv_i
    for r_i, sid in enumerate(slot_ids):
      self._ensure_slot_rope_ready(sid, int(padded_anchors[r_i]) + cur_tv_i)
    df = self.dflash2
    b_eff = len(padded_sids)
    n_act = len(slot_ids)
    n_pad = b_eff - n_act
    is_native_tree = (getattr(df.draft_trees, "__func__", None) is DFlash2Qwen4Drafter.draft_trees)

    v_runner = vpre_jit = vpost_jit = acc_graph = tcommit_dev_graph = None
    can_dev_acc = False
    if self.use_cuda_graph:
      v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_tree_verify_runner(b_eff, t_v=cur_tv_i)
      can_dev_acc = self._can_device_accept(slot_params, is_native_tree, int(v_runner.top_k_out))
      if can_dev_acc:
        acc_graph = self._ensure_dflash2_tree_accept_graph(b_eff, cur_tv_i)
        tcommit_dev_graph = self._ensure_tree_commit_dev_graph(b_eff, cur_tv_i, v_runner)
    else:
      self._ensure_tree_ikv_bufs()

    ts0 = time.perf_counter()
    slot_rngs: list[np.random.Generator | None] = [None] * n_act
    padded_temps = [0.0] * b_eff
    padded_alt_temps = [0.0] * b_eff
    padded_in_thk = [0] * b_eff
    padded_tc = [-1] * b_eff
    padded_to = [-1] * b_eff
    padded_seeds = [0] * b_eff
    padded_acc_seeds = [0] * b_eff
    padded_top_ps = [1.0] * b_eff
    padded_min_ps = [0.0] * b_eff
    padded_top_ks = [0] * b_eff
    any_sampled = False
    for r, p_r in enumerate(slot_params):
      t_r, alt_r, in_thk_r, tc_r, to_r = _extract_temp_switch(p_r)
      rng_r = p_r.get("rng")
      has_sw = (alt_r != t_r) and (tc_r is not None or to_r is not None)
      needs_acc_samp = (t_r > 0.0) or (has_sw and alt_r > 0.0)
      if needs_acc_samp:
        if rng_r is None:
          rng_r = np.random.default_rng()
        padded_top_ps[r] = float(p_r.get("top_p", 1.0))
        padded_min_ps[r] = float(p_r.get("min_p", 0.0))
        padded_top_ks[r] = int(p_r.get("top_k", 0))
        padded_acc_seeds[r] = int(rng_r.integers(1, (1 << 63) - 1))
      if t_r > 0.0:
        assert rng_r is not None
        padded_temps[r] = t_r
        padded_seeds[r] = int(rng_r.integers(1, (1 << 63) - 1))
        any_sampled = True
      padded_alt_temps[r] = alt_r
      padded_in_thk[r] = 1 if in_thk_r else 0
      padded_tc[r] = tc_r if tc_r is not None else -1
      padded_to[r] = to_r if to_r is not None else -1
      slot_rngs[r] = rng_r

    is_res_ple = self.ple_resident_gpu
    gdn_prep: list[tuple[np.ndarray, int]] = []
    meta_preloaded = False
    pend_arr = getattr(self, "_pend_i32_scratch", None)
    if pend_arr is None or pend_arr.shape != (b_eff, 1):
      pend_arr = np.empty((b_eff, 1), dtype=np.int32)
      self._pend_i32_scratch = pend_arr
    for r in range(b_eff):
      pend_arr[r, 0] = padded_pends[r]
    pend_need = b_eff * max(1, self.num_ple_heads) * self.ple_row_bytes
    pend_buf = getattr(self, "_ple_pend_scratch", None)
    if pend_buf is None or pend_buf.size < pend_need:
      pend_buf = np.empty(pend_need, dtype=np.uint8)
      self._ple_pend_scratch = pend_buf
    pend_ok = False
    ple_prev_arr = self._get_ple_prev_arr(padded_sids) if self.ple_storage is not None else None

    def _on_draft_launched() -> None:
      nonlocal meta_preloaded, pend_ok
      if not gdn_prep:
        gp_m, cb_i = self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
        gdn_prep.append((gp_m, cb_i))
        if v_runner is not None:
          v_runner.prepare_meta(padded_sids, padded_anchors, padded_prev_slots, gdn_prev_meta=gp_m)
          if is_res_ple and ple_prev_arr is not None:
            v_runner.prepare_ple_prev(ple_prev_arr)
          meta_preloaded = True
      if (not is_res_ple) and self.ple_storage is not None:
        self.ple_storage.cancel_spec_prefetch()
        pend_ok = self._lookup_ple_into(pend_arr, pend_buf, slot_ids=padded_sids, prev_arr=ple_prev_arr)

    copy_conts: list[list[int]] = []
    if self.use_context_copy:
      for r, sid in enumerate(slot_ids):
        if padded_anchors[r] < 0:
          break
        cont = self._context_copy_continuation(sid, padded_pends[r], cur_tv_i - 1)
        if cont is None:
          break
        copy_conts.append(cont)
    # A partial batch still pays for drafting every slot. Keep its GPU chain intact.
    all_bypass = n_act > 0 and len(copy_conts) == n_act

    want_ple_spec = bool(
      (not is_res_ple)
      and is_native_tree
      and (not all_bypass)
      and self.use_cuda_graph
      and self.ple_storage is not None
      and self.ple_meta is not None
      and ple_prev_arr is not None
    )
    can_chain_vpre = bool(
      is_native_tree
      and (not all_bypass)
      and can_dev_acc
      and n_pad == 0
      and v_runner is not None
      and bool(getattr(v_runner, "allow_chain_vpre", True))
      and v_runner.gexec_verify_pre is not None
      and v_runner.gexec_verify_post is not None
      and v_runner._d_cand is not None
      and v_runner._d_tmeta is not None
      and all(int(a) >= 0 for a in padded_anchors)
    )
    can_chain_full = bool(can_chain_vpre and is_res_ple)
    prepacked_acc_params: np.ndarray | None = None
    if can_chain_vpre:
      assert v_runner is not None
      gp_m, cb_i = self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
      gdn_prep.append((gp_m, cb_i))
      v_runner.prepare_meta(padded_sids, padded_anchors, padded_prev_slots, gdn_prev_meta=gp_m)
      if is_res_ple and ple_prev_arr is not None:
        v_runner.prepare_ple_prev(ple_prev_arr)
      meta_preloaded = True
      if can_chain_full:
        has_q_flags = [1 if t_r > 0.0 else 0 for t_r in padded_temps]
        prepacked_acc_params = self._pack_dflash2_accept_params(
          padded_sids, padded_anchors, padded_temps, padded_top_ps, padded_min_ps, padded_top_ks,
          padded_acc_seeds, has_q_flags,
          padded_alt_temps=padded_alt_temps,
          padded_in_thinking=padded_in_thk,
          padded_think_close_ids=padded_tc,
          padded_think_open_ids=padded_to,
        )
        v_runner.prepare_accept_params(prepacked_acc_params)
    need_prop_host = bool((not can_chain_full) and (not all_bypass) and is_native_tree and (((not can_dev_acc) and any_sampled) or want_ple_spec))
    draft_kw: dict[str, Any] = {}
    if is_native_tree and not all_bypass:
      draft_kw["on_gpu_launched"] = None if can_chain_full else _on_draft_launched
      draft_kw["copy_outputs"] = False
      draft_kw["max_tv"] = cur_tv_i
      if can_chain_vpre:
        assert v_runner is not None and v_runner._d_cand is not None and v_runner._d_tmeta is not None
        draft_kw["chain_vpre_dst"] = (
          v_runner._d_cand, v_runner._hc_nb, v_runner._d_tmeta, v_runner._ht_nb, v_runner.gexec_verify_pre,
        )
        if can_chain_full:
          draft_kw["sync_on_chain"] = False
      if any_sampled:
        draft_kw["temps"] = padded_temps
        draft_kw["seeds"] = padded_seeds
        draft_kw["top_ps"] = padded_top_ps
        draft_kw["min_ps"] = padded_min_ps
        draft_kw["top_ks"] = padded_top_ks
      if need_prop_host:
        draft_kw["return_proposal"] = True
    if all_bypass:
      cand_arr = np.empty((b_eff, cur_tv_i), dtype=np.int32)
      tmeta_arr = np.zeros((b_eff, cur_tv_i, 4), dtype=np.int32)
      for r in range(n_act):
        cand_arr[r], tmeta_arr[r] = _build_copy_linear_tree(padded_pends[r], copy_conts[r], cur_tv_i)
      if n_pad > 0:
        cand_arr[n_act:, :] = 0
        tmeta_arr[n_act:, :, 0] = -1
        tmeta_arr[n_act:, :, 2] = 1
      parents_arr = np.ascontiguousarray(tmeta_arr[:, :, 0], dtype=np.int32)
      cids_np = None
      cprobs_np = None
      _on_draft_launched()
    else:
      dt_out = df.draft_trees(padded_sids, padded_pends, padded_anchors, **draft_kw)
      if can_chain_full:
        cand_arr = np.empty((0, cur_tv_i), dtype=np.int32)
        tmeta_arr = np.empty((0, cur_tv_i, 4), dtype=np.int32)
        parents_arr = np.empty((0, cur_tv_i), dtype=np.int32)
        cids_np = None
        cprobs_np = None
      else:
        if len(dt_out) == 4:
          walks, tmeta_raw, cids_np, cprobs_np = dt_out
        else:
          walks, tmeta_raw = dt_out
          cids_np = None
          cprobs_np = None
        if n_pad > 0:
          cand_arr = np.array(walks[:, :cur_tv_i], dtype=np.int32, copy=True)
          tmeta_arr = np.array(tmeta_raw[:, :cur_tv_i, :4], dtype=np.int32, copy=True)
        else:
          cand_arr = (
            walks if (walks.shape == (b_eff, cur_tv_i) and walks.dtype == np.int32 and walks.flags.c_contiguous)
            else np.ascontiguousarray(walks[:, :cur_tv_i], dtype=np.int32)
          )
          tmeta_arr = (
            tmeta_raw if (tmeta_raw.shape == (b_eff, cur_tv_i, 4) and tmeta_raw.dtype == np.int32 and tmeta_raw.flags.c_contiguous)
            else np.ascontiguousarray(tmeta_raw[:, :cur_tv_i, :4], dtype=np.int32)
          )
        if n_pad > 0:
          cand_arr[n_act:, :] = 0
          tmeta_arr[n_act:, :, :] = 0
          tmeta_arr[n_act:, :, 0] = -1
        parents_arr = np.ascontiguousarray(tmeta_arr[:, :, 0], dtype=np.int32)
    ts1 = time.perf_counter()

    gpmeta, cur_bank = gdn_prep[0] if gdn_prep else self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
    use_col0 = pend_buf if pend_ok else None
    spec_cb = None
    if want_ple_spec and cids_np is not None and cprobs_np is not None:
      assert self.ple_storage is not None and self.ple_meta is not None and ple_prev_arr is not None
      spec_budget = (1024 if cur_tv_i >= 6 else 768) if b_eff >= 4 else (384 if b_eff >= 2 else 256)
      ple_st = self.ple_storage
      ple_m = self.ple_meta

      def _on_vpost_launched_tree() -> None:
        ple_st.submit_spec_prefetch(
          cand_arr, cids_np, cprobs_np, ple_prev_arr,
          ple_m["eos"], ple_m["multipliers"], ple_m["sizes"], ple_m["offsets"],
          budget=spec_budget, parents_arr=parents_arr,
        )

      spec_cb = _on_vpost_launched_tree

    if can_dev_acc:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None
      assert acc_graph is not None and tcommit_dev_graph is not None

      if prepacked_acc_params is not None:
        acc_params = prepacked_acc_params
      else:
        has_q_flags = [int(t_r > 0.0 and not all_bypass) for t_r in padded_temps]
        acc_params = self._pack_dflash2_accept_params(
          padded_sids, padded_anchors, padded_temps, padded_top_ps, padded_min_ps, padded_top_ks,
          padded_acc_seeds, has_q_flags,
          padded_alt_temps=padded_alt_temps,
          padded_in_thinking=padded_in_thk,
          padded_think_close_ids=padded_tc,
          padded_think_open_ids=padded_to,
        )
      packed_np, _v_taps_buf, v_timing = v_runner.step_device_accept(
        vpre_jit, vpost_jit, acc_graph, padded_sids,
        (None if can_chain_full else cand_arr),
        padded_anchors, padded_prev_slots, acc_params,
        lambda h_cand: self._lookup_ple_tree_raw(h_cand.tolist(), parents_arr.tolist(), slot_ids=padded_sids),
        lambda: df.run_ingest_taps_batch_dev(b_eff, cur_tv_i, v_runner.v_taps_bf16_buf),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_tree_into(
          h_cand, parents_arr, out_ple, slot_ids=padded_sids, col0_buf=use_col0, prev_arr=ple_prev_arr,
        ),
        meta_preloaded=meta_preloaded,
        on_vpost_launched=spec_cb,
        tree_meta=(None if can_chain_full else tmeta_arr),
        run_tree_commit_dev_fn=tcommit_dev_graph.run,
        vpre_already_launched=can_chain_vpre,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_prev_arr,
        copy_cand_back=can_chain_full,
        acc_params_preloaded=can_chain_full,
      )
      if can_chain_full:
        assert v_runner._h_cand is not None
        cand_arr = v_runner._h_cand
      for sid in slot_ids:
        self._gdn_pending.pop(sid, None)
      self._gdn_cache_bank = 1 - cur_bank

      emitted_by_slot: dict[int, list[int]] = {}
      acc_by_slot: dict[int, int] = {}
      padded_nkeeps = [0] * b_eff
      padded_path_packs = [-1] * b_eff
      for r, sid in enumerate(slot_ids):
        anchor = padded_anchors[r]
        n_acc = int(packed_np[r, 0])
        win_last = int(packed_np[r, 1])
        path_pack = int(packed_np[r, 2])
        n_keep = n_acc + 1
        emitted = [int(packed_np[r, 3 + j]) for j in range(n_keep)]
        win_path = [(path_pack >> (3 * d)) & 7 for d in range(n_keep)]
        padded_nkeeps[r] = n_keep
        padded_path_packs[r] = path_pack
        self.token_histories[sid].extend(int(cand_arr[r, nd]) for nd in win_path)
        self.seq_positions[sid] = anchor + n_keep
        if sid == 0:
          self.seq_pos = self.seq_positions[0]
        self._mtp_slots[sid] = win_last
        self._mtp_active_slots[sid] = True
        self._dflash2_active_slots[sid] = True
        self._mtp_base_positions[sid] = anchor
        self._mtp_prev_emitted_slots[sid] = emitted
        self._slot_mtp_synced_pos[sid] = -1
        self._invalidate_slot_last_hx(sid)
        emitted_by_slot[sid] = emitted
        acc_by_slot[sid] = n_acc
        if all_bypass:
          self.context_copy_bypass_steps += 1
          self.context_copy_accepted += n_acc

      ti0 = time.perf_counter()
      df.record_ring_update(padded_sids, padded_anchors, padded_nkeeps)
      if sync_commit:
        if self.ple_storage is not None:
          self.ple_storage.cancel_spec_prefetch()
        self._run_gdn_commit(
          padded_sids, padded_anchors, padded_nkeeps, sync=False,
          src_rs=list(range(b_eff)), banks=[cur_bank] * b_eff, path_packs=padded_path_packs,
        )
        Device[self.device].synchronize()
      elif self._gdn_step_caches:
        for r, sid in enumerate(slot_ids):
          self._gdn_pending[sid] = (padded_anchors[r], padded_nkeeps[r], r, cur_bank, padded_path_packs[r])
      ti1 = time.perf_counter()
      return emitted_by_slot, acc_by_slot, {
        "draft_s": ts1 - ts0,
        "ple_overlap_s": v_timing["ple_overlap_s"],
        "verify_post_s": v_timing["verify_post_s"],
        "ingest_s": ti1 - ti0,
        "step_s": ti1 - ts0,
      }

    lg_eager: np.ndarray | None = None
    if self.use_cuda_graph:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None
      topv, topi, v_taps_buf, v_timing = v_runner.step(
        vpre_jit, vpost_jit, padded_sids, cand_arr, padded_anchors, padded_prev_slots,
        lambda h_cand: self._lookup_ple_tree_raw(h_cand.tolist(), parents_arr.tolist(), slot_ids=padded_sids),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_tree_into(
          h_cand, parents_arr, out_ple, slot_ids=padded_sids, col0_buf=use_col0, prev_arr=ple_prev_arr,
        ),
        copy_outputs=False,
        meta_preloaded=meta_preloaded,
        on_vpost_launched=spec_cb,
        tree_meta=tmeta_arr,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_prev_arr,
      )
      ple_s = v_timing["ple_overlap_s"]
      vpost_s = v_timing["verify_post_s"]
      top_k_out = int(v_runner.top_k_out)
    else:
      t_e0 = time.perf_counter()
      cand_t = Tensor(cand_arr, dtype=dtypes.int32, device=self.device).realize()
      tmeta_t = Tensor(tmeta_arr, dtype=dtypes.int32, device=self.device).realize()
      if is_res_ple:
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          cand_t,
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device).realize(),
          tree_meta_buf=tmeta_t,
        )
      else:
        ple_raw = self._lookup_ple_tree_raw(cand_arr.tolist(), parents_arr.tolist(), slot_ids=padded_sids)
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((b_eff * cur_tv_i, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      meta_np = np.zeros((b_eff, 4), dtype=np.int32)
      for r in range(b_eff):
        if padded_anchors[r] < 0:
          meta_np[r, :] = (-1, 0, padded_sids[r], 0)
        else:
          meta_np[r, :] = (padded_anchors[r], cur_tv_i, padded_sids[r], padded_prev_slots[r])
      meta_t = Tensor(meta_np, dtype=dtypes.int32, device=self.device).realize()
      gpmeta_t = Tensor(gpmeta, dtype=dtypes.int32, device=self.device).realize()
      v_taps_buf = Tensor.zeros((b_eff, cur_tv_i, df.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
      t_e1 = time.perf_counter()
      hx, extra, final_xn = self._run_layers_verify_batch(
        cand_t, ple_t, meta_t, start_layer=0, end_layer=len(self.layers),
        final_hc_norm_w=self.final_hc.hc_norm_w,
        taps_bf16_buf=v_taps_buf, tap_layer_map=df.tap_layer_map,
        t_v_override=cur_tv_i, use_ro_gdn=True, gdn_prev_meta_buf=gpmeta_t,
        tree_meta_buf=tmeta_t,
      )
      fh, _ = self._gated_residual_pre(
        hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
        pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
      )
      lg = self._lm_head(fh.reshape(b_eff * cur_tv_i, self.cfg.hidden_size))
      Tensor.realize(lg, *extra)
      lg_eager = lg.numpy().reshape(b_eff, cur_tv_i, self.cfg.vocab_size)
      topi = np.argmax(lg_eager, axis=-1).astype(np.int32).reshape(b_eff, cur_tv_i, 1)
      topv = np.take_along_axis(lg_eager, topi, axis=-1)
      t_e2 = time.perf_counter()
      ple_s = t_e1 - t_e0
      vpost_s = t_e2 - t_e1
      top_k_out = 0
    for sid in slot_ids:
      self._gdn_pending.pop(sid, None)
    self._gdn_cache_bank = 1 - cur_bank

    v_logits_full: np.ndarray | None = None

    def _read_batch_full() -> np.ndarray:
      nonlocal v_logits_full
      if v_logits_full is None:
        v_logits_full = v_runner.read_vlogits() if v_runner is not None else lg_eager
        assert v_logits_full is not None
      return v_logits_full

    emitted_by_slot = {}
    acc_by_slot = {}
    padded_nkeeps = [0] * b_eff
    padded_path_packs = [-1] * b_eff

    for r, sid in enumerate(slot_ids):
      p = slot_params[r]
      t_r, alt_r, in_thk_r, tc_r, to_r = _extract_temp_switch(p)
      emitted, n_acc, win_path, path_pack = _verify_dflash2_tree_step(
        cand_arr[r],
        parents_arr[r],
        topv[r],
        topi[r],
        (lambda r_idx=r: _read_batch_full()[r_idx]),
        t_r,
        float(p.get("top_p", 1.0)),
        int(p.get("top_k", 0)),
        float(p.get("min_p", 0.0)),
        float(p.get("repetition_penalty", 1.0)),
        float(p.get("presence_penalty", 0.0)),
        p.get("seen_tokens"),
        top_k_out,
        slot_rngs[r],
        cand_ids=(cids_np[r] if cids_np is not None else None),
        cand_probs=(cprobs_np[r] if cprobs_np is not None else None),
        alt_temperature=alt_r,
        in_thinking=in_thk_r,
        think_close_id=tc_r,
        think_open_id=to_r,
      )
      anchor = padded_anchors[r]
      n_keep = n_acc + 1
      padded_nkeeps[r] = n_keep
      padded_path_packs[r] = path_pack
      self.token_histories[sid].extend(int(cand_arr[r, nd]) for nd in win_path)
      self.seq_positions[sid] = anchor + n_keep
      if sid == 0:
        self.seq_pos = self.seq_positions[0]
      self._mtp_slots[sid] = int(win_path[-1])
      self._mtp_active_slots[sid] = True
      self._dflash2_active_slots[sid] = True
      self._mtp_base_positions[sid] = anchor
      self._mtp_prev_emitted_slots[sid] = emitted
      self._slot_mtp_synced_pos[sid] = -1
      emitted_by_slot[sid] = emitted
      acc_by_slot[sid] = n_acc
      if all_bypass:
        self.context_copy_bypass_steps += 1
        self.context_copy_accepted += n_acc

    ti0 = time.perf_counter()
    do_sync = bool(sync_commit or not self.use_cuda_graph)
    self._run_tree_commit(padded_sids, padded_anchors, padded_nkeeps, padded_path_packs, v_taps_buf, t_v=cur_tv_i, sync=False)
    if sync_commit:
      self._run_gdn_commit(
        padded_sids, padded_anchors, padded_nkeeps, sync=False,
        src_rs=list(range(b_eff)), banks=[cur_bank] * b_eff, path_packs=padded_path_packs,
      )
    elif self._gdn_step_caches:
      for r, sid in enumerate(slot_ids):
        self._gdn_pending[sid] = (padded_anchors[r], padded_nkeeps[r], r, cur_bank, padded_path_packs[r])
    if use_batch_ingest:
      df.ingest_taps_batch(padded_sids, v_taps_buf, padded_anchors, padded_nkeeps, sync=do_sync)
    else:
      df.ingest_taps(slot_ids[0], v_taps_buf, padded_anchors[0], padded_nkeeps[0], src_batch_idx=0, sync=do_sync)
    ti1 = time.perf_counter()

    return emitted_by_slot, acc_by_slot, {
      "draft_s": ts1 - ts0,
      "ple_overlap_s": ple_s,
      "verify_post_s": vpost_s,
      "ingest_s": ti1 - ti0,
      "step_s": ti1 - ts0,
      "b_eff": float(b_eff),
    }

  def clear_context_copy_index(self, slot: int) -> None:
    self._copy_indices.pop(int(slot), None)

  def _context_copy_continuation(self, slot: int, anchor: int, width: int) -> list[int] | None:
    if not self.use_context_copy or slot < 0 or slot >= len(self.token_histories):
      return None
    idx_c = self._copy_indices.get(slot)
    if idx_c is None:
      idx_c = ContextCopyIndex()
      self._copy_indices[slot] = idx_c
    _, cont = idx_c.query(self.token_histories[slot], anchor, max_cont=width)
    return cont if len(cont) == width else None

  def peek_context_copy_tv(self, slot: int, anchor: int, *, strict: bool = False) -> int:
    """Return 8 when a history match can fill the wider verifier."""
    return 8 if self._context_copy_continuation(slot, anchor, 7) is not None else 4

  def dflash2_decode_step(
    self,
    slot: int,
    pending_tok: int,
    *,
    cur_tv: int = 8,
    params: dict[str, Any] | None = None,
    sync_commit: bool = False,
    tree_mode: bool = False,
    conf_controller: Any | None = None,
  ) -> tuple[list[int], int, dict[str, float]]:
    """Run one lossless DFlash2 draft + verify + commit step on `slot` (supports greedy, Top-64, and full-logits sampling)."""
    assert self.dflash2 is not None and 0 <= slot < self.batch_size
    df = self.dflash2
    tree_mode = bool(tree_mode)
    is_conf = bool(conf_controller is not None and getattr(conf_controller, "is_confidence_mode", False))
    if conf_controller is not None and tree_mode:
      raise ValueError("conf_controller cannot be combined with tree_mode=True")
    if tree_mode:
      assert df.block_size == 8 and self.t_v >= 8
      cur_tv = 8 if int(cur_tv) not in (4, 8) else int(cur_tv)
    else:
      assert cur_tv in (4, 6, df.block_size) and cur_tv <= self.t_v
    draft_tv = int(cur_tv)
    max_tv = int(cur_tv)
    anchor = int(self.seq_positions[slot])
    assert anchor + cur_tv <= self.cfg.max_context, (
      f"Slot {slot} exceeded max_context={self.cfg.max_context} (pos={anchor}, cur_tv={cur_tv})"
    )
    prev_slot = int(self._mtp_slots[slot]) if self._mtp_active_slots[slot] else 0
    self._ensure_slot_rope_ready(slot, anchor + cur_tv)
    if tree_mode:
      em_map, acc_map, t_info = self._dflash2_tree_step_common(
        [slot], [slot], [int(pending_tok)], [anchor], [prev_slot],
        [params or {}], cur_tv=cur_tv, sync_commit=sync_commit, use_batch_ingest=False,
      )
      return em_map[slot], acc_map[slot], {
        "draft_s": t_info["draft_s"],
        "ple_overlap_s": t_info["ple_overlap_s"],
        "verify_post_s": t_info["verify_post_s"],
        "ingest_s": t_info["ingest_s"],
        "step_s": t_info["step_s"],
      }

    p = params or {}
    temperature, alt_temp, in_thinking, think_close_id, think_open_id = _extract_temp_switch(p)
    top_p = float(p.get("top_p", 1.0))
    top_k = int(p.get("top_k", 0))
    min_p = float(p.get("min_p", 0.0))
    rep_pen = float(p.get("repetition_penalty", 1.0))
    pres_pen = float(p.get("presence_penalty", 0.0))
    seen_tokens = p.get("seen_tokens")
    rng = p.get("rng")
    has_sw = (alt_temp != temperature) and (think_close_id is not None or think_open_id is not None)
    needs_acc_samp = (temperature > 0.0) or (has_sw and alt_temp > 0.0)
    if needs_acc_samp and rng is None:
      rng = np.random.default_rng()

    ts0 = time.perf_counter()
    chances_np: np.ndarray | None = None
    cids_np: np.ndarray | None = None
    cprobs_np: np.ndarray | None = None
    is_native_draft = (getattr(df.draft_blocks, "__func__", None) is DFlash2Qwen4Drafter.draft_blocks)
    is_res_ple = self.ple_resident_gpu
    gdn_prep: list[tuple[np.ndarray, int]] = []
    pend_arr = np.array([[int(pending_tok)]], dtype=np.int32)
    pend_need = max(1, self.num_ple_heads) * self.ple_row_bytes
    pend_buf = getattr(self, "_ple_pend_b1_scratch", None)
    if pend_buf is None or pend_buf.size < pend_need:
      pend_buf = np.empty(pend_need, dtype=np.uint8)
      self._ple_pend_b1_scratch = pend_buf
    pend_ok = False
    ple_b1_prev = self._get_ple_prev_arr([slot]) if self.ple_storage is not None else None

    v_runner = None
    vpre_jit = None
    vpost_jit = None
    acc_graph = None
    can_dev_acc = False
    meta_preloaded_b1 = False
    if self.use_cuda_graph:
      v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_verify_runner(1, t_v=cur_tv)
      can_dev_acc = self._can_device_accept([p], is_native_draft, int(v_runner.top_k_out))
      if can_dev_acc:
        acc_graph = self._ensure_dflash2_accept_graph(1, cur_tv)

    def _on_draft_launched() -> None:
      nonlocal pend_ok, meta_preloaded_b1
      if not gdn_prep:
        gp_m, cb_i = self._prepare_gdn_verify_meta([slot], [slot], [anchor])
        gdn_prep.append((gp_m, cb_i))
        if (not is_conf) and v_runner is not None:
          v_runner.prepare_meta([slot], [anchor], [prev_slot], gdn_prev_meta=gp_m)
          if is_res_ple and ple_b1_prev is not None:
            v_runner.prepare_ple_prev(ple_b1_prev)
          meta_preloaded_b1 = True
      if (not is_res_ple) and self.ple_storage is not None:
        self.ple_storage.cancel_spec_prefetch()
        pend_ok = self._lookup_ple_into(pend_arr, pend_buf, slot_ids=[slot], prev_arr=ple_b1_prev)

    can_chain_full = bool(
      (not is_conf)
      and is_native_draft
      and can_dev_acc
      and is_res_ple
      and v_runner is not None
      and bool(getattr(v_runner, "allow_chain_vpre", True))
      and v_runner.gexec_verify_pre is not None
      and v_runner.gexec_verify_post is not None
      and v_runner._d_cand is not None
      and anchor >= 0
    )
    draft_seed = 0
    if temperature > 0.0:
      assert rng is not None
      draft_seed = int(rng.integers(1, (1 << 63) - 1))
    acc_seed = int(rng.integers(1, (1 << 63) - 1)) if (can_dev_acc and needs_acc_samp and rng is not None) else 0
    prepacked_acc_params_b1: np.ndarray | None = None
    if can_chain_full:
      assert v_runner is not None and ple_b1_prev is not None
      gp_m, cb_i = self._prepare_gdn_verify_meta([slot], [slot], [anchor])
      gdn_prep.append((gp_m, cb_i))
      v_runner.prepare_meta([slot], [anchor], [prev_slot], gdn_prev_meta=gp_m)
      v_runner.prepare_ple_prev(ple_b1_prev)
      meta_preloaded_b1 = True
      prepacked_acc_params_b1 = self._pack_dflash2_accept_params(
        [slot], [anchor], [temperature], [top_p], [min_p], [top_k], [acc_seed], [1 if temperature > 0.0 else 0],
        padded_alt_temps=[alt_temp],
        padded_in_thinking=[1 if in_thinking else 0],
        padded_think_close_ids=[think_close_id if think_close_id is not None else -1],
        padded_think_open_ids=[think_open_id if think_open_id is not None else -1],
      )
      v_runner.prepare_accept_params(prepacked_acc_params_b1)

    draft_kw: dict[str, Any] = (
      {"max_tv": draft_tv, "on_gpu_launched": (None if can_chain_full else _on_draft_launched), "copy_outputs": False}
      if is_native_draft else {}
    )
    if is_conf and is_native_draft:
      draft_kw["capture_margins"] = True
    if can_chain_full:
      assert v_runner is not None and v_runner._d_cand is not None and v_runner.gexec_verify_pre is not None
      draft_kw["chain_vpre_dst"] = (v_runner._d_cand, v_runner._hc_nb, v_runner.gexec_verify_pre)
      draft_kw["sync_on_chain"] = False
    if temperature > 0.0:
      if is_native_draft:
        draft_kw["top_ps"] = [top_p]
        draft_kw["min_ps"] = [min_p]
        draft_kw["top_ks"] = [top_k]
        if can_dev_acc:
          draft_kw["need_chances"] = False
      if can_chain_full:
        walks = df.draft_blocks(
          [slot], [int(pending_tok)], [anchor], [temperature], [draft_seed], return_proposal=False, **draft_kw,
        )
      elif is_conf and can_dev_acc:
        walks = df.draft_blocks(
          [slot], [int(pending_tok)], [anchor], [temperature], [draft_seed], return_proposal=False, **draft_kw,
        )
      else:
        walks, chances_np, cids_np, cprobs_np = df.draft_blocks(
          [slot], [int(pending_tok)], [anchor], [temperature], [draft_seed], return_proposal=True, **draft_kw,
        )
    else:
      walks = df.draft_blocks([slot], [int(pending_tok)], [anchor], [0.0], [0], **draft_kw)
    slot_mode_b1 = "sampled" if temperature > 1e-6 else "greedy"
    margins_b1 = getattr(df, "last_draft_margins", None) if is_conf else None
    if is_conf and max_tv > 4 and margins_b1 is not None:
      cur_tv = int(conf_controller.choose_tv(
        margins_b1, [slot_mode_b1], max_tv=max_tv, batch_size=1, max_context=anchor,
      ))
    if is_conf and cur_tv != draft_tv:
      if self.use_cuda_graph:
        v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_verify_runner(1, t_v=cur_tv)
        if can_dev_acc:
          acc_graph = self._ensure_dflash2_accept_graph(1, cur_tv)
          if temperature > 0.0:
            df.copy_draft_proposal_slice_dev(1, draft_tv - 1, cur_tv - 1)
      if cids_np is not None:
        cids_np = np.ascontiguousarray(cids_np[:, : cur_tv - 1])
      if cprobs_np is not None:
        cprobs_np = np.ascontiguousarray(cprobs_np[:, : cur_tv - 1])
    if can_chain_full:
      cand_arr = np.empty((0, cur_tv), dtype=np.int32)
    elif cur_tv == walks.shape[1] and walks.dtype == np.int32 and walks.flags.c_contiguous:
      cand_arr = walks
    else:
      cand_arr = np.ascontiguousarray(walks[:, :cur_tv], dtype=np.int32)
    ts1 = time.perf_counter()

    lg_eager: np.ndarray | None = None
    gpmeta, cur_bank = gdn_prep[0] if gdn_prep else self._prepare_gdn_verify_meta([slot], [slot], [anchor])
    if can_dev_acc:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None and acc_graph is not None
      if prepacked_acc_params_b1 is not None:
        acc_params = prepacked_acc_params_b1
      else:
        acc_params = self._pack_dflash2_accept_params(
          [slot], [anchor], [temperature], [top_p], [min_p], [top_k], [acc_seed], [1 if temperature > 0.0 else 0],
          padded_alt_temps=[alt_temp],
          padded_in_thinking=[1 if in_thinking else 0],
          padded_think_close_ids=[think_close_id if think_close_id is not None else -1],
          padded_think_open_ids=[think_open_id if think_open_id is not None else -1],
        )
      packed_np, v_taps_buf, v_timing = v_runner.step_device_accept(
        vpre_jit, vpost_jit, acc_graph, [slot],
        (None if can_chain_full else cand_arr),
        [anchor], [prev_slot], acc_params,
        lambda h_cand: self._lookup_ple_raw([[int(t) for t in h_cand[0]]], slot_ids=[slot]),
        lambda: df.run_ingest_taps_batch_dev(1, cur_tv, v_runner.v_taps_bf16_buf),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_into(
          h_cand, out_ple, slot_ids=[slot], col0_buf=(pend_buf if pend_ok else None), prev_arr=ple_b1_prev,
        ),
        meta_preloaded=meta_preloaded_b1,
        vpre_already_launched=can_chain_full,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_b1_prev,
        copy_cand_back=can_chain_full,
        acc_params_preloaded=can_chain_full,
      )
      if can_chain_full:
        assert v_runner._h_cand is not None
        cand_arr = v_runner._h_cand
      self._gdn_pending.pop(slot, None)
      self._gdn_cache_bank = 1 - cur_bank
      n_acc = int(packed_np[0, 0])
      emitted = [int(packed_np[0, 1 + j]) for j in range(n_acc + 1)]
      n_keep = n_acc + 1
      self.token_histories[slot].extend(int(cand_arr[0, j]) for j in range(n_keep))
      self.seq_positions[slot] = anchor + n_keep
      if slot == 0:
        self.seq_pos = self.seq_positions[0]
      self._mtp_slots[slot] = n_acc
      self._mtp_active_slots[slot] = True
      self._dflash2_active_slots[slot] = True
      self._mtp_base_positions[slot] = anchor
      self._mtp_prev_emitted_slots[slot] = emitted
      self._slot_mtp_synced_pos[slot] = -1
      self._invalidate_slot_last_hx(slot)

      ti0 = time.perf_counter()
      df.record_ring_update([slot], [anchor], [n_keep])
      if sync_commit:
        if self.ple_storage is not None:
          self.ple_storage.cancel_spec_prefetch()
        self._run_gdn_commit([slot], [anchor], [n_keep], sync=False, src_rs=[0], banks=[cur_bank])
        Device[self.device].synchronize()
      elif self._gdn_step_caches:
        self._gdn_pending[slot] = (anchor, n_keep, 0, cur_bank, -1)
      ti1 = time.perf_counter()
      if is_conf:
        conf_controller.record_step(
          slot_modes=[slot_mode_b1], pos=anchor, batch_size=1, T_v=cur_tv,
          margins_per_slot=margins_b1, accepted_counts=[n_acc],
          draft_ms=(ts1 - ts0) * 1e3, verify_ms=(ti1 - ts1) * 1e3,
        )
      return emitted, n_acc, {
        "draft_s": ts1 - ts0,
        "ple_overlap_s": v_timing["ple_overlap_s"],
        "verify_post_s": v_timing["verify_post_s"],
        "ingest_s": ti1 - ti0,
        "step_s": ti1 - ts0,
        "cur_tv": float(cur_tv),
      }

    if self.use_cuda_graph:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None
      topv, topi, v_taps_buf, v_timing = v_runner.step(
        vpre_jit, vpost_jit, [slot], cand_arr, [anchor], [prev_slot],
        lambda h_cand: self._lookup_ple_raw([[int(t) for t in h_cand[0]]], slot_ids=[slot]),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_into(
          h_cand, out_ple, slot_ids=[slot], col0_buf=(pend_buf if pend_ok else None), prev_arr=ple_b1_prev,
        ),
        copy_outputs=False,
        meta_preloaded=meta_preloaded_b1,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_b1_prev,
      )
      ple_s = v_timing["ple_overlap_s"]
      vpost_s = v_timing["verify_post_s"]
      top_k_out = int(v_runner.top_k_out)
    else:
      t_e0 = time.perf_counter()
      cand_t = Tensor(cand_arr, dtype=dtypes.int32, device=self.device).realize()
      if is_res_ple:
        assert ple_b1_prev is not None
        ple_t = self._gather_ple_resident_t(
          cand_t,
          Tensor(ple_b1_prev, dtype=dtypes.int64, device=self.device).realize(),
        )
      else:
        ple_raw = self._lookup_ple_raw([[int(t) for t in cand_arr[0]]], slot_ids=[slot])
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((cur_tv, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      meta_t = Tensor(np.array([[anchor, cur_tv, slot, prev_slot]], dtype=np.int32), dtype=dtypes.int32, device=self.device).realize()
      gpmeta_t = Tensor(gpmeta, dtype=dtypes.int32, device=self.device).realize()
      v_taps_buf = Tensor.zeros((1, cur_tv, df.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
      t_e1 = time.perf_counter()
      hx, extra, final_xn = self._run_layers_verify_batch(
        cand_t, ple_t, meta_t, start_layer=0, end_layer=len(self.layers),
        final_hc_norm_w=self.final_hc.hc_norm_w,
        taps_bf16_buf=v_taps_buf, tap_layer_map=df.tap_layer_map,
        t_v_override=cur_tv, use_ro_gdn=True, gdn_prev_meta_buf=gpmeta_t,
      )
      fh, _ = self._gated_residual_pre(
        hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
        pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
      )
      lg = self._lm_head(fh.reshape(cur_tv, self.cfg.hidden_size))
      Tensor.realize(lg, *extra)
      lg_eager = lg.numpy().reshape(1, cur_tv, self.cfg.vocab_size)
      topi = np.argmax(lg_eager, axis=-1).astype(np.int32).reshape(1, cur_tv, 1)
      topv = np.take_along_axis(lg_eager, topi, axis=-1)
      t_e2 = time.perf_counter()
      ple_s = t_e1 - t_e0
      vpost_s = t_e2 - t_e1
      top_k_out = 0
    self._gdn_pending.pop(slot, None)
    self._gdn_cache_bank = 1 - cur_bank

    v_depth = cur_tv - 1
    no_penalties = (rep_pen == 1.0) and (pres_pen == 0.0)
    if (not needs_acc_samp) and no_penalties:
      n_acc = 0
      emitted: list[int] = []
      for k in range(v_depth):
        t_pred = int(topi[0, k, 0])
        if t_pred == int(cand_arr[0, k + 1]):
          emitted.append(t_pred)
          n_acc += 1
        else:
          emitted.append(t_pred)
          break
      else:
        emitted.append(int(topi[0, v_depth, 0]))
    elif needs_acc_samp and no_penalties and 1 <= top_k <= top_k_out:
      assert rng is not None
      emitted, n_acc = _verify_dflash2_topk_block(
        cand_arr[0, 1:], topv[0], topi[0],
        cids_np[0] if (temperature > 0.0 and cids_np is not None) else None,
        cprobs_np[0] if (temperature > 0.0 and cprobs_np is not None) else None,
        temperature, top_p, top_k, min_p, rng,
        alt_temperature=alt_temp, in_thinking=in_thinking,
        think_close_id=think_close_id, think_open_id=think_open_id,
      )
    else:
      v_logits_full_box: list[np.ndarray | None] = [None]

      def _read_single_full() -> np.ndarray:
        if v_logits_full_box[0] is None:
          arr = v_runner.read_vlogits() if v_runner is not None else lg_eager
          assert arr is not None
          v_logits_full_box[0] = arr
        return v_logits_full_box[0][0]

      emitted, n_acc = _verify_dflash2_penalized_or_full_block(
        cand_arr[0, 1:], topv[0], topi[0], _read_single_full,
        cids_np[0] if (temperature > 0.0 and cids_np is not None) else None,
        cprobs_np[0] if (temperature > 0.0 and cprobs_np is not None) else None,
        temperature, top_p, top_k, min_p, rep_pen, pres_pen, seen_tokens, top_k_out, rng,
        alt_temperature=alt_temp, in_thinking=in_thinking,
        think_close_id=think_close_id, think_open_id=think_open_id,
      )

    n_keep = n_acc + 1
    self.token_histories[slot].extend(int(cand_arr[0, j]) for j in range(n_keep))
    self.seq_positions[slot] = anchor + n_keep
    if slot == 0:
      self.seq_pos = self.seq_positions[0]
    self._mtp_slots[slot] = n_acc
    self._mtp_active_slots[slot] = True
    self._dflash2_active_slots[slot] = True
    self._mtp_base_positions[slot] = anchor
    self._mtp_prev_emitted_slots[slot] = emitted
    self._slot_mtp_synced_pos[slot] = -1

    ti0 = time.perf_counter()
    do_sync = bool(sync_commit or not self.use_cuda_graph)
    if sync_commit:
      self._run_gdn_commit([slot], [anchor], [n_keep], sync=False, src_rs=[0], banks=[cur_bank])
    elif self._gdn_step_caches:
      self._gdn_pending[slot] = (anchor, n_keep, 0, cur_bank, -1)
    df.ingest_taps(slot, v_taps_buf, anchor, n_keep, src_batch_idx=0, sync=do_sync)
    ti1 = time.perf_counter()
    if is_conf:
      conf_controller.record_step(
        slot_modes=[slot_mode_b1], pos=anchor, batch_size=1, T_v=cur_tv,
        margins_per_slot=margins_b1, accepted_counts=[n_acc],
        draft_ms=(ts1 - ts0) * 1e3, verify_ms=(ti1 - ts1) * 1e3,
      )

    return emitted, n_acc, {
      "draft_s": ts1 - ts0,
      "ple_overlap_s": ple_s,
      "verify_post_s": vpost_s,
      "ingest_s": ti1 - ti0,
      "step_s": ti1 - ts0,
      "cur_tv": float(cur_tv),
    }

  def dflash2_decode_batch_step(
    self,
    slot_ids: list[int],
    pending_toks: list[int],
    *,
    cur_tv: int = 4,
    params_by_slot: dict[int, dict[str, Any]] | None = None,
    sync_commit: bool = False,
    tree_mode: bool = False,
    conf_controller: Any | None = None,
  ) -> tuple[dict[int, list[int]], dict[int, int], dict[str, float]]:
    """Run one lossless Multi-Way Batched DFlash2 draft + verify + commit step across active slots (B_eff in {1, 2, 3, batch_size})."""
    assert self.dflash2 is not None
    df = self.dflash2
    n_act = len(slot_ids)
    assert 1 <= n_act <= self.batch_size and len(pending_toks) == n_act
    tree_mode = bool(tree_mode)
    is_conf = bool(conf_controller is not None and getattr(conf_controller, "is_confidence_mode", False))
    if conf_controller is not None and tree_mode:
      raise ValueError("conf_controller cannot be combined with tree_mode=True")
    if tree_mode:
      assert df.block_size == 8 and self.t_v >= 8
      cur_tv = 8 if int(cur_tv) not in (4, 8) else int(cur_tv)
    else:
      assert cur_tv in (4, 6, df.block_size) and cur_tv <= self.t_v
    draft_tv = int(cur_tv)
    max_tv = int(cur_tv)
    for sid in slot_ids:
      assert 0 <= sid < self.batch_size
      assert int(self.seq_positions[sid]) + cur_tv <= self.cfg.max_context, (
        f"Slot {sid} exceeded max_context={self.cfg.max_context} (pos={self.seq_positions[sid]}, cur_tv={cur_tv})"
      )
      if not tree_mode:
        self._ensure_slot_rope_ready(sid, int(self.seq_positions[sid]) + cur_tv)

    if n_act == 1:
      b_eff = 1
    elif n_act == 2 and self.batch_size >= 2:
      b_eff = 2
    elif n_act == 3 and self.batch_size >= 3:
      b_eff = 3
    else:
      b_eff = self.batch_size

    n_pad = b_eff - n_act
    padded_sids = [int(s) for s in slot_ids] + [0] * n_pad
    padded_pends = [int(t) for t in pending_toks] + [0] * n_pad
    padded_anchors = [int(self.seq_positions[s]) for s in slot_ids] + [-1] * n_pad
    padded_prev_slots = [
      (int(self._mtp_slots[s]) if self._mtp_active_slots[s] else 0) for s in slot_ids
    ] + [0] * n_pad
    params_map = params_by_slot or {}
    slot_params = [params_map.get(sid) or {} for sid in slot_ids]
    if tree_mode:
      return self._dflash2_tree_step_common(
        slot_ids, padded_sids, padded_pends, padded_anchors, padded_prev_slots,
        slot_params, cur_tv=cur_tv, sync_commit=sync_commit, use_batch_ingest=True,
      )
    padded_temps = [0.0] * b_eff
    padded_alt_temps = [0.0] * b_eff
    padded_in_thk = [0] * b_eff
    padded_tc = [-1] * b_eff
    padded_to = [-1] * b_eff
    padded_seeds = [0] * b_eff
    padded_acc_seeds = [0] * b_eff
    padded_top_ps = [1.0] * b_eff
    padded_min_ps = [0.0] * b_eff
    padded_top_ks = [0] * b_eff
    slot_rngs: list[np.random.Generator | None] = [None] * n_act
    any_sampled = False
    for r, p_r in enumerate(slot_params):
      t_r, alt_r, in_thk_r, tc_r, to_r = _extract_temp_switch(p_r)
      rng_r = p_r.get("rng")
      has_sw = (alt_r != t_r) and (tc_r is not None or to_r is not None)
      needs_acc_samp = (t_r > 0.0) or (has_sw and alt_r > 0.0)
      if needs_acc_samp:
        if rng_r is None:
          rng_r = np.random.default_rng()
        padded_top_ps[r] = float(p_r.get("top_p", 1.0))
        padded_min_ps[r] = float(p_r.get("min_p", 0.0))
        padded_top_ks[r] = int(p_r.get("top_k", 0))
        padded_acc_seeds[r] = int(rng_r.integers(1, (1 << 63) - 1))
      if t_r > 0.0:
        assert rng_r is not None
        padded_temps[r] = t_r
        padded_seeds[r] = int(rng_r.integers(1, (1 << 63) - 1))
        any_sampled = True
      padded_alt_temps[r] = alt_r
      padded_in_thk[r] = 1 if in_thk_r else 0
      padded_tc[r] = tc_r if tc_r is not None else -1
      padded_to[r] = to_r if to_r is not None else -1
      slot_rngs[r] = rng_r

    is_native_draft = (getattr(df.draft_blocks, "__func__", None) is DFlash2Qwen4Drafter.draft_blocks)
    v_runner = None
    vpre_jit = None
    vpost_jit = None
    acc_graph = None
    can_dev_acc = False
    if self.use_cuda_graph:
      v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_verify_runner(b_eff, t_v=cur_tv)
      can_dev_acc = self._can_device_accept(slot_params, is_native_draft, int(v_runner.top_k_out))
      if can_dev_acc:
        acc_graph = self._ensure_dflash2_accept_graph(b_eff, cur_tv)

    ts0 = time.perf_counter()
    chances_np: np.ndarray | None = None
    cids_np: np.ndarray | None = None
    cprobs_np: np.ndarray | None = None
    is_res_ple = self.ple_resident_gpu
    gdn_prep: list[tuple[np.ndarray, int]] = []
    meta_preloaded = False
    pend_arr = getattr(self, "_pend_i32_scratch", None)
    if pend_arr is None or pend_arr.shape != (b_eff, 1):
      pend_arr = np.empty((b_eff, 1), dtype=np.int32)
      self._pend_i32_scratch = pend_arr
    for r in range(b_eff):
      pend_arr[r, 0] = padded_pends[r]
    pend_need = b_eff * max(1, self.num_ple_heads) * self.ple_row_bytes
    pend_buf = getattr(self, "_ple_pend_scratch", None)
    if pend_buf is None or pend_buf.size < pend_need:
      pend_buf = np.empty(pend_need, dtype=np.uint8)
      self._ple_pend_scratch = pend_buf
    pend_ok = False
    ple_prev_arr = self._get_ple_prev_arr(padded_sids) if self.ple_storage is not None else None

    def _on_draft_launched() -> None:
      nonlocal pend_ok, meta_preloaded
      if not gdn_prep:
        gp_m, cb_i = self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
        gdn_prep.append((gp_m, cb_i))
        if (not is_conf) and v_runner is not None:
          v_runner.prepare_meta(padded_sids, padded_anchors, padded_prev_slots, gdn_prev_meta=gp_m)
          if is_res_ple and ple_prev_arr is not None:
            v_runner.prepare_ple_prev(ple_prev_arr)
          meta_preloaded = True
      if (not is_res_ple) and self.ple_storage is not None:
        self.ple_storage.cancel_spec_prefetch()
        pend_ok = self._lookup_ple_into(pend_arr, pend_buf, slot_ids=padded_sids, prev_arr=ple_prev_arr)

    can_chain_full = bool(
      (not is_conf)
      and is_native_draft
      and can_dev_acc
      and is_res_ple
      and n_pad == 0
      and v_runner is not None
      and bool(getattr(v_runner, "allow_chain_vpre", True))
      and v_runner.gexec_verify_pre is not None
      and v_runner.gexec_verify_post is not None
      and v_runner._d_cand is not None
      and all(int(a) >= 0 for a in padded_anchors)
    )
    prepacked_acc_params: np.ndarray | None = None
    if can_chain_full:
      assert v_runner is not None and ple_prev_arr is not None
      gp_m, cb_i = self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
      gdn_prep.append((gp_m, cb_i))
      v_runner.prepare_meta(padded_sids, padded_anchors, padded_prev_slots, gdn_prev_meta=gp_m)
      v_runner.prepare_ple_prev(ple_prev_arr)
      meta_preloaded = True
      has_q_flags = [1 if t_r > 0.0 else 0 for t_r in padded_temps]
      prepacked_acc_params = self._pack_dflash2_accept_params(
        padded_sids, padded_anchors, padded_temps, padded_top_ps, padded_min_ps, padded_top_ks,
        padded_acc_seeds, has_q_flags,
        padded_alt_temps=padded_alt_temps,
        padded_in_thinking=padded_in_thk,
        padded_think_close_ids=padded_tc,
        padded_think_open_ids=padded_to,
      )
      v_runner.prepare_accept_params(prepacked_acc_params)

    draft_kw: dict[str, Any] = (
      {"max_tv": draft_tv, "on_gpu_launched": (None if can_chain_full else _on_draft_launched), "copy_outputs": False}
      if is_native_draft else {}
    )
    if is_conf and is_native_draft:
      draft_kw["capture_margins"] = True
    if can_chain_full:
      assert v_runner is not None and v_runner._d_cand is not None and v_runner.gexec_verify_pre is not None
      draft_kw["chain_vpre_dst"] = (v_runner._d_cand, v_runner._hc_nb, v_runner.gexec_verify_pre)
      draft_kw["sync_on_chain"] = False
    if any_sampled:
      if is_native_draft:
        draft_kw["top_ps"] = padded_top_ps
        draft_kw["min_ps"] = padded_min_ps
        draft_kw["top_ks"] = padded_top_ks
        top_k_lim = int(v_runner.top_k_out) if v_runner is not None else (64 if self.use_cuda_graph else 0)
        draft_kw["need_chances"] = False if can_dev_acc else any(
          float(p_r.get("repetition_penalty", 1.0)) != 1.0
          or float(p_r.get("presence_penalty", 0.0)) != 0.0
          or not (1 <= int(p_r.get("top_k", 0)) <= top_k_lim)
          for p_r in slot_params
        )
      if can_chain_full or (is_conf and can_dev_acc):
        walks = df.draft_blocks(
          padded_sids, padded_pends, padded_anchors, padded_temps, padded_seeds, return_proposal=False, **draft_kw,
        )
      else:
        walks, chances_np, cids_np, cprobs_np = df.draft_blocks(
          padded_sids, padded_pends, padded_anchors, padded_temps, padded_seeds, return_proposal=True, **draft_kw,
        )
    else:
      walks = df.draft_blocks(padded_sids, padded_pends, padded_anchors, padded_temps, padded_seeds, **draft_kw)
    slot_modes_act = ["sampled" if float(padded_temps[r]) > 1e-6 else "greedy" for r in range(n_act)]
    max_anchor_act = max(padded_anchors[:n_act]) if n_act > 0 else 0
    margins_raw = getattr(df, "last_draft_margins", None) if is_conf else None
    margins_act = margins_raw[:n_act] if (margins_raw is not None and len(margins_raw) >= n_act) else None
    if is_conf and max_tv > 4 and margins_act is not None:
      cur_tv = int(conf_controller.choose_tv(
        margins_act, slot_modes_act, max_tv=max_tv, batch_size=b_eff, max_context=max_anchor_act,
      ))
    if is_conf and cur_tv != draft_tv:
      if self.use_cuda_graph:
        v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_verify_runner(b_eff, t_v=cur_tv)
        if can_dev_acc:
          acc_graph = self._ensure_dflash2_accept_graph(b_eff, cur_tv)
          if any_sampled:
            df.copy_draft_proposal_slice_dev(b_eff, draft_tv - 1, cur_tv - 1)
      if cids_np is not None:
        cids_np = np.ascontiguousarray(cids_np[:, : cur_tv - 1])
      if cprobs_np is not None:
        cprobs_np = np.ascontiguousarray(cprobs_np[:, : cur_tv - 1])
    if can_chain_full:
      cand_arr = np.empty((0, cur_tv), dtype=np.int32)
    else:
      if cur_tv == walks.shape[1] and walks.dtype == np.int32 and walks.flags.c_contiguous:
        cand_arr = walks
      else:
        cand_arr = np.ascontiguousarray(walks[:, :cur_tv], dtype=np.int32)
      if n_pad > 0:
        cand_arr[n_act:, :] = 0
    ts1 = time.perf_counter()

    lg_eager: np.ndarray | None = None
    gpmeta, cur_bank = gdn_prep[0] if gdn_prep else self._prepare_gdn_verify_meta(slot_ids, padded_sids, padded_anchors)
    if can_dev_acc:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None and acc_graph is not None
      use_col0 = pend_buf if pend_ok else None
      spec_cb = None
      if (
        (not is_res_ple)
        and self.ple_storage is not None
        and self.ple_meta is not None
        and ple_prev_arr is not None
        and b_eff >= 2
        and any_sampled
        and cids_np is not None
        and cprobs_np is not None
      ):
        spec_budget = (1024 if cur_tv >= 6 else 768) if b_eff >= 4 else 384
        ple_st = self.ple_storage
        ple_m = self.ple_meta

        def _on_vpost_launched_dev() -> None:
          ple_st.submit_spec_prefetch(
            cand_arr, cids_np, cprobs_np, ple_prev_arr,
            ple_m["eos"], ple_m["multipliers"], ple_m["sizes"], ple_m["offsets"],
            budget=spec_budget,
          )

        spec_cb = _on_vpost_launched_dev

      if prepacked_acc_params is not None:
        acc_params = prepacked_acc_params
      else:
        has_q_flags = [1 if t_r > 0.0 else 0 for t_r in padded_temps]
        acc_params = self._pack_dflash2_accept_params(
          padded_sids, padded_anchors, padded_temps, padded_top_ps, padded_min_ps, padded_top_ks,
          padded_acc_seeds, has_q_flags,
          padded_alt_temps=padded_alt_temps,
          padded_in_thinking=padded_in_thk,
          padded_think_close_ids=padded_tc,
          padded_think_open_ids=padded_to,
        )
      packed_np, _v_taps_buf, v_timing = v_runner.step_device_accept(
        vpre_jit, vpost_jit, acc_graph, padded_sids,
        (None if can_chain_full else cand_arr),
        padded_anchors, padded_prev_slots, acc_params,
        lambda h_cand: self._lookup_ple_raw(h_cand.tolist(), slot_ids=padded_sids),
        lambda: df.run_ingest_taps_batch_dev(b_eff, cur_tv, v_runner.v_taps_bf16_buf),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_into(
          h_cand, out_ple, slot_ids=padded_sids, col0_buf=use_col0, prev_arr=ple_prev_arr,
        ),
        meta_preloaded=meta_preloaded,
        on_vpost_launched=spec_cb,
        vpre_already_launched=can_chain_full,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_prev_arr,
        copy_cand_back=can_chain_full,
        acc_params_preloaded=can_chain_full,
      )
      if can_chain_full:
        assert v_runner._h_cand is not None
        cand_arr = v_runner._h_cand
      if spec_cb is not None and self.ple_storage is not None:
        self.ple_storage.cancel_spec_prefetch()
      for sid in slot_ids:
        self._gdn_pending.pop(sid, None)
      self._gdn_cache_bank = 1 - cur_bank

      emitted_by_slot: dict[int, list[int]] = {}
      acc_by_slot: dict[int, int] = {}
      padded_nkeeps = [0] * b_eff
      for r, sid in enumerate(slot_ids):
        anchor = padded_anchors[r]
        n_acc = int(packed_np[r, 0])
        emitted = [int(packed_np[r, 1 + j]) for j in range(n_acc + 1)]
        n_keep = n_acc + 1
        padded_nkeeps[r] = n_keep
        self.token_histories[sid].extend(cand_arr[r, :n_keep].tolist())
        self.seq_positions[sid] = anchor + n_keep
        if sid == 0:
          self.seq_pos = self.seq_positions[0]
        self._mtp_slots[sid] = n_acc
        self._mtp_active_slots[sid] = True
        self._dflash2_active_slots[sid] = True
        self._mtp_base_positions[sid] = anchor
        self._mtp_prev_emitted_slots[sid] = emitted
        self._slot_mtp_synced_pos[sid] = -1
        self._invalidate_slot_last_hx(sid)
        emitted_by_slot[sid] = emitted
        acc_by_slot[sid] = n_acc

      ti0 = time.perf_counter()
      df.record_ring_update(padded_sids, padded_anchors, padded_nkeeps)
      if sync_commit:
        if self.ple_storage is not None:
          self.ple_storage.cancel_spec_prefetch()
        self._run_gdn_commit(
          padded_sids, padded_anchors, padded_nkeeps, sync=False,
          src_rs=list(range(b_eff)), banks=[cur_bank] * b_eff,
        )
        Device[self.device].synchronize()
      elif self._gdn_step_caches:
        for r, sid in enumerate(slot_ids):
          self._gdn_pending[sid] = (padded_anchors[r], padded_nkeeps[r], r, cur_bank, -1)
      ti1 = time.perf_counter()
      if is_conf:
        conf_controller.record_step(
          slot_modes=slot_modes_act, pos=max_anchor_act, batch_size=b_eff, T_v=cur_tv,
          margins_per_slot=margins_act, accepted_counts=[acc_by_slot[s] for s in slot_ids],
          draft_ms=(ts1 - ts0) * 1e3, verify_ms=(ti1 - ts1) * 1e3,
        )
      return emitted_by_slot, acc_by_slot, {
        "draft_s": ts1 - ts0,
        "ple_overlap_s": v_timing["ple_overlap_s"],
        "verify_post_s": v_timing["verify_post_s"],
        "ingest_s": ti1 - ti0,
        "step_s": ti1 - ts0,
        "b_eff": float(b_eff),
        "cur_tv": float(cur_tv),
      }

    if self.use_cuda_graph:
      assert v_runner is not None and vpre_jit is not None and vpost_jit is not None
      use_col0 = pend_buf if pend_ok else None
      spec_cb = None
      if (
        (not is_res_ple)
        and self.ple_storage is not None
        and self.ple_meta is not None
        and ple_prev_arr is not None
        and b_eff >= 2
        and any_sampled
        and cids_np is not None
        and cprobs_np is not None
      ):
        spec_budget = (1024 if cur_tv >= 6 else 768) if b_eff >= 4 else 384
        ple_st = self.ple_storage
        ple_m = self.ple_meta

        def _on_vpost_launched() -> None:
          ple_st.submit_spec_prefetch(
            cand_arr, cids_np, cprobs_np, ple_prev_arr,
            ple_m["eos"], ple_m["multipliers"], ple_m["sizes"], ple_m["offsets"],
            budget=spec_budget,
          )

        spec_cb = _on_vpost_launched

      topv, topi, v_taps_buf, v_timing = v_runner.step(
        vpre_jit, vpost_jit, padded_sids, cand_arr, padded_anchors, padded_prev_slots,
        lambda h_cand: self._lookup_ple_raw(h_cand.tolist(), slot_ids=padded_sids),
        gdn_prev_meta=gpmeta,
        ple_lookup_into_fn=lambda h_cand, out_ple: self._lookup_ple_into(
          h_cand, out_ple, slot_ids=padded_sids, col0_buf=use_col0, prev_arr=ple_prev_arr,
        ),
        copy_outputs=False,
        meta_preloaded=meta_preloaded,
        on_vpost_launched=spec_cb,
        resident_ple=is_res_ple,
        ple_prev_arr=ple_prev_arr,
      )
      if spec_cb is not None and self.ple_storage is not None:
        self.ple_storage.cancel_spec_prefetch()
      ple_s = v_timing["ple_overlap_s"]
      vpost_s = v_timing["verify_post_s"]
      top_k_out = int(v_runner.top_k_out)
    else:
      t_e0 = time.perf_counter()
      cand_t = Tensor(cand_arr, dtype=dtypes.int32, device=self.device).realize()
      if is_res_ple:
        assert ple_prev_arr is not None
        ple_t = self._gather_ple_resident_t(
          cand_t,
          Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device).realize(),
        )
      else:
        ple_raw = self._lookup_ple_raw(cand_arr.tolist(), slot_ids=padded_sids)
        ple_t = (
          Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
          if ple_raw is not None else Tensor.zeros((b_eff * cur_tv, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        )
      meta_np = np.zeros((b_eff, 4), dtype=np.int32)
      for r in range(b_eff):
        if padded_anchors[r] < 0:
          meta_np[r, :] = (-1, 0, padded_sids[r], 0)
        else:
          meta_np[r, :] = (padded_anchors[r], cur_tv, padded_sids[r], padded_prev_slots[r])
      meta_t = Tensor(meta_np, dtype=dtypes.int32, device=self.device).realize()
      gpmeta_t = Tensor(gpmeta, dtype=dtypes.int32, device=self.device).realize()
      v_taps_buf = Tensor.zeros((b_eff, cur_tv, df.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
      t_e1 = time.perf_counter()
      hx, extra, final_xn = self._run_layers_verify_batch(
        cand_t, ple_t, meta_t, start_layer=0, end_layer=len(self.layers),
        final_hc_norm_w=self.final_hc.hc_norm_w,
        taps_bf16_buf=v_taps_buf, tap_layer_map=df.tap_layer_map,
        t_v_override=cur_tv, use_ro_gdn=True, gdn_prev_meta_buf=gpmeta_t,
      )
      fh, _ = self._gated_residual_pre(
        hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
        pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
      )
      lg = self._lm_head(fh.reshape(b_eff * cur_tv, self.cfg.hidden_size))
      Tensor.realize(lg, *extra)
      lg_eager = lg.numpy().reshape(b_eff, cur_tv, self.cfg.vocab_size)
      topi = np.argmax(lg_eager, axis=-1).astype(np.int32).reshape(b_eff, cur_tv, 1)
      topv = np.take_along_axis(lg_eager, topi, axis=-1)
      t_e2 = time.perf_counter()
      ple_s = t_e1 - t_e0
      vpost_s = t_e2 - t_e1
      top_k_out = 0
    for sid in slot_ids:
      self._gdn_pending.pop(sid, None)
    self._gdn_cache_bank = 1 - cur_bank

    v_logits_full: np.ndarray | None = None

    def _read_batch_full() -> np.ndarray:
      nonlocal v_logits_full
      if v_logits_full is None:
        v_logits_full = v_runner.read_vlogits() if v_runner is not None else lg_eager
        assert v_logits_full is not None
      return v_logits_full

    emitted_by_slot: dict[int, list[int]] = {}
    acc_by_slot: dict[int, int] = {}
    padded_nkeeps = [0] * b_eff
    v_depth = cur_tv - 1

    for r, sid in enumerate(slot_ids):
      p = slot_params[r]
      temperature, alt_temp, in_thk, tc_id, to_id = _extract_temp_switch(p)
      top_p = float(p.get("top_p", 1.0))
      top_k = int(p.get("top_k", 0))
      min_p = float(p.get("min_p", 0.0))
      rep_pen = float(p.get("repetition_penalty", 1.0))
      pres_pen = float(p.get("presence_penalty", 0.0))
      seen_tokens = p.get("seen_tokens")
      rng = slot_rngs[r]
      use_q = (temperature > 0.0 and chances_np is not None and cids_np is not None and cprobs_np is not None)
      has_sw = (alt_temp != temperature) and (tc_id is not None or to_id is not None)
      needs_acc_samp = (temperature > 0.0) or (has_sw and alt_temp > 0.0)

      no_penalties = (rep_pen == 1.0) and (pres_pen == 0.0)
      if (not needs_acc_samp) and no_penalties:
        n_acc = 0
        emitted: list[int] = []
        for k in range(v_depth):
          t_pred = int(topi[r, k, 0])
          if t_pred == int(cand_arr[r, k + 1]):
            emitted.append(t_pred)
            n_acc += 1
          else:
            emitted.append(t_pred)
            break
        else:
          emitted.append(int(topi[r, v_depth, 0]))
      elif needs_acc_samp and no_penalties and 1 <= top_k <= top_k_out:
        assert rng is not None
        emitted, n_acc = _verify_dflash2_topk_block(
          cand_arr[r, 1:], topv[r], topi[r], cids_np[r] if use_q else None,
          cprobs_np[r] if use_q else None, temperature, top_p, top_k, min_p, rng,
          alt_temperature=alt_temp, in_thinking=in_thk,
          think_close_id=tc_id, think_open_id=to_id,
        )
      else:
        emitted, n_acc = _verify_dflash2_penalized_or_full_block(
          cand_arr[r, 1:], topv[r], topi[r], lambda r_idx=r: _read_batch_full()[r_idx],
          cids_np[r] if use_q else None,
          cprobs_np[r] if use_q else None,
          temperature, top_p, top_k, min_p, rep_pen, pres_pen, seen_tokens, top_k_out, rng,
          alt_temperature=alt_temp, in_thinking=in_thk,
          think_close_id=tc_id, think_open_id=to_id,
        )

      anchor = padded_anchors[r]
      n_keep = n_acc + 1
      padded_nkeeps[r] = n_keep
      self.token_histories[sid].extend(cand_arr[r, :n_keep].tolist())
      self.seq_positions[sid] = anchor + n_keep
      if sid == 0:
        self.seq_pos = self.seq_positions[0]
      self._mtp_slots[sid] = n_acc
      self._mtp_active_slots[sid] = True
      self._dflash2_active_slots[sid] = True
      self._mtp_base_positions[sid] = anchor
      self._mtp_prev_emitted_slots[sid] = emitted
      self._slot_mtp_synced_pos[sid] = -1
      emitted_by_slot[sid] = emitted
      acc_by_slot[sid] = n_acc

    ti0 = time.perf_counter()
    do_sync = bool(sync_commit or not self.use_cuda_graph)
    if sync_commit:
      self._run_gdn_commit(
        padded_sids, padded_anchors, padded_nkeeps, sync=False,
        src_rs=list(range(b_eff)), banks=[cur_bank] * b_eff,
      )
    elif self._gdn_step_caches:
      for r, sid in enumerate(slot_ids):
        self._gdn_pending[sid] = (padded_anchors[r], padded_nkeeps[r], r, cur_bank, -1)
    df.ingest_taps_batch(padded_sids, v_taps_buf, padded_anchors, padded_nkeeps, sync=do_sync)
    ti1 = time.perf_counter()
    if is_conf:
      conf_controller.record_step(
        slot_modes=slot_modes_act, pos=max_anchor_act, batch_size=b_eff, T_v=cur_tv,
        margins_per_slot=margins_act, accepted_counts=[acc_by_slot[s] for s in slot_ids],
        draft_ms=(ts1 - ts0) * 1e3, verify_ms=(ti1 - ts1) * 1e3,
      )

    return emitted_by_slot, acc_by_slot, {
      "draft_s": ts1 - ts0,
      "ple_overlap_s": ple_s,
      "verify_post_s": vpost_s,
      "ingest_s": ti1 - ti0,
      "step_s": ti1 - ts0,
      "b_eff": float(b_eff),
      "cur_tv": float(cur_tv),
    }

  def generate_dflash2(self, prompt_tokens: list[int], max_new_tokens: int = 128,
                       stop_ids: set[int] | None = None, adaptive_tv: bool = True,
                       tree_mode: bool = False, conf_sched: bool = False) -> dict:
    """Lossless greedy generation using standalone DFlash2 block-diffusion or small-tree drafter."""
    assert self.dflash2 is not None and len(prompt_tokens) > 0 and max_new_tokens > 0
    if conf_sched and tree_mode:
      raise ValueError("conf_sched=True cannot be combined with tree_mode=True")
    if conf_sched and not adaptive_tv:
      raise ValueError("conf_sched=True cannot be combined with adaptive_tv=False")
    df = self.dflash2
    assert self.t_v >= df.block_size
    use_tree = bool(tree_mode and df.block_size == 8)
    tree_used = use_tree
    conf_ctrl = DFlash2ConfidenceController(mode="conf") if conf_sched else None
    stop = {self.cfg.eos_token_id, self.cfg.eot_token_id} if stop_ids is None else set(stop_ids)

    t_pf0 = time.perf_counter()
    logits = self.prefill_slot(0, prompt_tokens, reset_slot=True, sync_dflash2=True)
    first_tok = int(np.argmax(logits.numpy()[0]))
    t_pf1 = time.perf_counter()

    generated: list[int] = [first_tok]
    step_times: list[float] = []
    draft_times: list[float] = []
    ple_times: list[float] = []
    vpost_times: list[float] = []
    ingest_times: list[float] = []
    acc_counts: list[int] = []
    emit_counts: list[int] = []
    was_warmups: list[bool] = []
    tv4_steps = 0
    tv6_steps = 0
    tv8_steps = 0

    pending_tok = first_tok
    prev_slot = 0
    self._mtp_slots[0] = 0
    self._mtp_active_slots[0] = True
    self._dflash2_active_slots[0] = True
    anchor = int(self.seq_positions[0])
    cur_tv = df.block_size
    ema_acc = 3.5

    if first_tok not in stop and max_new_tokens > 1:
      hit_stop = False
      is_native_draft = (getattr(df.draft_blocks, "__func__", None) is DFlash2Qwen4Drafter.draft_blocks)
      while len(generated) < max_new_tokens:
        if conf_ctrl is not None:
          rem_ctx = self.cfg.max_context - anchor
          if rem_ctx >= df.block_size:
            max_tv = df.block_size
          elif rem_ctx >= 6:
            max_tv = 6
          elif rem_ctx >= 4:
            max_tv = 4
          else:
            break
          d_st_w = df._draft_states.get(1) if max_tv == df.block_size else df._draft_states_short.get((1, max_tv - 1))
          d_cap_w = bool(d_st_w is not None and d_st_w[0].is_captured)
          cand_tvs_w = [tv_c for tv_c in (4, 6, 8) if tv_c <= max_tv]
          v_cap_w = all(
            (ve := self._dflash2_verify_runners.get((1, tv_c))) is not None and bool(ve[0].is_captured)
            for tv_c in cand_tvs_w
          )
          if self.use_device_accept:
            ig_cap_w = all(
              (ig_st := df._ingest_batch_states.get((1, tv_c))) is not None and bool(ig_st[0].is_captured)
              for tv_c in cand_tvs_w
            )
          else:
            ig_cap_w = bool(df._ingest_blk_graph.is_captured)
          is_warm_step = bool(self.use_cuda_graph and (not d_cap_w or not v_cap_w or not ig_cap_w))
          emitted, n_acc, t_d = self.dflash2_decode_step(
            0, pending_tok, cur_tv=max_tv, sync_commit=False, tree_mode=False, conf_controller=conf_ctrl,
          )
          used_tv = int(t_d.get("cur_tv", max_tv))
          if used_tv == 4:
            tv4_steps += 1
          elif used_tv == 6:
            tv6_steps += 1
          else:
            tv8_steps += 1
          n_keep = n_acc + 1
          prev_slot = int(self._mtp_slots[0])
          anchor += n_keep
          pending_tok = emitted[-1]
          step_times.append(t_d["step_s"])
          draft_times.append(t_d["draft_s"])
          ple_times.append(t_d["ple_overlap_s"])
          vpost_times.append(t_d["verify_post_s"])
          ingest_times.append(t_d["ingest_s"])
          acc_counts.append(n_acc)
          was_warmups.append(is_warm_step)
          added, hit_stop = _append_step_tokens(generated, emitted, stop, max_new_tokens)
          emit_counts.append(added)
          if hit_stop:
            break
          continue
        if anchor + cur_tv > self.cfg.max_context:
          if cur_tv > 4 and anchor + 4 <= self.cfg.max_context:
            cur_tv = 4
            use_tree = False
          else:
            break
        if use_tree:
          d_st0 = getattr(df, "_draft_tree_states", {}).get((1, cur_tv - 1))
          d_cap = bool(d_st0 is not None and d_st0[0].is_captured)
          v_ent0 = getattr(self, "_dflash2_tree_verify_runners", {}).get((1, cur_tv))
          v_cap = bool(v_ent0 is not None and v_ent0[0].is_captured)
          if self._can_device_accept([{}], True, int(v_ent0[0].top_k_out) if v_ent0 is not None else 0):
            tc_devs = getattr(self, "_tree_commit_dev_graphs", None)
            tc_cap = bool(tc_devs and any(k[0] == 1 and k[1] == cur_tv and v.is_captured for k, v in tc_devs.items()))
            ig_st = df._ingest_batch_states.get((1, cur_tv))
            ig_cap = bool(ig_st is not None and ig_st[0].is_captured)
          else:
            tc_ents = getattr(self, "_tree_commit_graphs", None)
            tc_cap = bool(tc_ents and any(k[0] == 1 and k[1] == cur_tv and v[0].is_captured for k, v in tc_ents.items()))
            ig_cap = bool(df._ingest_blk_graph.is_captured)
          is_warm_step = bool(self.use_cuda_graph and (not d_cap or not v_cap or not tc_cap or not ig_cap))
          em_map, acc_map, t_d = self._dflash2_tree_step_common(
            [0], [0], [pending_tok], [anchor], [prev_slot], [{}],
            cur_tv=cur_tv, sync_commit=False, use_batch_ingest=False,
          )
          emitted = em_map[0]
          n_acc = acc_map[0]
          n_keep = n_acc + 1
          prev_slot = int(self._mtp_slots[0])
          anchor += n_keep
          pending_tok = emitted[-1]
          if cur_tv == 4:
            tv4_steps += 1
          else:
            tv8_steps += 1
          if adaptive_tv and df.block_size == 8:
            ema_acc = 0.65 * ema_acc + 0.35 * float(n_acc)
            if cur_tv == 8 and len(step_times) >= 2 and ema_acc < 1.50:
              cur_tv = 4
            elif cur_tv == 4 and (ema_acc >= 1.80 or n_acc == 3):
              cur_tv = 8
              if n_acc == 3:
                ema_acc = max(ema_acc, 2.20)
          step_times.append(t_d["step_s"])
          draft_times.append(t_d["draft_s"])
          ple_times.append(t_d["ple_overlap_s"])
          vpost_times.append(t_d["verify_post_s"])
          ingest_times.append(t_d["ingest_s"])
          acc_counts.append(n_acc)
          was_warmups.append(is_warm_step)
          added, hit_stop = _append_step_tokens(generated, emitted, stop, max_new_tokens)
          emit_counts.append(added)
          if hit_stop:
            break
          continue
        d_st0 = df._draft_states.get(1) if cur_tv == df.block_size else df._draft_states_short.get((1, cur_tv - 1))
        d_cap = bool(d_st0 is not None and d_st0[0].is_captured)
        v_ent0 = self._dflash2_verify_runners.get((1, cur_tv))
        v_cap = bool(v_ent0 is not None and v_ent0[0].is_captured)
        is_warm_step = bool(self.use_cuda_graph and (not d_cap or not v_cap or not df._ingest_blk_graph.is_captured))

        ts0 = time.perf_counter()
        is_res_ple = self.ple_resident_gpu
        prefetch_fn = (lambda: self._lookup_ple_raw([[int(pending_tok)]], slot_ids=[0])) if (self.ple_storage is not None and not is_res_ple) else None
        draft_kw: dict[str, Any] = {"max_tv": cur_tv, "on_gpu_launched": prefetch_fn} if is_native_draft else {}
        walks = df.draft_blocks([0], [pending_tok], [anchor], [0.0], [0], **draft_kw)
        cand_arr = np.ascontiguousarray(walks[:, :cur_tv], dtype=np.int32)
        ts1 = time.perf_counter()

        ple_prev_arr = self._get_ple_prev_arr([0]) if is_res_ple else None
        gpmeta, cur_bank = self._prepare_gdn_verify_meta([0], [0], [anchor])
        if self.use_cuda_graph:
          v_runner, vpre_jit, vpost_jit = self._ensure_dflash2_verify_runner(1, t_v=cur_tv)
          _, topi, v_taps_buf, v_timing = v_runner.step(
            vpre_jit, vpost_jit, [0], cand_arr, [anchor], [prev_slot],
            lambda h_cand: self._lookup_ple_raw([[int(t) for t in h_cand[0]]], slot_ids=[0]),
            gdn_prev_meta=gpmeta,
            resident_ple=is_res_ple,
            ple_prev_arr=ple_prev_arr,
          )
          ple_s = v_timing["ple_overlap_s"]
          vpost_s = v_timing["verify_post_s"]
        else:
          t_e0 = time.perf_counter()
          cand_t = Tensor(cand_arr, dtype=dtypes.int32, device=self.device).realize()
          if is_res_ple:
            assert ple_prev_arr is not None
            ple_t = self._gather_ple_resident_t(
              cand_t,
              Tensor(ple_prev_arr, dtype=dtypes.int64, device=self.device).realize(),
            )
          else:
            ple_raw = self._lookup_ple_raw([[int(t) for t in cand_arr[0]]], slot_ids=[0])
            ple_t = (
              Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
              if ple_raw is not None else Tensor.zeros((cur_tv, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
            )
          meta_t = Tensor(np.array([[anchor, cur_tv, 0, prev_slot]], dtype=np.int32), dtype=dtypes.int32, device=self.device).realize()
          gpmeta_t = Tensor(gpmeta, dtype=dtypes.int32, device=self.device).realize()
          v_taps_buf = Tensor.zeros((1, cur_tv, df.num_taps, self.cfg.hidden_size), dtype=dtypes.bfloat16, device=self.device).realize()
          t_e1 = time.perf_counter()
          hx, extra, final_xn = self._run_layers_verify_batch(
            cand_t, ple_t, meta_t, start_layer=0, end_layer=len(self.layers),
            final_hc_norm_w=self.final_hc.hc_norm_w,
            taps_bf16_buf=v_taps_buf, tap_layer_map=df.tap_layer_map,
            t_v_override=cur_tv, use_ro_gdn=True, gdn_prev_meta_buf=gpmeta_t,
          )
          fh, _ = self._gated_residual_pre(
            hx, self.final_hc, pos_buf=None, pre_normed_xn=final_xn,
            pre_normed_is_bf16=(final_xn is not None and final_xn.dtype == dtypes.uint16),
          )
          lg = self._lm_head(fh.reshape(cur_tv, self.cfg.hidden_size))
          Tensor.realize(lg, *extra)
          topi = np.argmax(lg.numpy(), axis=-1).astype(np.int32).reshape(1, cur_tv, 1)
          t_e2 = time.perf_counter()
          ple_s = t_e1 - t_e0
          vpost_s = t_e2 - t_e1
        self._gdn_pending.pop(0, None)
        self._gdn_cache_bank = 1 - cur_bank

        n_acc = 0
        emitted: list[int] = []
        v_depth = cur_tv - 1
        for k in range(v_depth):
          t_pred = int(topi[0, k, 0])
          if t_pred == int(cand_arr[0, k + 1]):
            emitted.append(t_pred)
            n_acc += 1
          else:
            emitted.append(t_pred)
            break
        else:
          emitted.append(int(topi[0, v_depth, 0]))

        if cur_tv == 4:
          tv4_steps += 1
        else:
          tv8_steps += 1

        n_keep = n_acc + 1
        self.token_histories[0].extend(int(cand_arr[0, j]) for j in range(n_keep))
        self.seq_positions[0] = anchor + n_keep
        self.seq_pos = self.seq_positions[0]
        prev_slot = n_acc
        self._mtp_slots[0] = prev_slot
        self._mtp_base_positions[0] = anchor
        self._mtp_prev_emitted_slots[0] = emitted

        # Zero-sync pipelining: defer GDN commit into next step's verify_ro and launch ingest_taps async.
        ti0 = time.perf_counter()
        if self._gdn_step_caches:
          self._gdn_pending[0] = (anchor, n_keep, 0, cur_bank, -1)
        df.ingest_taps(0, v_taps_buf, anchor, n_keep, src_batch_idx=0, sync=not self.use_cuda_graph)
        ti1 = time.perf_counter()

        anchor += n_keep
        pending_tok = emitted[-1]

        step_times.append(ti1 - ts0)
        draft_times.append(ts1 - ts0)
        ple_times.append(ple_s)
        vpost_times.append(vpost_s)
        ingest_times.append(ti1 - ti0)
        acc_counts.append(n_acc)
        was_warmups.append(is_warm_step)

        if adaptive_tv and df.block_size == 8:
          ema_acc = 0.65 * ema_acc + 0.35 * float(n_acc)
          if cur_tv == 8 and len(step_times) >= 2 and ema_acc < 1.6:
            cur_tv = 4
          elif cur_tv == 4 and (ema_acc > 2.3 or n_acc == 3):
            cur_tv = 8
            if n_acc == 3:
              ema_acc = max(ema_acc, 3.0)

        added, hit_stop = _append_step_tokens(generated, emitted, stop, max_new_tokens)
        emit_counts.append(added)
        if hit_stop:
          break

      self.flush_pending_gdn_commit(sync=False)
      if not hit_stop and len(generated) < max_new_tokens and int(self.seq_positions[0]) < self.cfg.max_context:
        self._dflash2_active_slots[0] = False
        while len(generated) < max_new_tokens and int(self.seq_positions[0]) < self.cfg.max_context:
          ts0_t = time.perf_counter()
          next_tok, _ = self.decode_slot_step(0, pending_tok, return_logits=False)
          ts1_t = time.perf_counter()
          generated.append(next_tok)
          pending_tok = next_tok
          step_times.append(ts1_t - ts0_t)
          draft_times.append(0.0)
          ple_times.append(0.0)
          vpost_times.append(ts1_t - ts0_t)
          ingest_times.append(0.0)
          acc_counts.append(0)
          emit_counts.append(1)
          was_warmups.append(False)
          if next_tok in stop:
            hit_stop = True
            break
      if self.use_cuda_graph:
        Device[self.device].synchronize()

    pf_s = t_pf1 - t_pf0
    v_entry = (
      (getattr(self, "_dflash2_tree_verify_runners", {}).get((1, 8)) or getattr(self, "_dflash2_tree_verify_runners", {}).get((1, 4)))
      if tree_used
      else (self._dflash2_verify_runners.get((1, df.block_size)) or self._dflash2_verify_runners.get((1, 4)))
    )
    v_runner = v_entry[0] if v_entry is not None else None
    keep_idx = [i for i, w in enumerate(was_warmups) if not w]
    if not keep_idx:
      keep_idx = list(range(len(step_times)))
    st_s = [step_times[i] for i in keep_idx]
    st_d = [draft_times[i] for i in keep_idx]
    st_p = [ple_times[i] for i in keep_idx]
    st_v = [vpost_times[i] for i in keep_idx]
    st_i = [ingest_times[i] for i in keep_idx]
    st_a = [acc_counts[i] for i in keep_idx]
    st_e = [emit_counts[i] for i in keep_idx]

    steady_toks = sum(st_e)
    steady_time = sum(st_s)
    d_st = (
      (getattr(df, "_draft_tree_states", {}).get((1, 7)) or getattr(df, "_draft_tree_states", {}).get((1, 3)))
      if tree_used
      else (df._draft_states.get(1) or df._draft_states_short.get((1, 3)))
    )
    d_nodes = d_st[0].num_nodes if d_st is not None else 0
    c_ent = self._gdn_commit_graphs.get(1)
    c_nodes = c_ent[0].num_nodes if c_ent is not None else 0
    return {
      "tokens": generated,
      "prompt_len": len(prompt_tokens),
      "prefill_s": pf_s,
      "prefill_tok_s": len(prompt_tokens) / max(pf_s, 1e-9),
      "block_size": df.block_size,
      "dflash2_depth": df.depth,
      "adaptive_tv": bool(adaptive_tv),
      "tree_mode": bool(tree_used),
      "tv4_steps": tv4_steps,
      "tv6_steps": tv6_steps,
      "tv8_steps": tv8_steps,
      "conf_stats": conf_ctrl.stats() if conf_ctrl is not None else None,
      "decode_steps": len(step_times),
      "steady_steps": len(st_s),
      "steady_tokens": steady_toks,
      "decode_steady_s": steady_time,
      "decode_steady_tok_s": steady_toks / max(steady_time, 1e-9) if st_s else 0.0,
      "avg_accepted": (sum(acc_counts) / len(acc_counts)) if acc_counts else 0.0,
      "steady_avg_accepted": (sum(st_a) / len(st_a)) if st_a else 0.0,
      "steady_avg_emitted": (steady_toks / len(st_s)) if st_s else 0.0,
      "draft_ms": (sum(st_d) * 1e3 / len(st_d)) if st_d else 0.0,
      "ple_overlap_ms": (sum(st_p) * 1e3 / len(st_p)) if st_p else 0.0,
      "verify_post_ms": (sum(st_v) * 1e3 / len(st_v)) if st_v else 0.0,
      "ingest_ms": (sum(st_i) * 1e3 / len(st_i)) if st_i else 0.0,
      "step_ms": (steady_time * 1e3 / len(st_s)) if st_s else 0.0,
      "step_med_ms": round(float(np.median(st_s)) * 1e3, 2) if st_s else 0.0,
      "graph_nodes_draft": d_nodes,
      "graph_nodes_ingest": df._ingest_blk_graph.num_nodes,
      "graph_nodes_commit": c_nodes,
      "graph_nodes_vpre": v_runner.num_nodes_vpre if v_runner is not None else 0,
      "graph_nodes_vpost": v_runner.num_nodes_vpost if v_runner is not None else 0,
      "stripped_nodes": sum(e[0].num_stripped_nodes for e in self._dflash2_verify_runners.values())
        + sum(e[0].num_stripped_nodes for e in getattr(self, "_dflash2_tree_verify_runners", {}).values())
        + sum(e[0].num_stripped_nodes for e in getattr(self, "_tree_commit_graphs", {}).values())
        + (d_st[0].num_stripped_nodes if d_st is not None else 0)
        + df._ingest_blk_graph.num_stripped_nodes
        + (c_ent[0].num_stripped_nodes if c_ent is not None else 0),
    }


def _quantize_mxfp8_lm_head_to_nvfp4(lm_mxfp8: MXFP8Weight, chunk_rows: int = 16384) -> NVFP4ExpertStack:
  """Chunk-dequantize an MXFP8 lm_head on GPU and re-quantize to NVFP4 with a single global scale2."""
  O, I = (int(d) for d in lm_mxfp8.w.shape)
  dev = lm_mxfp8.w.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  amax = 0.0
  for r0 in range(0, O, chunk_rows):
    r1 = min(r0 + chunk_rows, O)
    dq = dequant_mxfp8_cuda(lm_mxfp8.w[r0:r1].contiguous(), lm_mxfp8.s[r0:r1].contiguous()).realize()
    chunk_amax = float(dq.abs().max().numpy())
    if chunk_amax > amax:
      amax = chunk_amax
    del dq
  scale2_val = float(np.float32(amax / (6.0 * 448.0))) if amax > 0.0 else 1.0
  scale2_t = Tensor(np.array([scale2_val], dtype=np.float32), dtype=dtypes.float32, device=dev).realize()

  w_chunks: list[Tensor] = []
  s_chunks: list[Tensor] = []
  for r0 in range(0, O, chunk_rows):
    r1 = min(r0 + chunk_rows, O)
    dq = dequant_mxfp8_cuda(lm_mxfp8.w[r0:r1].contiguous(), lm_mxfp8.s[r0:r1].contiguous()).realize()
    w4_c, s4_c, _ = quantize_nvfp4_cuda(dq, scale2_override=scale2_t)
    Tensor.realize(w4_c, s4_c)
    w_chunks.append(w4_c)
    s_chunks.append(s4_c)
    del dq
  w4_cat = w_chunks[0] if len(w_chunks) == 1 else w_chunks[0].cat(*w_chunks[1:], dim=0)
  s4_cat = s_chunks[0] if len(s_chunks) == 1 else s_chunks[0].cat(*s_chunks[1:], dim=0)
  w4_d = w4_cat.unsqueeze(0).contiguous()
  s4_d = s4_cat.unsqueeze(0).contiguous()
  Tensor.realize(w4_d, s4_d, scale2_t)
  del w_chunks, s_chunks
  return NVFP4ExpertStack(w=w4_d, s=s4_d, s2=scale2_t)


def load_qwen4_packed(
  packed_dir: str | Path,
  max_context: int = 32768,
  ple_cache_mb: int = 2048,
  ple_dir: str | Path | None = None,
  device: str = "CUDA",
  use_cuda_graph: bool = True,
  prefill_chunk_size: int = 1024,
  use_bf16x_head: bool = True,
  enable_mtp: bool = False,
  mtp_k: int = 2,
  dflash2_dir: str | Path | None = None,
  dflash2_weight_fmt: str = "mxfp8",
  draft_lm_head_mode: str = "nvfp4",
  verify_moe_grouped: bool = True,
  prefill_w4a4_moe: bool = False,
  batch_size: int = 1,
  verbose: bool = True,
  kv_format: str = "fp16",
  use_device_accept: bool = True,
  use_context_copy: bool = True,
  enable_vision: bool = True,
  ple_resident: bool = False,
) -> Qwen4TinygradModel:
  """Stream-load packed Qwen4-35B-A3B safetensors + O_DIRECT PLE with page-cache eviction."""
  root = Path(packed_dir).resolve()
  with packed_parent_lock(root):
    return _load_qwen4_packed(
      root, max_context=max_context, ple_cache_mb=ple_cache_mb, ple_dir=ple_dir, device=device,
      use_cuda_graph=use_cuda_graph, prefill_chunk_size=prefill_chunk_size, use_bf16x_head=use_bf16x_head,
      enable_mtp=enable_mtp, mtp_k=mtp_k, dflash2_dir=dflash2_dir, dflash2_weight_fmt=dflash2_weight_fmt,
      draft_lm_head_mode=draft_lm_head_mode, verify_moe_grouped=verify_moe_grouped, prefill_w4a4_moe=prefill_w4a4_moe,
      batch_size=batch_size, verbose=verbose, kv_format=kv_format, use_device_accept=use_device_accept,
      use_context_copy=use_context_copy, enable_vision=enable_vision, ple_resident=ple_resident,
    )


def load_qwen4_with_tokenizer(packed_dir: str | Path, **model_options) -> tuple[Qwen4Tokenizer, Qwen4TinygradModel]:
  root = Path(packed_dir).resolve()
  with packed_parent_lock(root):
    return load_qwen4_tokenizer(root), _load_qwen4_packed(root, **model_options)


def _load_qwen4_packed(
  packed_dir: str | Path,
  max_context: int = 32768,
  ple_cache_mb: int = 2048,
  ple_dir: str | Path | None = None,
  device: str = "CUDA",
  use_cuda_graph: bool = True,
  prefill_chunk_size: int = 1024,
  use_bf16x_head: bool = True,
  enable_mtp: bool = False,
  mtp_k: int = 2,
  dflash2_dir: str | Path | None = None,
  dflash2_weight_fmt: str = "mxfp8",
  draft_lm_head_mode: str = "nvfp4",
  verify_moe_grouped: bool = True,
  prefill_w4a4_moe: bool = False,
  batch_size: int = 1,
  verbose: bool = True,
  kv_format: str = "fp16",
  use_device_accept: bool = True,
  use_context_copy: bool = True,
  enable_vision: bool = True,
  ple_resident: bool = False,
) -> Qwen4TinygradModel:
  t0 = time.perf_counter()
  root = Path(packed_dir)
  ple_root = Path(ple_dir) if ple_dir is not None else root
  # Open CUDA context before host allocations on unified-memory GB10
  _ = Device[device]

  raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
  cfg = Qwen4Config.from_hf_config(raw_cfg, max_context=max_context)

  ple_meta = json.loads((ple_root / "ple_packed.json").read_text(encoding="utf-8"))
  ple_storage = PLEStorage.from_packed_dir(
    ple_root, max_cache_bytes=int(ple_cache_mb) * 1024 * 1024, use_o_direct=True,
    resident_gpu=bool(ple_resident), device=device,
  )
  if verbose:
    mi = read_meminfo_gib()
    print(
      f"[load] PLE ready: fmt={ple_storage.fmt} ({ple_storage.row_bytes}B/row), "
      f"resident_gpu={ple_storage.resident_gpu_active}, "
      f"o_direct={ple_storage.o_direct_active}, io_uring={ple_storage.io_uring_active}, "
      f"rows={ple_meta['total_rows']:,}, MemAvail={mi.get('MemAvailable', 0):.1f} GiB",
      flush=True,
    )

  reader = ShardedSafetensorsReader(root)

  def _load_mxfp8(prefix: str) -> MXFP8Weight:
    wm = reader.meta(prefix + ".weight")
    sm = reader.meta(prefix + ".weight_scale")
    return MXFP8Weight(
      w=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight"), tuple(wm["shape"]), device=device),
      s=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight_scale"), tuple(sm["shape"]), device=device),
    )

  def _load_expert_stack(prefix: str) -> NVFP4ExpertStack | MXFP8ExpertStack:
    wm = reader.meta(prefix + ".weight")
    sm = reader.meta(prefix + ".weight_scale")
    if reader.has(prefix + ".weight_scale_2"):
      s2m = reader.meta(prefix + ".weight_scale_2")
      return NVFP4ExpertStack(
        w=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight"), tuple(wm["shape"]), device=device),
        s=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight_scale"), tuple(sm["shape"]), device=device),
        s2=_f32_tensor_from_raw(reader.read_bytes(prefix + ".weight_scale_2"), s2m["dtype"], tuple(s2m["shape"]), device=device),
      )
    w_shape = tuple(int(d) for d in wm["shape"])
    s_shape = tuple(int(d) for d in sm["shape"])
    assert len(w_shape) == 3 and len(s_shape) == 3 and s_shape[0] == w_shape[0] and s_shape[1] == w_shape[1] and w_shape[2] == s_shape[2] * 32, (
      f"Invalid MXFP8 expert stack shapes for {prefix}: weight={w_shape}, scale={s_shape}"
    )
    return MXFP8ExpertStack(
      w=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight"), w_shape, device=device),
      s=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight_scale"), s_shape, device=device),
    )

  def _load_nvfp4_stack(prefix: str) -> NVFP4ExpertStack:
    stack = _load_expert_stack(prefix)
    assert isinstance(stack, NVFP4ExpertStack), f"Expected NVFP4 expert stack for {prefix}"
    return stack

  def _load_bf16(name: str) -> Tensor:
    m = reader.meta(name)
    return _bf16_tensor_from_bytes(reader.read_bytes(name), tuple(m["shape"]), device=device)

  def _load_f32(name: str, add_one: bool = False) -> Tensor:
    m = reader.meta(name)
    return _f32_tensor_from_raw(reader.read_bytes(name), m["dtype"], tuple(m["shape"]), add_one=add_one, device=device)

  def _load_hc(prefix: str, has_inject: bool = True) -> GatedResidualWeights:
    hc = GatedResidualWeights(
      hc_norm_w=_load_f32(prefix + ".hc_norm.weight", add_one=True),
      down_w=_load_bf16(prefix + ".input_mix_weight_down.weight"),
      up_w=_load_bf16(prefix + ".input_mix_weight_up.weight"),
      inject_w=_load_bf16(prefix + ".block_inject_weight.weight") if has_inject else None,
      has_inject=has_inject,
    )
    return _pack_hc_weights(hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)

  # Embed tokens kept in host uint16 BF16 (0.95 GiB); also upload GPU copy when MTP or DFlash2 is enabled
  need_spec_gpu = bool(enable_mtp or dflash2_dir is not None)
  emb_key = "model.language_model.embed_tokens.weight"
  emb_m = reader.meta(emb_key)
  embed_tokens_u16 = np.frombuffer(reader.read_bytes(emb_key), dtype=np.uint16).reshape(tuple(emb_m["shape"])).copy()
  embed_tokens_gpu = (
    Tensor(embed_tokens_u16, dtype=dtypes.uint16, device=device).realize() if need_spec_gpu else None
  )

  # Final hyper_connection_mixer & LM Head (+ optional NVFP4 draft LM head for fast MTP/DFlash2)
  final_hc = _load_hc("model.language_model.hyper_connection_mixer", has_inject=False)
  lm_head_mxfp8: MXFP8Weight | None = None
  lm_head_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None = None
  lm_head_fallback: Tensor | None = None
  lm_head_draft_nvfp4: NVFP4ExpertStack | None = None
  if reader.has("lm_head.weight_scale"):
    lm_head_mxfp8 = _load_mxfp8("lm_head")
    assert tuple(int(d) for d in lm_head_mxfp8.w.shape) == (cfg.vocab_size, cfg.hidden_size), (
      f"Unexpected MXFP8 lm_head.weight shape {lm_head_mxfp8.w.shape}"
    )
    assert tuple(int(d) for d in lm_head_mxfp8.s.shape) == (cfg.vocab_size, cfg.hidden_size // 32), (
      f"Unexpected MXFP8 lm_head.weight_scale shape {lm_head_mxfp8.s.shape}"
    )
    if need_spec_gpu and draft_lm_head_mode == "nvfp4":
      t_dlm = time.perf_counter()
      lm_head_draft_nvfp4 = _quantize_mxfp8_lm_head_to_nvfp4(lm_head_mxfp8)
      if verbose:
        print(f"[load] NVFP4 draft LM head quantized from MXFP8 on GPU in {(time.perf_counter() - t_dlm)*1e3:.1f} ms", flush=True)
  else:
    lm_bf16 = _load_bf16("lm_head.weight")
    if need_spec_gpu and draft_lm_head_mode == "nvfp4":
      t_dlm = time.perf_counter()
      w4_d, s4_d, s2_d = quantize_nvfp4_cuda(lm_bf16.cast(dtypes.float32))
      w4_d = w4_d.unsqueeze(0).contiguous()
      s4_d = s4_d.unsqueeze(0).contiguous()
      Tensor.realize(w4_d, s4_d, s2_d)
      lm_head_draft_nvfp4 = NVFP4ExpertStack(w=w4_d, s=s4_d, s2=s2_d)
      if verbose:
        print(f"[load] NVFP4 draft LM head quantized on GPU in {(time.perf_counter() - t_dlm)*1e3:.1f} ms", flush=True)
    if use_bf16x_head:
      lm_head_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)
      lm_head_fallback = None
      del lm_bf16
    else:
      lm_head_bf16x = None
      lm_head_fallback = lm_bf16

  # Load 40 decoder layers
  layers: list[DecoderLayerWeights] = []
  for i in range(cfg.num_hidden_layers):
    p = f"model.language_model.layers.{i}"
    ltype = cfg.layer_types[i]
    attn_hc = _load_hc(f"{p}.attn_hyper_connection", has_inject=True)
    mlp_hc = _load_hc(f"{p}.mlp_hyper_connection", has_inject=True)

    gdn_w: GDNWeights | None = None
    qsa_w: QSAWeights | None = None
    if ltype == "linear_attention":
      in_qkv = _load_mxfp8(f"{p}.linear_attn.in_proj_qkv")
      in_z = _load_mxfp8(f"{p}.linear_attn.in_proj_z")
      in_b = _load_mxfp8(f"{p}.linear_attn.in_proj_b")
      in_a = _load_mxfp8(f"{p}.linear_attn.in_proj_a")
      in_fused = _concat_mxfp8([in_qkv, in_z, in_b, in_a])
      del in_qkv, in_z, in_b, in_a
      out_proj = _load_mxfp8(f"{p}.linear_attn.out_proj")
      c_m = reader.meta(f"{p}.linear_attn.conv1d.weight")
      c_arr = bf16_bytes_to_f32(reader.read_bytes(f"{p}.linear_attn.conv1d.weight"), tuple(c_m["shape"])).reshape(-1, cfg.linear_conv_kernel_dim).copy()
      a_arr = reader.read_f32(f"{p}.linear_attn.A_log")
      neg_exp_a = Tensor((-np.exp(a_arr)).astype(np.float32), device=device).realize()
      gdn_w = GDNWeights(
        in_proj_fused=in_fused,
        out_proj=out_proj,
        conv1d=Tensor(c_arr, dtype=dtypes.float32, device=device).realize(),
        neg_exp_a=neg_exp_a,
        dt_bias=_load_f32(f"{p}.linear_attn.dt_bias", add_one=False),
        norm_w=_load_f32(f"{p}.linear_attn.norm.weight", add_one=False),
      )
    else:
      qp = _load_mxfp8(f"{p}.self_attn.q_proj")
      kp = _load_mxfp8(f"{p}.self_attn.k_proj")
      vp = _load_mxfp8(f"{p}.self_attn.v_proj")
      ip = _load_mxfp8(f"{p}.self_attn.indexer.index_qk_proj")
      qkvi = _concat_mxfp8([qp, kp, vp, ip])
      del qp, kp, vp, ip
      qsa_w = QSAWeights(
        qkvi_fused=qkvi,
        o_proj=_load_mxfp8(f"{p}.self_attn.o_proj"),
        q_norm=_load_f32(f"{p}.self_attn.q_norm.weight", add_one=True),
        k_norm=_load_f32(f"{p}.self_attn.k_norm.weight", add_one=True),
        idx_q_norm=_load_f32(f"{p}.self_attn.indexer.q_layernorm.weight", add_one=True),
        idx_k_norm=_load_f32(f"{p}.self_attn.indexer.k_layernorm.weight", add_one=True),
      )

    ple_w: PLEWeights | None = None
    if (i + 1) in cfg.ple_layer_ids:
      pc_m = reader.meta(f"{p}.ple.conv1d.weight")
      pc_arr = bf16_bytes_to_f32(reader.read_bytes(f"{p}.ple.conv1d.weight"), tuple(pc_m["shape"])).reshape(-1, cfg.ple_conv_kernel_size).copy()
      ple_w = PLEWeights(
        key_proj=_load_bf16(f"{p}.ple.key_proj.weight"),
        value_proj=_load_bf16(f"{p}.ple.value_proj.weight"),
        norm_key=_load_f32(f"{p}.ple.norm_key.weight", add_one=True),
        norm_query=_load_f32(f"{p}.ple.norm_query.weight", add_one=True),
        norm_conv=_load_f32(f"{p}.ple.norm_conv.weight", add_one=True),
        conv1d=Tensor(pc_arr, dtype=dtypes.float32, device=device).realize(),
      )

    sh_g = _load_mxfp8(f"{p}.mlp.shared_expert.gate_proj")
    sh_u = _load_mxfp8(f"{p}.mlp.shared_expert.up_proj")
    sh_gu = _concat_mxfp8([sh_g, sh_u])
    del sh_g, sh_u
    rt_w = _load_bf16(f"{p}.mlp.gate.weight")
    sg_w = _load_bf16(f"{p}.mlp.shared_expert_gate.weight")
    rt_sh = rt_w.cat(sg_w, dim=0).contiguous().realize()
    del rt_w, sg_w
    moe_w = MoEWeights(
      router_sh_w=rt_sh,
      gate_exps=_load_expert_stack(f"{p}.mlp.experts.gate_proj"),
      up_exps=_load_expert_stack(f"{p}.mlp.experts.up_proj"),
      down_exps=_load_expert_stack(f"{p}.mlp.experts.down_proj"),
      sh_gu_fused=sh_gu,
      sh_down=_load_mxfp8(f"{p}.mlp.shared_expert.down_proj"),
    )

    layers.append(DecoderLayerWeights(
      layer_type=ltype, attn_hc=attn_hc, mlp_hc=mlp_hc, moe=moe_w,
      gdn=gdn_w, qsa=qsa_w, ple=ple_w,
    ))
    if verbose and ((i + 1) % 10 == 0 or i + 1 == cfg.num_hidden_layers):
      mi = read_meminfo_gib()
      print(f"[load] {i + 1:2d}/{cfg.num_hidden_layers} layers loaded | MemAvail={mi.get('MemAvailable', 0):.1f} GiB", flush=True)

  mtp_w: MTPWeights | None = None
  if enable_mtp:
    mp = "mtp.layers.0"
    qp = _load_mxfp8(f"{mp}.self_attn.q_proj")
    kp = _load_mxfp8(f"{mp}.self_attn.k_proj")
    vp = _load_mxfp8(f"{mp}.self_attn.v_proj")
    ip = _load_mxfp8(f"{mp}.self_attn.indexer.index_qk_proj")
    mtp_qkvi = _concat_mxfp8([qp, kp, vp, ip])
    del qp, kp, vp, ip
    mtp_qsa = QSAWeights(
      qkvi_fused=mtp_qkvi,
      o_proj=_load_mxfp8(f"{mp}.self_attn.o_proj"),
      q_norm=_load_f32(f"{mp}.self_attn.q_norm.weight", add_one=True),
      k_norm=_load_f32(f"{mp}.self_attn.k_norm.weight", add_one=True),
      idx_q_norm=_load_f32(f"{mp}.self_attn.indexer.q_layernorm.weight", add_one=True),
      idx_k_norm=_load_f32(f"{mp}.self_attn.indexer.k_layernorm.weight", add_one=True),
    )
    sh_g = _load_mxfp8(f"{mp}.mlp.shared_expert.gate_proj")
    sh_u = _load_mxfp8(f"{mp}.mlp.shared_expert.up_proj")
    sh_gu = _concat_mxfp8([sh_g, sh_u])
    del sh_g, sh_u
    rt_w = _load_bf16(f"{mp}.mlp.gate.weight")
    sg_w = _load_bf16(f"{mp}.mlp.shared_expert_gate.weight")
    rt_sh = rt_w.cat(sg_w, dim=0).contiguous().realize()
    del rt_w, sg_w
    mtp_moe = MoEWeights(
      router_sh_w=rt_sh,
      gate_exps=_load_expert_stack(f"{mp}.mlp.experts.gate_proj"),
      up_exps=_load_expert_stack(f"{mp}.mlp.experts.up_proj"),
      down_exps=_load_expert_stack(f"{mp}.mlp.experts.down_proj"),
      sh_gu_fused=sh_gu,
      sh_down=_load_mxfp8(f"{mp}.mlp.shared_expert.down_proj"),
    )
    mtp_layer = DecoderLayerWeights(
      layer_type="full_attention",
      attn_hc=_load_hc(f"{mp}.attn_hyper_connection", has_inject=True),
      mlp_hc=_load_hc(f"{mp}.mlp_hyper_connection", has_inject=True),
      moe=mtp_moe, qsa=mtp_qsa,
    )
    mtp_w = MTPWeights(
      pre_fc_norm_embedding=_load_f32("mtp.pre_fc_norm_embedding.weight", add_one=True),
      pre_fc_norm_hidden=_load_f32("mtp.pre_fc_norm_hidden.weight", add_one=True),
      fc_embedding=_load_bf16("mtp.fc_embedding.weight"),
      fc_hidden=_load_bf16("mtp.fc_hidden.weight"),
      layer=mtp_layer,
      final_hc=_load_hc("mtp.hyper_connection_mixer", has_inject=False),
    )
    if verbose:
      mi = read_meminfo_gib()
      print(f"[load] 1L Hybrid MTP loaded (K={mtp_k}, draft_lm={draft_lm_head_mode}, moe_grp={verify_moe_grouped}) | MemAvail={mi.get('MemAvailable', 0):.1f} GiB", flush=True)

  for sh in reader.shards_in_order():
    reader.drop_shard_cache(sh)
  gc.collect()

  dflash2_t_v = 0
  if dflash2_dir is not None:
    df_cfg_raw = json.loads((Path(dflash2_dir) / "config.json").read_text(encoding="utf-8"))
    dflash2_t_v = int(df_cfg_raw.get("dflash_config", {}).get("block_size", 8))

  vision_model: Qwen4VisionModel | None = None
  if enable_vision and (root / "visual.safetensors").is_file() and ("vision_config" in raw_cfg):
    t_vis = time.perf_counter()
    vision_model = Qwen4VisionModel.from_packed_dir(root, device=device)
    if verbose:
      mi = read_meminfo_gib()
      print(
        f"[load] Vision tower loaded in {(time.perf_counter() - t_vis)*1e3:.1f} ms "
        f"(depth={vision_model.cfg.depth}, H={vision_model.cfg.hidden_size}, out={vision_model.cfg.out_hidden_size}) "
        f"| MemAvail={mi.get('MemAvailable', 0):.1f} GiB",
        flush=True,
      )

  model = Qwen4TinygradModel(
    cfg=cfg,
    embed_tokens_bf16=embed_tokens_u16,
    layers=layers,
    final_hc=final_hc,
    lm_head_bf16x=lm_head_bf16x,
    lm_head_bf16_fallback=lm_head_fallback,
    lm_head_mxfp8=lm_head_mxfp8,
    ple_storage=ple_storage,
    ple_meta=ple_meta,
    device=device,
    use_cuda_graph=use_cuda_graph,
    prefill_chunk_size=prefill_chunk_size,
    mtp=mtp_w,
    embed_tokens_gpu=embed_tokens_gpu,
    lm_head_draft_nvfp4=lm_head_draft_nvfp4,
    mtp_k=mtp_k,
    verify_moe_grouped=verify_moe_grouped,
    prefill_w4a4_moe=prefill_w4a4_moe,
    batch_size=batch_size,
    dflash2_t_v=dflash2_t_v,
    kv_format=kv_format,
    use_device_accept=use_device_accept,
    use_context_copy=use_context_copy,
    vision=vision_model,
  )
  if dflash2_dir is not None:
    t_df = time.perf_counter()
    df = model.attach_dflash2(dflash2_dir, weight_fmt=dflash2_weight_fmt)
    if verbose:
      mi = read_meminfo_gib()
      print(
        f"[load] DFlash2 attached in {(time.perf_counter() - t_df)*1e3:.1f} ms "
        f"(L={df.n_layers}, B={df.block_size}, fmt={df.weight_fmt}, draft_lm={draft_lm_head_mode}, "
        f"taps={list(df.target_layer_ids)}->cap={list(df.tap_capture_layers)}, causal={df.is_causal}) "
        f"| MemAvail={mi.get('MemAvailable', 0):.1f} GiB",
        flush=True,
      )
  if verbose:
    mi = read_meminfo_gib()
    print(
      f"[load] Qwen4-35B-A3B ready in {time.perf_counter() - t0:.2f}s "
      f"(max_ctx={cfg.max_context}, MemAvail={mi.get('MemAvailable', 0):.1f} GiB, Cached={mi.get('Cached', 0):.1f} GiB)",
      flush=True,
    )
  return model
