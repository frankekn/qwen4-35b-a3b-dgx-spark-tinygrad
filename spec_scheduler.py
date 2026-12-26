"""Model-agnostic confidence-scheduled variable-length speculative decoder.

Standalone Python 3.12 stdlib-only port of DeepInfer's `MTPVarlenScheduler`
(csrc/engine/mtp_varlen.hpp) plus right-censored online acceptance calibration.
Reusable across DGX Spark TinyGrad repositories (NemoChonk, Qwen4, Qwen3.8,
Muse-Glimmer, Flash-Next) with zero model- or framework-specific dependencies.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
import math
from typing import Any, Sequence


DEFAULT_MARGIN_EDGES_MILLI: tuple[int, ...] = (0, 250, 500, 900, 1400, 2000, 3000, 4500)
DEFAULT_POS_BAND_EDGES: tuple[int, ...] = (4096, 16384, 65536)


def _sigmoid(x: float) -> float:
  if x >= 40.0:
    return 1.0
  if x <= -40.0:
    return 0.0
  return 1.0 / (1.0 + math.exp(-x))


def _median_sorted(vals: list[float]) -> float:
  n = len(vals)
  mid = n // 2
  if n % 2 == 1:
    return vals[mid]
  return 0.5 * (vals[mid - 1] + vals[mid])


def prob_to_margin_milli(prob: float) -> int:
  """Convert draft token probability in [0, 1] into a logit margin in milli-nats."""
  p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
  return int(round(1000.0 * math.log(p / (1.0 - p))))


def expected_tokens_from_probs(probs: Sequence[float]) -> float:
  """Expected committed target tokens (1 golden token + geometric prefix sum of accepted drafts)."""
  total = 1.0
  prefix = 1.0
  for p in probs:
    prefix *= min(max(float(p), 0.0), 1.0)
    total += prefix
  return total


class SamplerRuntimeEstimator:
  """Sliding-window median estimator for per-step runtime overhead in milliseconds."""

  def __init__(self, window_size: int = 9, min_samples: int = 5) -> None:
    if window_size < 1 or min_samples < 1 or min_samples > window_size:
      raise ValueError(f"Invalid window_size={window_size}, min_samples={min_samples}")
    self.window_size = int(window_size)
    self.min_samples = int(min_samples)
    self._samples: deque[float] = deque(maxlen=self.window_size)
    self._sorted: list[float] = []

  def update(self, value_ms: float) -> None:
    v = float(value_ms)
    if not math.isfinite(v) or v < 0.0:
      return
    if len(self._samples) == self.window_size:
      old = self._samples.popleft()
      idx = bisect_left(self._sorted, old)
      self._sorted.pop(idx)
    self._samples.append(v)
    insort(self._sorted, v)

  def get(self) -> float | None:
    if len(self._sorted) < self.min_samples:
      return None
    return _median_sorted(self._sorted)

  def reset(self) -> None:
    self._samples.clear()
    self._sorted.clear()


class ForwardRuntimeEstimator:
  """Two-level sliding-window median estimator for forward latency slope vs graph size.

  Tracks `(forward_ms - baseline_ms) / graph_size` aggregated first by `graph_size`
  and then across graphs, matching DeepInfer's `ForwardRuntimeEstimator`.
  """

  def __init__(self, window_size: int = 5000, min_samples: int = 10) -> None:
    if window_size < 1 or min_samples < 1:
      raise ValueError(f"Invalid window_size={window_size}, min_samples={min_samples}")
    self.window_size = int(window_size)
    self.min_samples = int(min_samples)
    self._window: deque[tuple[int, float]] = deque()
    self._by_graph: dict[int, list[float]] = {}
    self._graph_medians: list[float] = []

  def _remove_median(self, med: float) -> None:
    idx = bisect_left(self._graph_medians, med)
    self._graph_medians.pop(idx)

  def _apply(self, graph_size: int, value: float, insert: bool) -> None:
    samples = self._by_graph.get(graph_size)
    if samples is None:
      if not insert:
        return
      samples = []
      self._by_graph[graph_size] = samples
    if len(samples) >= self.min_samples:
      self._remove_median(_median_sorted(samples))
    if insert:
      insort(samples, value)
    else:
      idx = bisect_left(samples, value)
      samples.pop(idx)
    if len(samples) >= self.min_samples:
      insort(self._graph_medians, _median_sorted(samples))
    elif not samples:
      del self._by_graph[graph_size]

  def update(self, graph_size: int, normalized_residual: float) -> None:
    g = int(graph_size)
    v = float(normalized_residual)
    if g < 1 or not math.isfinite(v):
      return
    if len(self._window) == self.window_size:
      old_g, old_v = self._window.popleft()
      self._apply(old_g, old_v, insert=False)
    self._window.append((g, v))
    self._apply(g, v, insert=True)

  def has_estimate(self) -> bool:
    return bool(self._graph_medians)

  def get(self) -> float:
    if not self._graph_medians:
      return 0.0
    return _median_sorted(self._graph_medians)

  def reset(self) -> None:
    self._window.clear()
    self._by_graph.clear()
    self._graph_medians.clear()


class OnlineAcceptanceCalibrator:
  """Bucketed EMA calibrator with strict right-censoring for speculative draft depths."""

  def __init__(
    self,
    *,
    edges_milli: Sequence[int] = DEFAULT_MARGIN_EDGES_MILLI,
    max_depth: int = 3,
    prior_strength: float = 12.0,
    decay: float = 0.995,
  ) -> None:
    if not edges_milli or any(edges_milli[i] >= edges_milli[i + 1] for i in range(len(edges_milli) - 1)):
      raise ValueError("edges_milli must be non-empty and strictly increasing")
    if max_depth < 1 or prior_strength <= 0.0 or not (0.0 < decay <= 1.0):
      raise ValueError("Invalid calibrator hyperparameters")
    self.edges_milli = tuple(int(e) for e in edges_milli)
    self.num_buckets = len(self.edges_milli) + 1
    self.max_depth = int(max_depth)
    self.prior_strength = float(prior_strength)
    self.decay = float(decay)
    self._centers = self._compute_centers()
    self._accept: dict[tuple[str, int, int], list[float]] = {}
    self._accept_n: dict[tuple[str, int, int], int] = {}
    self._next: dict[tuple[str, int, int], list[float]] = {}
    self.observations: int = 0
    self.censored_skipped: int = 0
    self.dropped_next_updates: int = 0

  def _compute_centers(self) -> tuple[float, ...]:
    e = self.edges_milli
    centers: list[float] = [float(e[0] - 200)]
    for i in range(len(e) - 1):
      centers.append(0.5 * (e[i] + e[i + 1]))
    centers.append(float(e[-1] + 1000))
    return tuple(centers)

  def bucket(self, margin_milli: int) -> int:
    m = int(margin_milli)
    for i, edge in enumerate(self.edges_milli):
      if m < edge:
        return i
    return len(self.edges_milli)

  def _accept_prior(self, mode: str, depth: int, b: int) -> float:
    x = self._centers[b]
    is_sampled = (mode == "sampled")
    x0 = (1350.0 if is_sampled else 1050.0) + 250.0 * min(depth, 3)
    scale = 950.0 if is_sampled else 800.0
    p = _sigmoid((x - x0) / scale)
    # Match NemoChonk empirical single-layer MTP ceiling (~0.88-0.94 greedy, ~0.82-0.90 sampled).
    cap = 0.90 if is_sampled else 0.95
    return min(max(p, 0.05), cap)

  def _next_prior(self, mode: str, next_depth: int, prev_b: int) -> float:
    # Conditional on prev_margin only (before launching spec_{next_depth}), apply a conservative haircut.
    base = self._accept_prior(mode, next_depth, prev_b)
    return min(max(0.76 * base, 0.05), 0.78)

  def accept_obs_count(self, mode: str, depth: int, margin_milli: int) -> int:
    key = (str(mode), min(max(int(depth), 0), self.max_depth - 1), self.bucket(margin_milli))
    return self._accept_n.get(key, 0)

  def p_accept(self, mode: str, depth: int, margin_milli: int) -> float:
    b = self.bucket(margin_milli)
    key = (str(mode), min(max(int(depth), 0), self.max_depth - 1), b)
    cell = self._accept.get(key)
    if cell is None:
      return self._accept_prior(key[0], key[1], b)
    return min(max(cell[0] / max(cell[1], 1e-9), 0.01), 0.99)

  def p_next_prior(self, mode: str, next_depth: int, prev_margin_milli: int) -> float:
    prev_b = self.bucket(prev_margin_milli)
    key = (str(mode), min(max(int(next_depth), 1), self.max_depth - 1), prev_b)
    cell = self._next.get(key)
    if cell is None:
      return self._next_prior(key[0], key[1], prev_b)
    return min(max(cell[0] / max(cell[1], 1e-9), 0.01), 0.99)

  def _update_cell(self, table: dict[tuple[str, int, int], list[float]], key: tuple[str, int, int], prior: float, y: float) -> None:
    cell = table.get(key)
    if cell is None:
      cell = [prior * self.prior_strength, self.prior_strength]
      table[key] = cell
    cell[0] = cell[0] * self.decay + y
    cell[1] = cell[1] * self.decay + 1.0

  def observe(self, mode: str, margins_milli: Sequence[int], n_acc: int, *, all_accepted_prefix: bool = False) -> None:
    """Update only verified positions (right-censored).

    When `all_accepted_prefix` is True (e.g. stopped early on `stop_ids`/`max_emit`
    while every checked token matched), indices `>= n_acc` are censored instead of
    counted as rejections.
    """
    k = len(margins_milli)
    if k == 0:
      return
    m_key = str(mode)
    acc = max(0, min(int(n_acc), k))
    verified_count = acc if all_accepted_prefix else min(acc + 1, k)
    for j in range(verified_count):
      y = 1.0 if j < acc else 0.0
      b = self.bucket(margins_milli[j])
      d_clamped = min(j, self.max_depth - 1)
      a_key = (m_key, d_clamped, b)
      self._update_cell(self._accept, a_key, self._accept_prior(m_key, d_clamped, b), y)
      self._accept_n[a_key] = self._accept_n.get(a_key, 0) + 1
      if j >= 1:
        prev_b = self.bucket(margins_milli[j - 1])
        self._update_cell(self._next, (m_key, d_clamped, prev_b), self._next_prior(m_key, d_clamped, prev_b), y)
    self.observations += 1
    if verified_count < k:
      self.censored_skipped += (k - verified_count)

  def observe_dropped_next(
    self,
    mode: str,
    next_depth: int,
    prev_margin_milli: int,
    p_dropped: float,
    *,
    weight: float = 1.0,
  ) -> None:
    """Feed a tail-dropped draft's predicted probability back into `_next` to curb survivorship bias."""
    raw_w = float(weight)
    raw_p = float(p_dropped)
    if not (math.isfinite(raw_w) and math.isfinite(raw_p)):
      return
    w = min(max(raw_w, 0.0), 1.0)
    if w <= 0.0:
      return
    p_d = min(max(raw_p, 0.01), 0.99)
    m_key = str(mode)
    d_clamped = min(max(int(next_depth), 1), self.max_depth - 1)
    prev_b = self.bucket(prev_margin_milli)
    key = (m_key, d_clamped, prev_b)
    cell = self._next.get(key)
    if cell is None:
      prior = self._next_prior(m_key, d_clamped, prev_b)
      cell = [prior * self.prior_strength, self.prior_strength]
      self._next[key] = cell
    d_w = self.decay ** w
    cell[0] = cell[0] * d_w + w * p_d
    cell[1] = cell[1] * d_w + w
    self.dropped_next_updates += 1

  def reset(self) -> None:
    self._accept.clear()
    self._accept_n.clear()
    self._next.clear()
    self.observations = 0
    self.censored_skipped = 0
    self.dropped_next_updates = 0

  def stats(self) -> dict[str, Any]:
    return {
      "observations": self.observations,
      "censored_skipped": self.censored_skipped,
      "dropped_next_updates": self.dropped_next_updates,
      "accept_buckets_seen": len(self._accept),
      "next_buckets_seen": len(self._next),
    }


class ConfidenceSpecScheduler:
  """Throughput-maximizing speculative draft scheduler for sequential B=1 and batched B>=2."""

  def __init__(
    self,
    perf_curve: Sequence[tuple[int, float]] = ((1, 25.0), (2, 28.9), (3, 31.6), (4, 34.1)),
    *,
    draft_step0_ms: float = 1.9,
    draft_spec_ms: float = 1.6,
    max_k: int = 3,
    pos_band_edges: Sequence[int] = DEFAULT_POS_BAND_EDGES,
    k0_margin: float = 0.02,
    k0_min_obs: int = 3,
    k0_probe_every: int = 16,
    ctx_anchor_pos: int | None = None,
    calibrator: OnlineAcceptanceCalibrator | None = None,
  ) -> None:
    curve = sorted(((int(q), float(ms)) for q, ms in perf_curve), key=lambda x: x[0])
    if not curve or any(curve[i][0] >= curve[i + 1][0] or curve[i][1] <= 0.0 for i in range(len(curve) - 1)) or curve[-1][1] <= 0.0:
      raise ValueError("perf_curve must have strictly increasing q and positive ms")
    edges = tuple(int(e) for e in pos_band_edges)
    if any(e <= 0 for e in edges) or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
      raise ValueError("pos_band_edges must be positive and strictly increasing")
    if k0_margin < 0.0 or k0_min_obs < 0 or k0_probe_every < 0:
      raise ValueError("k0_margin, k0_min_obs, and k0_probe_every must be non-negative")
    if ctx_anchor_pos is not None and int(ctx_anchor_pos) <= 0:
      raise ValueError("ctx_anchor_pos must be positive when provided")
    self.perf_curve: tuple[tuple[int, float], ...] = tuple(curve)
    self._curve_map: dict[int, float] = dict(self.perf_curve)
    self.draft_step0_ms = max(0.0, float(draft_step0_ms))
    self.draft_spec_ms = max(0.0, float(draft_spec_ms))
    self.max_k = max(1, int(max_k))
    self.pos_band_edges: tuple[int, ...] = edges
    # Deprecated backward-compatibility attribute retained for older callers.
    self.ctx_anchor_pos: int = int(ctx_anchor_pos) if ctx_anchor_pos is not None else (self.pos_band_edges[0] if self.pos_band_edges else 8192)
    self.k0_margin = float(k0_margin)
    self.k0_min_obs = int(k0_min_obs)
    self.k0_probe_every = int(k0_probe_every)
    self.calibrator = calibrator if calibrator is not None else OnlineAcceptanceCalibrator(max_depth=self.max_k)
    self.forward_slope = ForwardRuntimeEstimator()
    self.sampler_est = SamplerRuntimeEstimator()
    self.draft_step0_est = SamplerRuntimeEstimator(window_size=31, min_samples=5)
    self.draft_spec_est = SamplerRuntimeEstimator(window_size=31, min_samples=5)
    self._verify_est_by_band_tv: dict[tuple[int, int], SamplerRuntimeEstimator] = {}
    self._forward_slope_by_band: dict[int, ForwardRuntimeEstimator] = {}
    self.cycles: int = 0
    self.drafted: int = 0
    self.accepted: int = 0
    self.dropped_tail: int = 0
    self.k0_skips: int = 0
    self._k0_skip_counts: dict[tuple[str, int], int] = {}
    self.k_hist: dict[int, int] = {}

  def pos_band(self, pos: int) -> int:
    p = max(0, int(pos))
    for i, edge in enumerate(self.pos_band_edges):
      if p < edge:
        return i
    return len(self.pos_band_edges)

  def _band_rep_pos(self, band: int) -> int:
    return 0 if band <= 0 else self.pos_band_edges[min(band, len(self.pos_band_edges)) - 1]

  def _base_verify_ms(self, tv: int) -> float:
    q = int(tv)
    if q in self._curve_map:
      return self._curve_map[q]
    # Linear interpolation / clamping between configured curve points.
    if q <= self.perf_curve[0][0]:
      return self.perf_curve[0][1]
    if q >= self.perf_curve[-1][0]:
      q0, m0 = self.perf_curve[-2] if len(self.perf_curve) >= 2 else (0, 0.0)
      q1, m1 = self.perf_curve[-1]
      slope = (m1 - m0) / max(1, q1 - q0)
      return m1 + slope * (q - q1)
    for (q0, m0), (q1, m1) in zip(self.perf_curve, self.perf_curve[1:]):
      if q0 <= q <= q1:
        frac = (q - q0) / (q1 - q0)
        return m0 + frac * (m1 - m0)
    return self.perf_curve[-1][1]

  def _record_verify_latency(self, tv: int, pos: int, verify_ms: float) -> None:
    v_ms = float(verify_ms)
    if not math.isfinite(v_ms) or v_ms <= 0.0:
      return
    q = max(1, int(tv))
    band = self.pos_band(pos)
    key = (band, q)
    est = self._verify_est_by_band_tv.get(key)
    if est is None:
      est = SamplerRuntimeEstimator(window_size=31, min_samples=5)
      self._verify_est_by_band_tv[key] = est
    est.update(v_ms)
    base_ms = self._base_verify_ms(q)
    norm_res = (v_ms - base_ms) / float(q)
    b_slope = self._forward_slope_by_band.get(band)
    if b_slope is None:
      b_slope = ForwardRuntimeEstimator(window_size=2000, min_samples=5)
      self._forward_slope_by_band[band] = b_slope
    b_slope.update(q, norm_res)
    self.forward_slope.update(q, norm_res)

  def est_draft_step0_ms(self) -> float:
    obs = self.draft_step0_est.get()
    return obs if obs is not None else self.draft_step0_ms

  def est_draft_spec_ms(self) -> float:
    obs = self.draft_spec_est.get()
    return obs if obs is not None else self.draft_spec_ms

  def observe_draft(self, step0_ms: float | None = None, spec_ms: Sequence[float] = ()) -> None:
    if step0_ms is not None:
      v0 = float(step0_ms)
      if math.isfinite(v0) and v0 > 0.0:
        self.draft_step0_est.update(v0)
    for raw in spec_ms:
      vs = float(raw)
      if math.isfinite(vs) and vs > 0.0:
        self.draft_spec_est.update(vs)

  def est_verify_ms(self, tv: int, pos: int = 0) -> float:
    """Estimated target verify forward latency in ms using context-band median + proportional/slope fallback."""
    q = max(1, int(tv))
    band = self.pos_band(pos)
    base_ms = self._base_verify_ms(q)
    per_band_tv = self._verify_est_by_band_tv.get((band, q))
    obs = per_band_tv.get() if per_band_tv is not None else None
    if obs is not None:
      return max(0.25 * base_ms, obs)
    candidates: list[tuple[int, float]] = []
    for (b, rq), est in self._verify_est_by_band_tv.items():
      if b == band and rq != q:
        obs_ref = est.get()
        if obs_ref is not None:
          candidates.append((rq, obs_ref))
    if candidates:
      ref_q, obs_ref = min(candidates, key=lambda item: (abs(item[0] - q), item[0]))
      scale = obs_ref / max(self._base_verify_ms(ref_q), 1e-6)
      return max(0.25 * base_ms, base_ms * scale)
    b_slope = self._forward_slope_by_band.get(band)
    if b_slope is not None and b_slope.has_estimate():
      slope_ms = b_slope.get()
    elif not self.pos_band_edges:
      slope_ms = self.forward_slope.get()
    else:
      slope_ms = 0.0
    return max(0.5 * base_ms, base_ms + max(0.0, slope_ms) * q)

  def est_cycle_ms(self, k: int, pos: int = 0) -> float:
    sampler_ms = self.sampler_est.get() or 0.0
    if k <= 0:
      return self.est_verify_ms(1, pos) + sampler_ms
    return self.est_draft_step0_ms() + max(0, k - 1) * self.est_draft_spec_ms() + self.est_verify_ms(k + 1, pos) + sampler_ms

  def should_skip_k1(self, mode: str, pos: int, m0: int) -> bool:
    """Return True iff verifying draft 0 is strictly worse than a plain T=1 decode step."""
    if self.calibrator.accept_obs_count(mode, 0, m0) < self.k0_min_obs:
      return False
    p0 = self.calibrator.p_accept(mode, 0, m0)
    step0_ms = self.est_draft_step0_ms()
    sampler_ms = self.sampler_est.get() or 0.0
    t_k0 = step0_ms + self.est_verify_ms(1, pos) + sampler_ms
    t_k1 = step0_ms + self.est_verify_ms(2, pos) + sampler_ms
    tps_k0 = 1.0 / max(t_k0, 1e-6)
    tps_k1 = (1.0 + p0) / max(t_k1, 1e-6)
    if tps_k0 <= (1.0 + self.k0_margin) * tps_k1:
      return False
    key = (str(mode), self.calibrator.bucket(m0))
    cnt = self._k0_skip_counts.get(key, 0) + 1
    self._k0_skip_counts[key] = cnt
    if self.k0_probe_every > 0 and (cnt % self.k0_probe_every) == 0:
      return False
    return True

  def should_draft_next(self, mode: str, pos: int, margins: Sequence[int], *, max_k: int | None = None) -> bool:
    """Return True iff drafting one more speculative token raises expected tokens / ms."""
    k = len(margins)
    cap_k = self.max_k if max_k is None else min(self.max_k, int(max_k))
    if k == 0:
      return cap_k >= 1
    if k >= cap_k:
      return False
    probs_cur = [self.calibrator.p_accept(mode, j, margins[j]) for j in range(k)]
    p_next = self.calibrator.p_next_prior(mode, k, margins[-1])
    e_cur = expected_tokens_from_probs(probs_cur)
    e_nxt = expected_tokens_from_probs((*probs_cur, p_next))
    t_cur = self.est_cycle_ms(k, pos)
    t_nxt = self.est_cycle_ms(k + 1, pos)
    return (e_nxt / max(t_nxt, 1e-6)) > (e_cur / max(t_cur, 1e-6))

  def should_keep_last_draft(self, mode: str, pos: int, margins: Sequence[int]) -> bool:
    """After paying `spec_j`, keep draft `j` iff verifying it improves expected tokens / ms."""
    k = len(margins)
    if k < 2:
      return True
    sampler_ms = self.sampler_est.get() or 0.0
    probs_cur = [self.calibrator.p_accept(mode, j, margins[j]) for j in range(k)]
    e_prev = expected_tokens_from_probs(probs_cur[:-1])
    e_cur = expected_tokens_from_probs(probs_cur)
    t_prev = self.est_verify_ms(k, pos) + sampler_ms
    t_cur = self.est_verify_ms(k + 1, pos) + sampler_ms
    keep = (e_cur / max(t_cur, 1e-6)) >= (e_prev / max(t_prev, 1e-6))
    if not keep:
      reach_w = math.prod(probs_cur[:-1])
      self.calibrator.observe_dropped_next(mode, k - 1, margins[-2], probs_cur[-1], weight=reach_w)
      self.dropped_tail += 1
    return keep

  def observe_verify(
    self,
    mode: str,
    pos: int,
    margins: Sequence[int],
    n_acc: int,
    verify_ms: float,
    *,
    sampler_ms: float = 0.0,
    all_accepted_prefix: bool = False,
  ) -> None:
    """Record a completed verify pass and update acceptance and latency estimators."""
    k = len(margins)
    if k < 1:
      return
    tv = k + 1
    self.calibrator.observe(mode, margins, n_acc, all_accepted_prefix=all_accepted_prefix)
    self._record_verify_latency(tv, pos, verify_ms)
    s_ms = float(sampler_ms)
    if math.isfinite(s_ms) and s_ms >= 0.0:
      self.sampler_est.update(s_ms)
    self.cycles += 1
    self.drafted += k
    self.accepted += max(0, min(int(n_acc), k))
    self.k_hist[k] = self.k_hist.get(k, 0) + 1

  def observe_k0(self, pos: int, verify_ms: float, *, sampler_ms: float = 0.0) -> None:
    """Record a completed K=0 plain T=1 decode step."""
    self._record_verify_latency(1, pos, verify_ms)
    s_ms = float(sampler_ms)
    if math.isfinite(s_ms) and s_ms >= 0.0:
      self.sampler_est.update(s_ms)
    self.cycles += 1
    self.k0_skips += 1
    self.k_hist[0] = self.k_hist.get(0, 0) + 1

  def schedule_batch_seqlens_q(
    self,
    rates_per_seq: Sequence[Sequence[float]],
    perf_curve: Sequence[tuple[int, float]] | None = None,
    *,
    prev_rates_per_seq: Sequence[Sequence[float]] | None = None,
    max_k: int | None = None,
    pos: int = 0,
  ) -> tuple[int, list[int]]:
    """Allocate per-request verify budgets `seqlens_q` to maximize batch tokens / ms.

    Direct port of DeepInfer's `MTPVarlenScheduler::schedule` for B>=2 continuous batching
    and parallel draft models (e.g., DFlash2). Every sequence receives at least 1 golden token,
    at most `1 + eff_max_k` tokens, and `alloc_q == sum(seqlens_q)` holds unconditionally.
    """
    num_seqs = len(rates_per_seq)
    if num_seqs == 0:
      return 0, []
    curve = sorted(((int(q), float(ms)) for q, ms in (perf_curve or self.perf_curve)), key=lambda x: x[0])
    if not curve or curve[-1][0] < num_seqs:
      return num_seqs, [1] * num_seqs
    eff_max_k = self.max_k if max_k is None else min(self.max_k, max(0, int(max_k)))
    bsz_rates = rates_per_seq if prev_rates_per_seq is None else prev_rates_per_seq

    def _clean_rates(rates: Sequence[float]) -> list[float]:
      out: list[float] = []
      for r in list(rates)[:eff_max_k]:
        rf = float(r)
        out.append(min(max(rf, 0.0), 1.0) if math.isfinite(rf) else 0.0)
      return out

    q_bsz: list[tuple[float, int]] = []
    for i, rates in enumerate(bsz_rates):
      for r in _clean_rates(rates):
        q_bsz.append((r, i))
    q_alloc: list[tuple[float, int]] = []
    for i, rates in enumerate(rates_per_seq):
      for r in _clean_rates(rates):
        q_alloc.append((r, i))

    q_bsz.sort(key=lambda item: (-item[0], item[1]))
    q_alloc.sort(key=lambda item: (-item[0], item[1]))

    sampler_ms = self.sampler_est.get() or 0.0
    b_slope = self._forward_slope_by_band.get(self.pos_band(pos))
    if b_slope is not None and b_slope.has_estimate():
      slope_ms = max(0.0, b_slope.get())
    elif not self.pos_band_edges:
      slope_ms = max(0.0, self.forward_slope.get())
    else:
      slope_ms = 0.0
    local_max_q = num_seqs + len(q_bsz)

    best_q = curve[-1][0]
    best_tps = -1.0
    cur_expected = float(num_seqs)
    local_q = num_seqs
    graph_idx = 0

    for target_q, _base_ms in curve:
      if target_q < num_seqs:
        continue
      capped_q = min(target_q, local_max_q)
      while local_q < capped_q:
        cur_expected += q_bsz[local_q - num_seqs][0]
        local_q += 1
      while graph_idx + 1 < len(curve) and local_q > curve[graph_idx][0]:
        graph_idx += 1
      est_ms = curve[graph_idx][1] + slope_ms * float(curve[graph_idx][0]) + sampler_ms
      tps = cur_expected / max(est_ms, 1e-6)
      if tps > best_tps:
        best_tps = tps
        best_q = target_q

    alloc_q = min(best_q, num_seqs + len(q_alloc))
    seqlens_q = [1] * num_seqs
    for idx in range(max(0, alloc_q - num_seqs)):
      seqlens_q[q_alloc[idx][1]] += 1
    return alloc_q, seqlens_q

  def reset_online_stats(self) -> None:
    self.calibrator.reset()
    self.forward_slope.reset()
    self.sampler_est.reset()
    self.draft_step0_est.reset()
    self.draft_spec_est.reset()
    self._verify_est_by_band_tv.clear()
    self._forward_slope_by_band.clear()
    self.cycles = 0
    self.drafted = 0
    self.accepted = 0
    self.dropped_tail = 0
    self.k0_skips = 0
    self._k0_skip_counts.clear()
    self.k_hist.clear()

  def stats(self) -> dict[str, Any]:
    bands_seen = sorted({0} | {b for b, _ in self._verify_est_by_band_tv} | set(self._forward_slope_by_band))
    est_by_band = {
      str(b): {str(tv): round(self.est_verify_ms(tv, self._band_rep_pos(b)), 3) for tv, _ in self.perf_curve}
      for b in bands_seen
    }
    return {
      "cycles": self.cycles,
      "drafted": self.drafted,
      "accepted": self.accepted,
      "avg_k": (self.drafted / self.cycles) if self.cycles else 0.0,
      "acc_rate": (self.accepted / self.drafted) if self.drafted else 0.0,
      "dropped_tail": self.dropped_tail,
      "k0_skips": self.k0_skips,
      "k_hist": dict(sorted(self.k_hist.items())),
      "slope_ms": self.forward_slope.get(),
      "sampler_ms": self.sampler_est.get(),
      "draft_step0_ms": round(self.est_draft_step0_ms(), 3),
      "draft_spec_ms": round(self.est_draft_spec_ms(), 3),
      "est_verify_ms": est_by_band["0"],
      "est_verify_ms_by_band": est_by_band,
      "calibrator": self.calibrator.stats(),
    }
