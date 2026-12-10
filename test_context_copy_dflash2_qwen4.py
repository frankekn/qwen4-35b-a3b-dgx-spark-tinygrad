"""Unit, unbiased stochastic tree sampling, and 4-layer MXFP8 Context Copy + DFlash2 tests."""

from __future__ import annotations

import inspect
from pathlib import Path
import shutil
import time
import unittest
import uuid
from unittest.mock import Mock, patch

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import cuda_dflash2_accept_tree
from dflash2_qwen4 import DFlash2Qwen4Drafter
from model_qwen4 import (
  ContextCopyIndex,
  PrefixCheckpointCache,
  Qwen4TinygradModel,
  _build_copy_linear_tree,
  _graft_copy_branch_into_tree,
  _verify_dflash2_tree_step,
  load_qwen4_packed,
)
from pack_qwen4 import pack_from_gguf
from server_qwen4 import Qwen4ServerEngine
from test_mxfp8_moe_qwen4 import _free_cuda, _make_synth_4l_gguf, _make_synth_dflash2_dir

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH = REPO_ROOT / ".test_scratch"


def _expected_target_probs(logits: np.ndarray, *, temp: float = 1.0, top_p: float = 0.95, top_k: int = 20) -> np.ndarray:
  logits_f64 = logits.astype(np.float64)
  order = np.argsort(-logits_f64, kind="stable")
  k = min(int(top_k), logits_f64.shape[0]) if top_k > 0 else logits_f64.shape[0]
  idx = order[:k]
  vals = logits_f64[idx] / float(temp)
  vals -= np.max(vals)
  exps = np.exp(vals)
  probs = exps / np.sum(exps)
  if 0.0 < top_p < 1.0:
    cs = np.cumsum(probs)
    keep = int(np.searchsorted(cs, top_p, side="left")) + 1
    keep = max(1, min(keep, len(probs)))
    idx = idx[:keep]
    probs = probs[:keep]
    probs /= np.sum(probs)
  out = np.zeros((logits.shape[0],), dtype=np.float64)
  out[idx] = probs
  return out


def _build_full_tree_meta(parents: list[int]) -> np.ndarray:
  t_v = len(parents)
  tmeta = np.zeros((t_v, 4), dtype=np.int32)
  paths: list[list[int]] = []
  for t in range(t_v):
    p = int(parents[t])
    if t == 0:
      assert p == -1
      path = [0]
    elif p < 0:
      paths.append([])
      tmeta[t] = (-1, 0, 1, 0)
      continue
    else:
      assert 0 <= p < t
      path = [*paths[p], t]
    paths.append(path)
    mask = 0
    pack = 0
    for d, nd in enumerate(path):
      mask |= 1 << nd
      pack |= (nd & 7) << (3 * d)
    tmeta[t] = (p, len(path) - 1, mask, pack)
  return tmeta


def _pack_tree_params(
  sids: np.ndarray,
  anchors: np.ndarray,
  seeds: np.ndarray,
  has_q: np.ndarray,
  *,
  temp: float = 1.0,
  top_p: float = 0.95,
  min_p: float = 0.0,
  top_k: int = 20,
) -> np.ndarray:
  b = int(sids.shape[0])
  out = np.zeros((b, 13), dtype=np.int32)
  out_f = out.view(np.float32)
  out_u = out.view(np.uint32)
  out[:, 0] = sids
  out[:, 1] = anchors
  out_f[:, 2] = np.float32(temp)
  out_f[:, 3] = np.float32(top_p)
  out_f[:, 4] = np.float32(min_p)
  out[:, 5] = int(top_k)
  out[:, 6] = has_q
  out_u[:, 7] = (seeds.astype(np.uint64) & 0xFFFFFFFF).astype(np.uint32)
  out_u[:, 8] = ((seeds.astype(np.uint64) >> 32) & 0xFFFFFFFF).astype(np.uint32)
  out_f[:, 9] = np.float32(temp)
  out[:, 10] = 0
  out[:, 11] = -1
  out[:, 12] = -1
  return out


def _sample_wo_repl(rng: np.random.Generator, ids: np.ndarray, probs: np.ndarray, count: int) -> list[int]:
  rem_ids = list(int(x) for x in ids)
  rem_p = [float(p) for p in probs]
  chosen: list[int] = []
  for _ in range(count):
    tot = sum(rem_p)
    if tot <= 1e-12 or not rem_ids:
      break
    norm_p = [p / tot for p in rem_p]
    idx = int(rng.choice(len(rem_ids), p=norm_p))
    chosen.append(rem_ids.pop(idx))
    rem_p.pop(idx)
  return chosen


class TestContextCopyDFlash2(unittest.TestCase):
  def setUp(self) -> None:
    self.work_dir = SCRATCH / f"ctx_copy_{uuid.uuid4().hex[:10]}"
    self.work_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self) -> None:
    shutil.rmtree(self.work_dir, ignore_errors=True)
    _free_cuda()

  def test_01_context_copy_index_correctness_and_speed(self) -> None:
    idx = ContextCopyIndex()
    self.assertEqual(idx._max_bucket, 16)
    self.assertEqual(idx._ngram, 6)

    # Fewer than 6 matching tokens -> no match even at min_match=6
    ml, ct = idx.query([1, 2, 3, 4, 5, 6, 99, 10, 2, 3, 4, 5], anchor=6, min_match=6, max_cont=7)
    self.assertEqual((ml, ct), (0, []))

    # 6..9 matching tokens match at min_match=6, but are rejected by default min_match=10
    seq_6 = [10, 11, 12, 13, 14, 15, 40, 41, 42, 43, 99, 10, 11, 12, 13, 14]
    self.assertEqual(idx.query(seq_6, anchor=15, max_cont=7), (0, []))
    ml_6, ct_6 = idx.query(seq_6, anchor=15, min_match=6, max_cont=7)
    self.assertEqual(ml_6, 6)
    self.assertEqual(ct_6, [40, 41, 42, 43, 99, 10, 11])

    # 10-gram and >32-gram match
    pat = list(range(200, 240))  # 40 tokens
    hist = [7, 8, 9, *pat, 700, 701, 702, *pat[:-3]]
    ml_long, ct_long = idx.query(hist, anchor=pat[-3], max_cont=7)
    self.assertEqual(ml_long, 32)
    self.assertEqual(ct_long, [pat[-2], pat[-1], 700, 701, 702, pat[0], pat[1]])

    # Filter out avail < 2 tail occurrence and pick earlier usable match
    idx_tail = ContextCopyIndex()
    hist_tail = [*([10] * 10), 50, 51, 52, 53, 888, *([10] * 10)]
    ml_t, ct_t = idx_tail.query(hist_tail, anchor=10, max_cont=7)
    self.assertEqual(ml_t, 10)
    self.assertEqual(ct_t[:4], [50, 51, 52, 53])

    # Continuation-length rank preference: newer tail match with avail=3 must not shadow earlier avail=7 match
    idx_rank = ContextCopyIndex()
    hist_rank = [
      555, 93, 94, 91, 92, 93, 94, 91, 92, 93, 94, 1001, 1002, 1003, 1004, 1005, 1006, 1007,
      444, 93, 94, 91, 92, 93, 94, 91, 92, 93, 94, 91, 92, 93,
    ]
    ml_rk, ct_rk = idx_rank.query(hist_rank, anchor=94, max_cont=7)
    self.assertEqual(ml_rk, 10)
    self.assertEqual(ct_rk, [1001, 1002, 1003, 1004, 1005, 1006, 1007])

    # Recency tie-breaker among equal match lengths with avail >= 4
    idx_rec = ContextCopyIndex()
    pat_rec = list(range(311, 321))
    hist_rec = [
      *pat_rec, 100, 101, 102, 103, 777,
      *pat_rec, 200, 201, 202, 203, 888,
      *pat_rec[:-1],
    ]
    ml_r, ct_r = idx_rec.query(hist_rec, anchor=pat_rec[-1], max_cont=7)
    self.assertEqual(ml_r, 10)
    self.assertEqual(ct_r[:4], [200, 201, 202, 203])

    # Hot 3-gram non-eviction regression & int|deque storage with max_bucket=16
    idx_hot = ContextCopyIndex()
    hot3 = [901, 902, 903]
    prompt_prefix = [801, 802, 803, 804, 805, 806, 807, *hot3]
    prompt_cont = [811, 812, 813, 814, 815, 816, 817]
    hist_hot = [*prompt_prefix, *prompt_cont]
    for j in range(30):
      hist_hot.extend([1000 + j, 1100 + j, 1200 + j, *hot3, 2000 + j, 2100 + j, 2200 + j, 2300 + j])
    hist_hot.extend(prompt_prefix[:-1])
    ml_hot, ct_hot = idx_hot.query(hist_hot, anchor=903, max_cont=7)
    self.assertEqual(ml_hot, 10)
    self.assertEqual(ct_hot, prompt_cont)
    self.assertIs(type(idx_hot._idx[tuple(prompt_prefix[4:])]), int)
    self.assertIs(type(idx_hot._idx[tuple(prompt_cont[:6])]), int)
    rep6 = [601, 602, 603, 604, 605, 606]
    idx_mb = ContextCopyIndex()
    hist_mb: list[int] = []
    for j in range(17):
      hist_mb.extend([*rep6, 3000 + j])
    idx_mb.sync(hist_mb)
    bucket_rep = idx_mb._idx[tuple(rep6)]
    self.assertNotIsInstance(bucket_rep, int)
    self.assertEqual(len(bucket_rep), 16)
    self.assertEqual(bucket_rep[0], 7 + 6)  # First occurrence (pos=6) was evicted on 17th append

    # Incremental growth preserves state without full rebuild; truncation/replacement invalidates cleanly
    idx_inc = ContextCopyIndex()
    pat_inc = list(range(50, 60))
    seq = [*pat_inc, 70, 71, 72, 73, 74, 75, *pat_inc[:-1]]
    for prefix_len in range(1, 8):
      idx_inc.sync(seq[:prefix_len])
    idx_inc.sync(seq)
    self.assertEqual(idx_inc._head_sig, (50, 51, 52))
    ml_i, ct_i = idx_inc.query(seq, anchor=pat_inc[-1], max_cont=7)
    self.assertEqual(ml_i, 10)
    self.assertEqual(ct_i, [70, 71, 72, 73, 74, 75, 50])

    # Replace prefix (rollback) -> must reset and not return stale continuation
    ml_rb, ct_rb = idx_inc.query([50, 51, 99, *pat_inc[3:-1]], anchor=pat_inc[-1], max_cont=7)
    self.assertEqual((ml_rb, ct_rb), (0, []))

    # 131K-token unbounded throughput budget (< 0.05 ms/query after initial sync)
    rng = np.random.default_rng(20261209)
    big_hist = rng.integers(0, 50000, size=131072, dtype=np.int32).tolist()
    pat_131 = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317]
    big_hist[5000 : 5000 + len(pat_131)] = pat_131
    big_hist[-9:] = pat_131[:9]
    idx_big = ContextCopyIndex(max_bucket=16, max_match_scan=32, max_window=0)
    idx_big.sync(big_hist)
    t0 = time.perf_counter()
    for _ in range(200):
      ml_b, ct_b = idx_big.query(big_hist, anchor=pat_131[9], max_cont=7)
    dt_per_q_ms = ((time.perf_counter() - t0) / 200.0) * 1e3
    self.assertEqual(ml_b, 10)
    self.assertEqual(ct_b, pat_131[10:17])
    self.assertLess(dt_per_q_ms, 0.05, f"131K query took {dt_per_q_ms:.4f} ms >= 0.05 ms")

    # 262K bounded default window (32768): fast initial sync, keeps <= 32768 keys, matches recent tail, ignores stale head
    big_262k = rng.integers(0, 50000, size=262144, dtype=np.int32).tolist()
    pat_400 = [401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417]
    pat_500 = [501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517]
    big_262k[5000 : 5000 + len(pat_400)] = pat_400
    big_262k[-10000 : -10000 + len(pat_500)] = pat_500
    hist_recent = list(big_262k)
    hist_recent[-9:] = pat_500[:9]
    idx_262 = ContextCopyIndex()
    t_sync0 = time.perf_counter()
    idx_262.sync(hist_recent)
    dt_sync_ms = (time.perf_counter() - t_sync0) * 1e3
    self.assertLess(dt_sync_ms, 80.0, f"262K bounded sync took {dt_sync_ms:.2f} ms >= 80 ms")
    self.assertLessEqual(len(idx_262._idx), 32768)
    ml_rec, ct_rec = idx_262.query(hist_recent, anchor=pat_500[9], max_cont=7)
    self.assertEqual(ml_rec, 10)
    self.assertEqual(ct_rec, pat_500[10:17])
    hist_stale = list(big_262k)
    hist_stale[-9:] = pat_400[:9]
    idx_262_stale = ContextCopyIndex()
    ml_st, ct_st = idx_262_stale.query(hist_stale, anchor=pat_400[9], max_cont=7)
    self.assertEqual((ml_st, ct_st), (0, []))

    # Small bounded window compaction hysteresis & rollback invalidation
    idx_win = ContextCopyIndex(max_window=64)
    base_seq = list(range(1000, 1060))
    idx_win.sync(base_seq)
    self.assertEqual(idx_win._base_offset, 0)
    sig0 = idx_win._head_sig
    for extra in range(60, 76):
      idx_win.sync(list(range(1000, 1000 + extra)))
    self.assertEqual(idx_win._base_offset, 0)
    self.assertEqual(idx_win._head_sig, sig0)
    # Crossing compact_lim (64 + 16 = 80) slides base_offset cleanly
    long_seq = list(range(1000, 1085))
    idx_win.sync(long_seq)
    self.assertEqual(idx_win._base_offset, 85 - 64)
    self.assertEqual(len(idx_win._tokens), 64)
    self.assertLessEqual(len(idx_win._idx), 64)
    # Rollback/replacement inside window invalidates cleanly
    rolled = list(long_seq[:-3]) + [9991, 9992]
    idx_win.sync(rolled)
    self.assertLessEqual(len(idx_win._tokens), 64)
    ml_rb2, ct_rb2 = idx_win.query(rolled, anchor=9993, max_cont=7)
    self.assertEqual((ml_rb2, ct_rb2), (0, []))

  def test_02_tree_builders_and_hybrid_graft_invariants(self) -> None:
    anchor = 42
    for cur_tv in (4, 8):
      for clen in (1, 2, 3, 5, 7, 10):
        cont = [100 + i for i in range(clen)]
        toks, tmeta = _build_copy_linear_tree(anchor, cont, cur_tv)
        n_fill = min(clen, cur_tv - 1)
        expected_parents = [-1] + list(range(n_fill)) + [-1] * (cur_tv - 1 - n_fill)
        exp_meta = _build_full_tree_meta(expected_parents)
        np.testing.assert_array_equal(tmeta, exp_meta)
        self.assertEqual(int(toks[0]), anchor)
        self.assertEqual(toks[1 : 1 + n_fill].tolist(), cont[:n_fill])
        for k in range(1 + n_fill, cur_tv):
          self.assertEqual(int(toks[k]), anchor)

    # Hybrid graft onto root when cont[0] is not in 0..3
    base_parents = [-1, 0, 1, 2, 0, 4, 5, 6]
    base_toks = np.array([10, 20, 21, 22, 99, 98, 97, 96], dtype=np.int32)
    base_meta = _build_full_tree_meta(base_parents)
    toks_h = base_toks.copy()
    meta_h = base_meta.copy()
    ng = _graft_copy_branch_into_tree(toks_h, meta_h, [30, 31, 32, 33, 34])
    self.assertEqual(ng, 4)
    np.testing.assert_array_equal(toks_h[:4], base_toks[:4])
    np.testing.assert_array_equal(meta_h[:4], base_meta[:4])
    self.assertEqual(toks_h[4:8].tolist(), [30, 31, 32, 33])
    np.testing.assert_array_equal(meta_h, _build_full_tree_meta([-1, 0, 1, 2, 0, 4, 5, 6]))

    # Hybrid graft deduplicates shared prefix [20, 21] in nodes 0..3 and attaches remaining at node 2
    toks_d = base_toks.copy()
    meta_d = base_meta.copy()
    ng_d = _graft_copy_branch_into_tree(toks_d, meta_d, [20, 21, 55, 56])
    self.assertEqual(ng_d, 2)
    self.assertEqual(toks_d[4:6].tolist(), [55, 56])
    self.assertEqual(int(toks_d[6]), 10)
    self.assertEqual(int(toks_d[7]), 10)
    np.testing.assert_array_equal(meta_d, _build_full_tree_meta([-1, 0, 1, 2, 2, 4, -1, -1]))

    # Zero-graft when entire continuation is already present inside nodes 0..3
    toks_z = base_toks.copy()
    meta_z = base_meta.copy()
    self.assertEqual(_graft_copy_branch_into_tree(toks_z, meta_z, [20, 21]), 0)
    np.testing.assert_array_equal(toks_z, base_toks)
    np.testing.assert_array_equal(meta_z, base_meta)

  def test_context_copy_bypass_preserves_mixed_batch_chaining(self) -> None:
    class VerifyReached(Exception):
      pass

    runner = Mock(top_k_out=64)
    runner.step_device_accept.side_effect = VerifyReached
    model = Qwen4TinygradModel.__new__(Qwen4TinygradModel)
    model.dflash2 = DFlash2Qwen4Drafter.__new__(DFlash2Qwen4Drafter)
    model.dflash2.block_size = model.t_v = 8
    model.use_context_copy = model.use_device_accept = model.use_cuda_graph = True
    model.ple_storage = model.ple_meta = None
    model.num_ple_heads = model.ple_row_bytes = 0
    slots = [0, 1]
    fragment = [90, 91, 92, 93, 94]
    short = fragment * 2 + fragment[:-1]
    full = fragment * 3 + fragment[:-1]
    draft_chained: list[bool] = []

    def draft_trees(_drafter, _slots, _pending, _anchors, **kwargs):
      draft_chained.append("chain_vpre_dst" in kwargs)
      shape = (2, kwargs["max_tv"])
      return np.zeros(shape, dtype=np.int32), np.zeros((*shape, 4), dtype=np.int32)

    with (
      patch.object(DFlash2Qwen4Drafter, "draft_trees", draft_trees),
      patch.object(model, "_ensure_slot_rope_ready"),
      patch.object(model, "_prepare_gdn_verify_meta", return_value=(np.zeros((2, 4)), 0)),
      patch.object(model, "_ensure_dflash2_tree_verify_runner", return_value=(runner, object(), object())),
      patch.object(model, "_ensure_dflash2_tree_accept_graph"),
      patch.object(model, "_ensure_tree_commit_dev_graph"),
    ):
      for width, second_history, bypass in ((4, [1, 2], False), (8, [1, 2], False), (8, short, False), (8, full, True)):
        with self.subTest(width=width, bypass=bypass):
          model.token_histories = [full, second_history]
          model._copy_indices = {}
          self.assertEqual(model.peek_context_copy_tv(1, 94), 8 if bypass else 4)
          draft_chained.clear()
          with self.assertRaises(VerifyReached):
            model._dflash2_tree_step_common(
              slots, slots, [94, 94], [len(full), len(second_history)], [0, 0],
              [{"temperature": 1.0, "top_k": 20}] * 2, cur_tv=width,
            )
          self.assertEqual(draft_chained, [] if bypass else [True])
          self.assertIs(runner.step_device_accept.call_args.kwargs["vpre_already_launched"], not bypass)
          acc_params = runner.step_device_accept.call_args.args[7]
          np.testing.assert_array_equal(acc_params[:, 6], [int(not bypass)] * len(slots))

  def test_03_mode_a_and_mode_b_lossless_sampling_parity_gpu_and_host(self) -> None:
    rng = np.random.default_rng(202612093)
    V, K_OUT = 64, 64
    T_V, DEPTH, Q_W = 8, 7, 16
    TEMP, TOP_P, TOP_K = 1.0, 0.95, 20

    # Peaked-but-broad logits so top-20 covers significant mass and grafted tokens have nonzero mass
    logits_base = (rng.standard_normal((T_V, V)) * 0.6).astype(np.float32)
    logits_base[0, :6] = np.array([2.2, 1.9, 1.6, 1.5, 1.2, 1.0], dtype=np.float32)
    logits_base[1, :6] = np.array([2.0, 1.7, 1.6, 1.3, 1.1, 0.9], dtype=np.float32)
    logits_base[4, :6] = np.array([2.1, 1.8, 1.4, 1.2, 1.0, 0.8], dtype=np.float32)

    topi_row = np.argsort(-logits_base, axis=-1, kind="stable")[:, :K_OUT].astype(np.int32)
    topv_row = np.take_along_axis(logits_base, topi_row, axis=-1).astype(np.float32)
    p0_ref = _expected_target_probs(logits_base[0], temp=TEMP, top_p=TOP_P, top_k=TOP_K)
    p1_ref = _expected_target_probs(logits_base[1], temp=TEMP, top_p=TOP_P, top_k=TOP_K)
    p4_ref = _expected_target_probs(logits_base[4], temp=TEMP, top_p=TOP_P, top_k=TOP_K)

    # 3a: Mode A (has_q=0) on linear chain 0->1->2->3->4->5->6->7
    anchor = 10
    cont_a = [2, 3, 4, 5, 6, 7, 8]
    toks_a, meta_a = _build_copy_linear_tree(anchor, cont_a, T_V)
    pars_a = meta_a[:, 0].copy()

    n_draws = 20000
    b_mc = 1000
    n_rounds = n_draws // b_mc

    tv_mc = Tensor(np.broadcast_to(topv_row[None], (b_mc, T_V, K_OUT)).copy(), device="CUDA").realize()
    ti_mc = Tensor(np.broadcast_to(topi_row[None], (b_mc, T_V, K_OUT)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    tt_a = Tensor(np.broadcast_to(toks_a[None], (b_mc, T_V)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    tm_a = Tensor(np.broadcast_to(meta_a[None], (b_mc, T_V, 4)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    ci_zero = Tensor.zeros((b_mc, DEPTH, Q_W), dtype=dtypes.int32, device="CUDA").realize()
    cp_zero = Tensor.zeros((b_mc, DEPTH, Q_W), dtype=dtypes.float32, device="CUDA").realize()
    pk_buf = Tensor.zeros((b_mc, T_V + 3), dtype=dtypes.int32, device="CUDA").realize()
    cm_buf = Tensor.zeros((b_mc, 4), dtype=dtypes.int32, device="CUDA").realize()
    im_buf = Tensor.zeros((b_mc, 4), dtype=dtypes.int32, device="CUDA").realize()

    cnt0_gpu = np.zeros((V,), dtype=np.int64)
    cnt4_gpu = np.zeros((V,), dtype=np.int64)
    multi_acc_gpu = 0
    for rd in range(n_rounds):
      sds = rng.integers(1, (1 << 62), size=b_mc, dtype=np.int64)
      par = _pack_tree_params(
        np.arange(b_mc, dtype=np.int32) % 4,
        np.full((b_mc,), 20 + rd, dtype=np.int32),
        sds,
        np.zeros((b_mc,), dtype=np.int32),
        temp=TEMP, top_p=TOP_P, top_k=TOP_K,
      )
      pk_buf, cm_buf, im_buf = cuda_dflash2_accept_tree(
        tt_a, tm_a, tv_mc, ti_mc, ci_zero, cp_zero,
        Tensor(par, dtype=dtypes.int32, device="CUDA").realize(), pk_buf, cm_buf, im_buf,
      )
      Tensor.realize(pk_buf)
      pk_np = pk_buf.numpy()
      cnt0_gpu += np.bincount(pk_np[:, 3], minlength=V)[:V]
      m3 = (pk_np[:, 0] >= 3) & (pk_np[:, 3] == 2) & (pk_np[:, 4] == 3) & (pk_np[:, 5] == 4)
      multi_acc_gpu += int(np.count_nonzero(pk_np[:, 0] >= 2))
      if np.any(m3):
        cnt4_gpu += np.bincount(pk_np[m3, 6], minlength=V)[:V]

    emp0_gpu = cnt0_gpu / float(n_draws)
    diff_a_gpu = float(np.max(np.abs(emp0_gpu - p0_ref)))
    self.assertLess(diff_a_gpu, 0.015, f"Mode A GPU step-0 max_abs_diff={diff_a_gpu:.5f}")
    self.assertGreater(multi_acc_gpu, 0)

    cnt0_host = np.zeros((V,), dtype=np.int64)
    multi_acc_host = 0
    for _ in range(n_draws):
      em, n_acc, _, _ = _verify_dflash2_tree_step(
        toks_a, pars_a, topv_row, topi_row, lambda: logits_base,
        TEMP, TOP_P, TOP_K, 0.0, 1.0, 0.0, None, K_OUT, rng, cand_ids=None, cand_probs=None,
      )
      cnt0_host[em[0]] += 1
      if n_acc >= 2:
        multi_acc_host += 1
    diff_a_host = float(np.max(np.abs(cnt0_host / float(n_draws) - p0_ref)))
    self.assertLess(diff_a_host, 0.015, f"Mode A Host step-0 max_abs_diff={diff_a_host:.5f}")
    self.assertGreater(multi_acc_host, 0)

    # 3b: Mode B Hybrid Root Adversarial (tok_copy=2 in cids[0] with cprobs[0] >= 0.30, attached to root 0)
    b_hyb = 500
    n_rounds_hyb = n_draws // b_hyb
    tv_hyb = Tensor(np.broadcast_to(topv_row[None], (b_hyb, T_V, K_OUT)).copy(), device="CUDA").realize()
    ti_hyb = Tensor(np.broadcast_to(topi_row[None], (b_hyb, T_V, K_OUT)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    pk_hyb = Tensor.zeros((b_hyb, T_V + 3), dtype=dtypes.int32, device="CUDA").realize()
    cm_hyb = Tensor.zeros((b_hyb, 4), dtype=dtypes.int32, device="CUDA").realize()
    im_hyb = Tensor.zeros((b_hyb, 4), dtype=dtypes.int32, device="CUDA").realize()

    # Proposal q[0]: tok 2 (copy target!) has weight 0.35; other top tokens share remaining 0.65
    q0_ids = np.arange(Q_W, dtype=np.int32)
    q0_probs = np.array([0.20, 0.15, 0.35, 0.10, 0.06, 0.04, 0.02, 0.02] + [0.0075] * 8, dtype=np.float32)
    q0_probs /= q0_probs.sum()
    q_sub_ids = np.arange(Q_W, dtype=np.int32)
    q_sub_probs = np.array([0.25, 0.20, 0.35, 0.05] + [0.0125] * 12, dtype=np.float32)
    q_sub_probs /= q_sub_probs.sum()

    def _build_hyb_trial_arrays(batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
      tt = np.zeros((batch, T_V), dtype=np.int32)
      tm = np.zeros((batch, T_V, 4), dtype=np.int32)
      ci = np.zeros((batch, DEPTH, Q_W), dtype=np.int32)
      cp = np.zeros((batch, DEPTH, Q_W), dtype=np.float32)
      for r in range(batch):
        ci[r, 1:4] = q_sub_ids
        ci[r, 0] = q0_ids
        cp[r, 0] = q0_probs
        for d in range(1, 4):
          cp[r, d] = q_sub_probs
        # Draft 2 root children + 1 depth-2 child in nodes 0..3 without replacement
        ch0 = _sample_wo_repl(rng, q0_ids, q0_probs, 2)
        ch1 = _sample_wo_repl(rng, q_sub_ids, q_sub_probs, 1)
        t_row = np.array([anchor, ch0[0], ch0[1], ch1[0], 0, 0, 0, 0], dtype=np.int32)
        m_row = _build_full_tree_meta([-1, 0, 0, 1, -1, -1, -1, -1])
        # Copy continuation starts with tok 2 (adversarial: q0_probs[2] == 0.35!)
        _graft_copy_branch_into_tree(t_row, m_row, [2, 3, 4, 5])
        tt[r] = t_row
        tm[r] = m_row
      return tt, tm, ci, cp

    cnt_hyb_gpu = np.zeros((V,), dtype=np.int64)
    copy_node_hits_gpu = 0
    for rd in range(n_rounds_hyb):
      tt_b, tm_b, ci_b, cp_b = _build_hyb_trial_arrays(b_hyb)
      sds = rng.integers(1, (1 << 62), size=b_hyb, dtype=np.int64)
      par = _pack_tree_params(
        np.arange(b_hyb, dtype=np.int32) % 4,
        np.full((b_hyb,), 40 + rd, dtype=np.int32),
        sds,
        np.full((b_hyb,), 2, dtype=np.int32),  # has_q == 2 for Mode B!
        temp=TEMP, top_p=TOP_P, top_k=TOP_K,
      )
      pk_hyb, cm_hyb, im_hyb = cuda_dflash2_accept_tree(
        Tensor(tt_b, dtype=dtypes.int32, device="CUDA").realize(),
        Tensor(tm_b, dtype=dtypes.int32, device="CUDA").realize(),
        tv_hyb, ti_hyb,
        Tensor(ci_b, dtype=dtypes.int32, device="CUDA").realize(),
        Tensor(cp_b, dtype=dtypes.float32, device="CUDA").realize(),
        Tensor(par, dtype=dtypes.int32, device="CUDA").realize(),
        pk_hyb, cm_hyb, im_hyb,
      )
      Tensor.realize(pk_hyb)
      pk_np = pk_hyb.numpy()
      cnt_hyb_gpu += np.bincount(pk_np[:, 3], minlength=V)[:V]
      for r in range(b_hyb):
        n_keep = int(pk_np[r, 0]) + 1
        pack = int(pk_np[r, 2])
        if any(((pack >> (3 * k)) & 7) >= 4 for k in range(n_keep)):
          copy_node_hits_gpu += 1

    diff_b_gpu = float(np.max(np.abs(cnt_hyb_gpu / float(n_draws) - p0_ref)))
    self.assertLess(diff_b_gpu, 0.015, f"Mode B GPU max_abs_diff={diff_b_gpu:.5f}")
    self.assertGreater(copy_node_hits_gpu, 0, "Expected Mode B GPU to accept grafted copy nodes >= 4")

    # Mode B Host verification
    tt_h_all, tm_h_all, ci_h_all, cp_h_all = _build_hyb_trial_arrays(n_draws)
    cnt_hyb_host = np.zeros((V,), dtype=np.int64)
    copy_node_hits_host = 0
    for i in range(n_draws):
      em, _, wp, _ = _verify_dflash2_tree_step(
        tt_h_all[i], tm_h_all[i, :, 0], topv_row, topi_row, lambda: logits_base,
        TEMP, TOP_P, TOP_K, 0.0, 1.0, 0.0, None, K_OUT, rng,
        cand_ids=ci_h_all[i], cand_probs=cp_h_all[i], q_node_limit=4,
      )
      cnt_hyb_host[em[0]] += 1
      if any(nd >= 4 for nd in wp):
        copy_node_hits_host += 1
    diff_b_host = float(np.max(np.abs(cnt_hyb_host / float(n_draws) - p0_ref)))
    self.assertLess(diff_b_host, 0.015, f"Mode B Host max_abs_diff={diff_b_host:.5f}")
    self.assertGreater(copy_node_hits_host, 0, "Expected Mode B Host to accept grafted copy nodes >= 4")

    # 3c: Child-attached length-1 copy leaf 1->4 (verifying is_chain does not bias conditional dist at node 1!)
    # Root 0 has children [1(tok=0), 2(tok=3)] sampled without replacement; node 1 gets copy leaf 4(tok=2)
    # even though tok=2 is in cids[1] with cprobs[1] = 0.35!
    # Also force root 0 to accept node 1 reliably in conditional slice by testing P(em[1] | em[0]==0, win1==1).
    q1_probs = np.array([0.15, 0.10, 0.35, 0.10] + [0.025] * 12, dtype=np.float32)
    q1_probs /= q1_probs.sum()
    cnt_c1_gpu = np.zeros((V,), dtype=np.int64)
    n_c1_gpu = 0
    leaf4_hits_gpu = 0
    for rd in range(n_rounds_hyb):
      tt_c = np.zeros((b_hyb, T_V), dtype=np.int32)
      tm_c = np.zeros((b_hyb, T_V, 4), dtype=np.int32)
      ci_c = np.zeros((b_hyb, DEPTH, Q_W), dtype=np.int32)
      cp_c = np.zeros((b_hyb, DEPTH, Q_W), dtype=np.float32)
      for r in range(b_hyb):
        ci_c[r, 0] = q0_ids
        cp_c[r, 0] = q0_probs
        ci_c[r, 1] = q0_ids
        cp_c[r, 1] = q1_probs
        ch0 = _sample_wo_repl(rng, q0_ids, q0_probs, 2)
        if ch0[0] == 0 or ch0[1] == 0:
          # Put 0 at node 1, other at node 2, then attach copy tok=2 as length-1 child of node 1 (`1 -> 4`)
          other = ch0[1] if ch0[0] == 0 else ch0[0]
          t_row = np.array([anchor, 0, other, anchor, 2, anchor, anchor, anchor], dtype=np.int32)
          m_row = _build_full_tree_meta([-1, 0, 0, -1, 1, -1, -1, -1])
        else:
          t_row = np.array([anchor, ch0[0], ch0[1], anchor, 2, anchor, anchor, anchor], dtype=np.int32)
          m_row = _build_full_tree_meta([-1, 0, 0, -1, 0, -1, -1, -1])
        tt_c[r] = t_row
        tm_c[r] = m_row
      sds = rng.integers(1, (1 << 62), size=b_hyb, dtype=np.int64)
      par = _pack_tree_params(
        np.arange(b_hyb, dtype=np.int32) % 4,
        np.full((b_hyb,), 80 + rd, dtype=np.int32),
        sds,
        np.full((b_hyb,), 2, dtype=np.int32),
        temp=TEMP, top_p=TOP_P, top_k=TOP_K,
      )
      pk_hyb, cm_hyb, im_hyb = cuda_dflash2_accept_tree(
        Tensor(tt_c, dtype=dtypes.int32, device="CUDA").realize(),
        Tensor(tm_c, dtype=dtypes.int32, device="CUDA").realize(),
        tv_hyb, ti_hyb,
        Tensor(ci_c, dtype=dtypes.int32, device="CUDA").realize(),
        Tensor(cp_c, dtype=dtypes.float32, device="CUDA").realize(),
        Tensor(par, dtype=dtypes.int32, device="CUDA").realize(),
        pk_hyb, cm_hyb, im_hyb,
      )
      Tensor.realize(pk_hyb)
      pk_np = pk_hyb.numpy()
      for r in range(b_hyb):
        n_acc = int(pk_np[r, 0])
        pack = int(pk_np[r, 2])
        if n_acc >= 1 and ((pack >> 3) & 7) == 1 and int(tt_c[r, 1]) == 0 and int(tt_c[r, 4]) == 2 and int(tm_c[r, 4, 0]) == 1:
          n_c1_gpu += 1
          cnt_c1_gpu[int(pk_np[r, 4])] += 1
          if n_acc >= 2 and ((pack >> 6) & 7) == 4:
            leaf4_hits_gpu += 1
    self.assertGreater(n_c1_gpu, 1500)
    self.assertGreater(leaf4_hits_gpu, 0)
    diff_c1_gpu = float(np.max(np.abs(cnt_c1_gpu / float(n_c1_gpu) - p1_ref)))
    self.assertLess(diff_c1_gpu, 0.03, f"Mode B is_chain leaf 1->4 GPU diff={diff_c1_gpu:.5f}")

    # Same child-attached 1->4 check on Host
    cnt_c1_host = np.zeros((V,), dtype=np.int64)
    n_c1_host = 0
    leaf4_hits_host = 0
    t_row_14 = np.array([anchor, 0, 1, anchor, 2, anchor, anchor, anchor], dtype=np.int32)
    m_row_14 = _build_full_tree_meta([-1, 0, 0, -1, 1, -1, -1, -1])
    ci_14 = np.zeros((DEPTH, Q_W), dtype=np.int32)
    cp_14 = np.zeros((DEPTH, Q_W), dtype=np.float32)
    ci_14[0] = q0_ids
    cp_14[0] = q0_probs
    ci_14[1] = q0_ids
    cp_14[1] = q1_probs
    for _ in range(n_draws):
      ch0 = _sample_wo_repl(rng, q0_ids, q0_probs, 2)
      t_cur = t_row_14.copy()
      m_cur = m_row_14.copy()
      if ch0[0] == 0 or ch0[1] == 0:
        other = ch0[1] if ch0[0] == 0 else ch0[0]
        t_cur[1], t_cur[2] = 0, other
      else:
        t_cur[1], t_cur[2] = ch0[0], ch0[1]
        m_cur = _build_full_tree_meta([-1, 0, 0, -1, 0, -1, -1, -1])
      em, n_acc, wp, _ = _verify_dflash2_tree_step(
        t_cur, m_cur[:, 0], topv_row, topi_row, lambda: logits_base,
        TEMP, TOP_P, TOP_K, 0.0, 1.0, 0.0, None, K_OUT, rng,
        cand_ids=ci_14, cand_probs=cp_14, q_node_limit=4,
      )
      if n_acc >= 1 and wp[1] == 1 and t_cur[1] == 0 and m_cur[4, 0] == 1:
        n_c1_host += 1
        cnt_c1_host[em[1]] += 1
        if 4 in wp:
          leaf4_hits_host += 1
    self.assertGreater(n_c1_host, 1500)
    self.assertGreater(leaf4_hits_host, 0)
    diff_c1_host = float(np.max(np.abs(cnt_c1_host / float(n_c1_host) - p1_ref)))
    self.assertLess(diff_c1_host, 0.03, f"Mode B is_chain leaf 1->4 Host diff={diff_c1_host:.5f}")

  def test_04_4l_mxfp8_end_to_end_context_copy_parity_and_server(self) -> None:
    rng = np.random.default_rng(202612094)
    gguf_path = self.work_dir / "synth_4l.gguf"
    packed_dir = self.work_dir / "packed_4l_mxfp8"
    df_dir = self.work_dir / "dflash2_2l"
    cfg_vals = _make_synth_4l_gguf(gguf_path, rng)
    pack_kw: dict[str, object] = {"ple_fmt": "mxfp8", "expert_fmt": "mxfp8"}
    if "require_tokenizer" in inspect.signature(pack_from_gguf).parameters:
      pack_kw["require_tokenizer"] = False
    pack_from_gguf(gguf_path, packed_dir, **pack_kw)
    gguf_path.unlink(missing_ok=True)
    _make_synth_dflash2_dir(df_dir, rng, vocab_size=cfg_vals["vocab_size"])

    base_tail = [31, 47, 83, 129, 211, 307, 419, 503, 617, 73, 91, 107, 241, 313, 421, 521]
    alt_prompt = [77, 99, 145, 256, 333, 444, 555, 666, 777, 888, 12, 34, 56, 78, 90, 101, 202, 303]

    # Stabilize a prompt that naturally repeats its ending 4-gram+continuation from earlier in the prompt
    m_cc = load_qwen4_packed(
      packed_dir, max_context=256, ple_cache_mb=32, use_cuda_graph=True,
      prefill_chunk_size=16, dflash2_dir=df_dir, dflash2_weight_fmt="mxfp8",
      draft_lm_head_mode="nvfp4", verify_moe_grouped=True, batch_size=2,
      use_device_accept=True, use_context_copy=True, verbose=False,
    )
    try:
      # Build a prompt where prefix repeat at pos 0..13 stabilizes (t0, t1) after trailing 16 tokens (>=10-gram)
      filler_41 = [((i * 19 + 400) % 500) + 20 for i in range(41)]
      prompt_copy: list[int] = []
      converged = False
      for seed_b in range(32):
        trial_tail = [((i * 37 + seed_b * 101) % 900) + 10 for i in range(16)]
        p_cur = [*trial_tail[-9:], 0, 0, 0, 0, 0, *filler_41, *trial_tail]
        prev_pair: tuple[int, int] | None = None
        for _ in range(8):
          m_cc.reset(batch_size=1)
          lg0 = m_cc.prefill_slot(0, p_cur, reset_slot=True, sync_dflash2=False).numpy()[0]
          t0 = int(np.argmax(lg0))
          t1, _ = m_cc.decode_slot_step(0, t0)
          t2, _ = m_cc.decode_slot_step(0, t1)
          t3, _ = m_cc.decode_slot_step(0, t2)
          t4, _ = m_cc.decode_slot_step(0, t3)
          if prev_pair == (t0, t1):
            prompt_copy = p_cur
            converged = True
            break
          prev_pair = (t0, t1)
          p_cur = [*trial_tail[-9:], t0, t1, t2, t3, t4, *filler_41, *trial_tail]
        if converged:
          break
      self.assertTrue(converged, "Failed to find fixed-point repeated 10-gram prompt")

      # Plain decode baseline for prompt_copy and alt_prompt (0-ULP ground truth)
      def _run_plain(pr: list[int], steps: int = 12) -> list[int]:
        m_cc.reset(batch_size=1)
        lg = m_cc.prefill_slot(0, pr, reset_slot=True, sync_dflash2=False).numpy()[0]
        tok = int(np.argmax(lg))
        out = [tok]
        for _ in range(steps - 1):
          tok, _ = m_cc.decode_slot_step(0, tok)
          out.append(tok)
        return out

      ref_copy = _run_plain(prompt_copy, 12)
      ref_alt = _run_plain(alt_prompt, 12)

      def _run_df2_tree(pr: list[int], *, use_cc: bool, use_dev: bool, min_steps: int = 4) -> list[int]:
        m_cc.use_context_copy = use_cc
        m_cc.use_device_accept = use_dev
        m_cc.reset(batch_size=1)
        lg = m_cc.prefill_slot(0, pr, reset_slot=True, sync_dflash2=True).numpy()[0]
        pend = int(np.argmax(lg))
        out = [pend]
        for _ in range(min_steps):
          tv_now = m_cc.peek_context_copy_tv(0, pend) if use_cc else 8
          em, _, _ = m_cc.dflash2_decode_step(0, pend, cur_tv=tv_now, params={"temperature": 0.0}, sync_commit=True, tree_mode=True)
          out.extend(em)
          pend = em[-1]
        return out

      # Mode A check: peek_context_copy_tv sees the >=10-gram match on step 0 (returns 8) and triggers bypass + accept
      m_cc.use_context_copy = True
      m_cc.context_copy_bypass_steps = 0
      m_cc.context_copy_accepted = 0
      out_cc_dev = _run_df2_tree(prompt_copy, use_cc=True, use_dev=True)
      self.assertGreater(m_cc.context_copy_bypass_steps, 0, "Expected Mode A bypass on repeated 10-gram prompt")
      self.assertGreater(m_cc.context_copy_accepted, 0, "Expected Mode A accepted tokens on stabilized 10-gram")
      self.assertEqual(out_cc_dev[:12], ref_copy[: min(12, len(out_cc_dev))])

      out_cc_host = _run_df2_tree(prompt_copy, use_cc=True, use_dev=False)
      self.assertEqual(out_cc_host[:12], ref_copy[: min(12, len(out_cc_host))])

      out_no_cc = _run_df2_tree(prompt_copy, use_cc=False, use_dev=True)
      self.assertEqual(out_no_cc[:12], ref_copy[: min(12, len(out_no_cc))])

      # Short 6..8-gram repeat in B=1 must NOT trigger Mode A, Mode B, or tv=8 promotion
      m_cc.use_context_copy = True
      m_cc.use_device_accept = True
      m_cc.reset(batch_size=1)
      lg_pk = m_cc.prefill_slot(0, prompt_copy, reset_slot=True, sync_dflash2=True).numpy()[0]
      pend_pk = int(np.argmax(lg_pk))
      self.assertEqual(m_cc.peek_context_copy_tv(0, pend_pk, strict=False), 8)
      self.assertEqual(m_cc.peek_context_copy_tv(0, pend_pk, strict=True), 8)

      prompt_short: list[int] = []
      short_conv = False
      for seed_s in range(32):
        tail_s = [((i * 41 + seed_s * 97) % 450) + 10 for i in range(16)]
        p_s = [*tail_s[-5:], 0, 0, 0, *filler_41, *tail_s]
        prev_s: tuple[int, int] | None = None
        for _ in range(8):
          m_cc.reset(batch_size=1)
          lgs = m_cc.prefill_slot(0, p_s, reset_slot=True, sync_dflash2=False).numpy()[0]
          ts0 = int(np.argmax(lgs))
          ts1, _ = m_cc.decode_slot_step(0, ts0)
          ts2, _ = m_cc.decode_slot_step(0, ts1)
          ts3, _ = m_cc.decode_slot_step(0, ts2)
          if prev_s == (ts0, ts1) and ts3 != filler_41[0]:
            prompt_short = p_s
            short_conv = True
            break
          prev_s = (ts0, ts1)
          p_s = [*tail_s[-5:], ts0, ts1, ts2, *filler_41, *tail_s]
        if short_conv:
          break
      self.assertTrue(short_conv, "Failed to stabilize short 6..8-gram prompt")
      ref_short = _run_plain(prompt_short, 12)
      m_cc.reset(batch_size=1)
      m_cc.context_copy_bypass_steps = 0
      m_cc.context_copy_hybrid_steps = 0
      lg_s0 = m_cc.prefill_slot(0, prompt_short, reset_slot=True, sync_dflash2=True).numpy()[0]
      pend_s0 = int(np.argmax(lg_s0))
      self.assertEqual(m_cc.peek_context_copy_tv(0, pend_s0, strict=False), 4)
      self.assertEqual(m_cc.peek_context_copy_tv(0, pend_s0, strict=True), 4)
      out_short = _run_df2_tree(prompt_short, use_cc=True, use_dev=True, min_steps=4)
      self.assertEqual(m_cc.context_copy_bypass_steps, 0)
      self.assertEqual(m_cc.context_copy_hybrid_steps, 0)
      self.assertEqual(out_short[:12], ref_short[: min(12, len(out_short))])

      # A short continuation keeps cur_tv=4. A full seven-token continuation permits cur_tv=8.
      m_cc.reset(batch_size=1)
      m_cc.token_histories[0] = [444, 93, 94, 91, 92, 93, 94, 91, 92, 93, 94, 91, 92, 93]
      self.assertEqual(m_cc.peek_context_copy_tv(0, 94, strict=False), 4)
      self.assertEqual(m_cc.peek_context_copy_tv(0, 94, strict=True), 4)
      m_cc.clear_context_copy_index(0)
      m_cc.token_histories[0] = [444, 93, 94, 91, 92, 93, 94, 91, 92, 93, 94, 91, 92, 93, 94, 91, 92, 93]
      self.assertEqual(m_cc.peek_context_copy_tv(0, 94, strict=False), 8)
      self.assertEqual(m_cc.peek_context_copy_tv(0, 94, strict=True), 8)

      # B=2 mixed batch at cur_tv=4: non-all_bypass must NOT enter Mode A or Mode B (preserves can_chain_vpre)
      m_cc.use_context_copy = True
      m_cc.use_device_accept = True
      m_cc.context_copy_bypass_steps = 0
      m_cc.context_copy_hybrid_steps = 0
      m_cc.reset(batch_size=2)
      lg_b0_4 = m_cc.prefill_slot(0, prompt_copy, reset_slot=True, sync_dflash2=True).numpy()[0]
      lg_b1_4 = m_cc.prefill_slot(1, alt_prompt, reset_slot=True, sync_dflash2=True).numpy()[0]
      p_b4 = [int(np.argmax(lg_b0_4)), int(np.argmax(lg_b1_4))]
      em_b4: dict[int, list[int]] = {0: [p_b4[0]], 1: [p_b4[1]]}
      for _ in range(4):
        em_m4, _, _ = m_cc.dflash2_decode_batch_step(
          [0, 1], p_b4, cur_tv=4, params_by_slot={0: {"temperature": 0.0}, 1: {"temperature": 0.0}},
          sync_commit=True, tree_mode=True,
        )
        em_b4[0].extend(em_m4[0])
        em_b4[1].extend(em_m4[1])
        p_b4 = [em_m4[0][-1], em_m4[1][-1]]
      self.assertEqual(m_cc.context_copy_bypass_steps, 0)
      self.assertEqual(m_cc.context_copy_hybrid_steps, 0)
      self.assertEqual(em_b4[0][:12], ref_copy[: min(12, len(em_b4[0]))])
      self.assertEqual(em_b4[1][:12], ref_alt[: min(12, len(em_b4[1]))])

      # Both slots keep the neural tree in a mixed batch at cur_tv=8.
      m_cc.context_copy_bypass_steps = 0
      m_cc.context_copy_hybrid_steps = 0
      m_cc.context_copy_accepted = 0
      m_cc.context_copy_hybrid_total_accepted = 0
      m_cc.reset(batch_size=2)
      lg_b0 = m_cc.prefill_slot(0, prompt_copy, reset_slot=True, sync_dflash2=True).numpy()[0]
      lg_b1 = m_cc.prefill_slot(1, alt_prompt, reset_slot=True, sync_dflash2=True).numpy()[0]
      p_b = [int(np.argmax(lg_b0)), int(np.argmax(lg_b1))]
      em_b: dict[int, list[int]] = {0: [p_b[0]], 1: [p_b[1]]}
      for _ in range(4):
        em_m, _, _ = m_cc.dflash2_decode_batch_step(
          [0, 1], p_b, cur_tv=8, params_by_slot={0: {"temperature": 0.0}, 1: {"temperature": 0.0}},
          sync_commit=True, tree_mode=True,
        )
        em_b[0].extend(em_m[0])
        em_b[1].extend(em_m[1])
        p_b = [em_m[0][-1], em_m[1][-1]]
      self.assertEqual(m_cc.context_copy_bypass_steps, 0)
      self.assertEqual(m_cc.context_copy_hybrid_steps, 0)
      self.assertEqual(m_cc.context_copy_accepted, 0)
      self.assertEqual(em_b[0][:12], ref_copy[: min(12, len(em_b[0]))])
      self.assertEqual(em_b[1][:12], ref_alt[: min(12, len(em_b[1]))])
      assert m_cc.dflash2 is not None
      self.assertEqual(int(m_cc.dflash2.ring_end[0]), int(m_cc.seq_positions[0]))
      self.assertEqual(int(m_cc.dflash2.ring_end[1]), int(m_cc.seq_positions[1]))

      # B=2 all-match batch at cur_tv=8: all_bypass=True triggers Mode A on both slots
      m_cc.context_copy_bypass_steps = 0
      m_cc.context_copy_accepted = 0
      m_cc.reset(batch_size=2)
      lg_a0 = m_cc.prefill_slot(0, prompt_copy, reset_slot=True, sync_dflash2=True).numpy()[0]
      lg_a1 = m_cc.prefill_slot(1, prompt_copy, reset_slot=True, sync_dflash2=True).numpy()[0]
      p_a = [int(np.argmax(lg_a0)), int(np.argmax(lg_a1))]
      em_a: dict[int, list[int]] = {0: [p_a[0]], 1: [p_a[1]]}
      for _ in range(4):
        em_ma, _, _ = m_cc.dflash2_decode_batch_step(
          [0, 1], p_a, cur_tv=8, params_by_slot={0: {"temperature": 0.0}, 1: {"temperature": 0.0}},
          sync_commit=True, tree_mode=True,
        )
        em_a[0].extend(em_ma[0])
        em_a[1].extend(em_ma[1])
        p_a = [em_ma[0][-1], em_ma[1][-1]]
      self.assertGreaterEqual(m_cc.context_copy_bypass_steps, 2)
      self.assertGreater(m_cc.context_copy_accepted, 0)
      self.assertEqual(em_a[0][:12], ref_copy[: min(12, len(em_a[0]))])
      self.assertEqual(em_a[1][:12], ref_copy[: min(12, len(em_a[1]))])

      # PrefixCheckpointCache capture/restore clears stale _copy_indices and stays bit-exact
      cache = PrefixCheckpointCache(max_checkpoints=4, max_bytes=128 * 1024 * 1024)
      m_cc.reset(batch_size=1)
      split_k = len(prompt_copy) - 6
      m_cc.prefill_slot(0, prompt_copy[:split_k], reset_slot=True, sync_dflash2=True)
      ckpt = m_cc.capture_slot_checkpoint(0)
      assert ckpt is not None
      cache.put(ckpt)
      hit = cache.match(prompt_copy, min_prefix=4)
      assert hit is not None
      m_cc.restore_slot_checkpoint(0, hit, sync_dflash2=True)
      self.assertNotIn(0, m_cc._copy_indices)
      off = 0
      lg_r = None
      while lg_r is None:
        off, lg_r = m_cc.prefill_slot_one_chunk(0, prompt_copy[split_k:], off, reset_slot=False, sync_dflash2=True)
      pend_r = int(np.argmax(lg_r.numpy()[0]))
      self.assertEqual(pend_r, ref_copy[0])
      em_r, _, _ = m_cc.dflash2_decode_step(0, pend_r, cur_tv=8, params={"temperature": 0.0}, sync_commit=True, tree_mode=True)
      self.assertEqual([pend_r, *em_r], ref_copy[: 1 + len(em_r)])

      # Qwen4ServerEngine /health check without touching live ports
      class _StubTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
          return ""
        def encode_ordinary(self, text: str) -> list[int]:
          return [1]

      eng = Qwen4ServerEngine(
        m_cc, _StubTok(), use_mtp=False, use_dflash2=True, dflash2_adaptive_tv=True, dflash2_tree=True, max_batch=2,
      )
      try:
        h = eng.health_info()
        self.assertTrue(h["context_copy"])
        self.assertIn("context_copy_bypass_steps", h["metrics"])
        self.assertIn("context_copy_hybrid_steps", h["metrics"])
        self.assertIn("context_copy_accepted", h["metrics"])
        self.assertIn("context_copy_hybrid_total_accepted", h["metrics"])
        self.assertGreater(int(h["metrics"]["context_copy_bypass_steps"]), 0)
        self.assertGreater(int(h["metrics"]["context_copy_accepted"]), 0)
      finally:
        eng.close()
    finally:
      m_cc.close()
      del m_cc
      _free_cuda()


if __name__ == "__main__":
  unittest.main()
