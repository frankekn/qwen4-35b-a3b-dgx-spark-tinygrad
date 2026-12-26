"""Offline CPU tests for Qwen4 DFlash-2 confidence varlen scheduling (X-0004)."""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
import json
import os
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dflash2_qwen4 import (
  DFlash2ConfidenceController,
  DFlash2Qwen4Drafter,
  _extract_draft_margins_milli,
)
from model_qwen4 import Qwen4TinygradModel, _verify_dflash2_block_dist_fn
from server_qwen4 import Qwen4ServerEngine, _validate_dflash2_sched_args


def _logits_row_to_cand_i32(vals: list[float]) -> np.ndarray:
  row = np.zeros((32,), dtype=np.int32)
  f = np.zeros((16,), dtype=np.float32)
  for i, v in enumerate(vals[:16]):
    f[i] = np.float32(v)
  row[16:32] = f.view(np.int32)
  return row


class _DummyTensor:
  def __init__(self, buf: int = 0):
    self.uop = SimpleNamespace(buffer=SimpleNamespace(_buf=buf))

  def realize(self):
    return self

  @classmethod
  def zeros(cls, *a, **kw):
    return cls(0)


class _DummyDrafter:
  def __init__(self, depth: int = 7, block_size: int = 8):
    self.depth = depth
    self.block_size = block_size
    self.num_taps = 5
    self.tap_layer_map = {1: 0}
    self.ring_from = [0] * 4
    self.ring_end = [0] * 4
    self.last_draft_margins: list[list[int]] | None = None
    self.draft_calls: list[dict] = []
    self.copy_calls: list[tuple[int, int, int]] = []
    self.ingested: list[tuple[list[int], list[int], list[int]]] = []

  def draft_blocks(self, slot_ids, pending_toks, anchors, temps, seeds, *,
                   top_ps=None, min_ps=None, top_ks=None, return_proposal=False,
                   max_tv=None, on_gpu_launched=None, copy_outputs=True,
                   need_chances=True, chain_vpre_dst=None, sync_on_chain=True,
                   capture_margins=False):
    self.draft_calls.append({
      "S": len(slot_ids),
      "max_tv": max_tv,
      "capture_margins": capture_margins,
      "return_proposal": return_proposal,
      "chain_vpre_dst": chain_vpre_dst,
    })
    if on_gpu_launched is not None:
      on_gpu_launched()
    S = len(slot_ids)
    tv = int(max_tv or self.block_size)
    walks = np.zeros((S, tv), dtype=np.int32)
    for r, pend in enumerate(pending_toks):
      walks[r, 0] = int(pend)
      for j in range(1, tv):
        walks[r, j] = (int(pend) + j) % 32
    if capture_margins:
      self.last_draft_margins = getattr(self, "_next_margins", [[4500] * (tv - 1) for _ in range(S)])
    else:
      self.last_draft_margins = None
    if return_proposal:
      d = tv - 1
      chances = np.full((S, d + 1), 0.9, dtype=np.float32)
      cids = np.zeros((S, d, 16), dtype=np.int32)
      cprobs = np.zeros((S, d, 16), dtype=np.float32)
      cprobs[:, :, 0] = 1.0
      return walks, chances, cids, cprobs
    return walks

  def copy_draft_proposal_slice_dev(self, S: int, src_depth: int, dst_depth: int) -> None:
    self.copy_calls.append((int(S), int(src_depth), int(dst_depth)))

  def record_ring_update(self, slot_ids, anchors, n_keeps):
    for sid, anc, nk in zip(slot_ids, anchors, n_keeps):
      if int(anc) >= 0:
        self.ring_end[int(sid)] = int(anc) + int(nk)

  def ingest_taps(self, slot, buf, anchor, n_keep, src_batch_idx=0, sync=True):
    self.ingested.append(([int(slot)], [int(anchor)], [int(n_keep)]))

  def ingest_taps_batch(self, sids, buf, anchors, n_keeps, sync=True):
    self.ingested.append((list(sids), list(anchors), list(n_keeps)))

  def run_ingest_taps_batch_dev(self, b_eff, t_v, buf):
    pass


class _DummyVerifyRunner:
  def __init__(self, b_eff: int, t_v: int, top_k_out: int = 64):
    self.b_eff = int(b_eff)
    self.t_v = int(t_v)
    self.top_k_out = int(top_k_out)
    self.allow_chain_vpre = True
    self.gexec_verify_pre = 1
    self.gexec_verify_post = 1
    self._d_cand = 1
    self._hc_nb = b_eff * t_v * 4
    self._h_cand = np.zeros((b_eff, t_v), dtype=np.int32)
    self.v_taps_bf16_buf = _DummyTensor()
    self.seen_calls: list[tuple[int, int]] = []

  def prepare_meta(self, *a, **kw):
    pass

  def prepare_ple_prev(self, *a, **kw):
    pass

  def prepare_accept_params(self, *a, **kw):
    pass

  def step_device_accept(self, vpre_jit, vpost_jit, acc_graph, padded_sids, cand_arr,
                         padded_anchors, padded_prev_slots, acc_params, ple_fn,
                         ingest_fn, **kw):
    b = len(padded_sids)
    eff_cand = self._h_cand if cand_arr is None else cand_arr
    tv = int(eff_cand.shape[1])
    self.seen_calls.append((b, tv))
    packed = np.zeros((b, tv + 1), dtype=np.int32)
    for r in range(b):
      if int(padded_anchors[r]) >= 0:
        n_acc = min(2, tv - 1)
        packed[r, 0] = n_acc
        for j in range(n_acc):
          packed[r, 1 + j] = int(eff_cand[r, 1 + j])
        packed[r, 1 + n_acc] = (int(eff_cand[r, 1 + n_acc - 1]) + 1) % 32
    ingest_fn()
    return packed, self.v_taps_bf16_buf, {"ple_overlap_s": 0.001, "verify_post_s": 0.002}


def _make_mock_model(batch_size: int = 4, use_cuda_graph: bool = True):
  m = object.__new__(Qwen4TinygradModel)
  m.device = "CUDA"
  m.batch_size = batch_size
  m.t_v = 8
  m.cfg = SimpleNamespace(max_context=4096, vocab_size=32, hidden_size=16, hc_count=4, eos_token_id=30, eot_token_id=31)
  m.use_cuda_graph = use_cuda_graph
  m.use_device_accept = True
  m.ple_storage = SimpleNamespace(resident_gpu_active=True, cancel_spec_prefetch=lambda: None)
  m.ple_meta = None
  m.num_ple_heads = 0
  m.ple_row_bytes = 0
  m.seq_positions = [10] * batch_size
  m.seq_pos = 10
  m.token_histories = [[1] * 10 for _ in range(batch_size)]
  m._mtp_slots = [0] * batch_size
  m._mtp_active_slots = [True] * batch_size
  m._dflash2_active_slots = [True] * batch_size
  m._mtp_base_positions = [0] * batch_size
  m._mtp_prev_emitted_slots = [[] for _ in range(batch_size)]
  m._slot_mtp_synced_pos = [-1] * batch_size
  m._gdn_pending = {}
  m._gdn_cache_bank = 0
  m._gdn_step_caches = []
  m._dflash2_verify_runners = {}
  m._dflash2_accept_graphs = {}
  m._ensure_slot_rope_ready = lambda slot, pos: None
  m._prepare_gdn_verify_meta = lambda sids, psids, panc: (np.zeros((len(psids), 4), dtype=np.int32), 0)
  m._get_ple_prev_arr = lambda sids: np.zeros((len(sids), 1), dtype=np.int64)
  m._lookup_ple_raw = lambda *a, **kw: None
  m._lookup_ple_into = lambda *a, **kw: False
  m._invalidate_slot_last_hx = lambda sid: None
  m._run_gdn_commit = lambda *a, **kw: None
  m.dflash2 = _DummyDrafter()
  m.dflash2.ring_end = [10] * batch_size
  seen_runners: list[_DummyVerifyRunner] = []

  def _ensure_vr(b_eff: int, t_v: int | None = None):
    tv_i = int(t_v or 8)
    key = (int(b_eff), tv_i)
    if key not in m._dflash2_verify_runners:
      r = _DummyVerifyRunner(b_eff, tv_i)
      seen_runners.append(r)
      m._dflash2_verify_runners[key] = (r, object(), object())
    return m._dflash2_verify_runners[key]

  m._ensure_dflash2_verify_runner = _ensure_vr
  m._ensure_dflash2_accept_graph = lambda b_eff, t_v: object()
  return m, seen_runners


class TestQwen4SpecScheduler(unittest.TestCase):
  def test_extract_draft_margins_greedy_sampled_mixed_and_pad(self) -> None:
    cand = np.stack([
      _logits_row_to_cand_i32([1.0, 4.0, 2.0]),  # unsorted top-2: 4.0 vs 2.0
      _logits_row_to_cand_i32([float("nan"), float("nan")]),
      _logits_row_to_cand_i32([5.0, 3.0]),
      _logits_row_to_cand_i32([2.0, 2.0]),
      _logits_row_to_cand_i32([10.0, 0.0]),
      _logits_row_to_cand_i32([10.0, 0.0]),
    ], axis=0)
    chances_a = np.array([
      [1.0, 0.5, 0.5],
      [1.0, 0.9, 0.9],
      [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    chances_b = np.array([
      [1.0, 0.1, 0.1],
      [1.0, 0.1, 0.1],
      [0.0, 0.0, 0.0],
    ], dtype=np.float32)

    m_a = _extract_draft_margins_milli(cand, chances_a, [0.0, 0.5, 0.0], [10, 12, -1], depth=2, cap=0.0)
    m_b = _extract_draft_margins_milli(cand, chances_b, [0.0, 0.5, 0.0], [10, 12, -1], depth=2, cap=0.0)
    self.assertEqual(m_a, m_b, "margins must not depend on drawn token probabilities")
    self.assertEqual(m_a[0], [2000, 0])
    # Slot 1 sampled (temp=0.5): row 2 has top-2 unary logits (5.0, 3.0) -> (2.0 / 0.5) * 1000 = 4000; row 3 tie -> 0
    self.assertEqual(m_a[1], [4000, 0])
    self.assertEqual(m_a[2], [])

    m_cap = _extract_draft_margins_milli(cand[:2], None, [0.0], [10], depth=2, cap=30.0)
    self.assertGreater(m_cap[0][0], 1900)
    self.assertLess(m_cap[0][0], 2000)
    self.assertEqual(m_cap[0][1], 0)

    self.assertEqual(_extract_draft_margins_milli(None, None, [0.0, 0.8], [5, 6], depth=2), [[0, 0], [0, 0]])

  def test_sampled_confidence_unbiased_against_astra_counterexample(self) -> None:
    # Target == draft at every position; pos 4 (index 3) is P(A)=0.9, P(B)=0.1.
    # Conditioning T_v on the drawn token probability shifted P(A) from 0.90 to 0.99;
    # conditioning only on pre-draw cand_buf unary logits keeps T_v invariant and P(A) == 0.90.
    import math
    p_a = 0.9
    gap = math.log(p_a / (1.0 - p_a))
    cand_rows = np.stack([
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 1
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 2
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 3
      _logits_row_to_cand_i32([gap, 0.0]),    # pos 4: P(A)=0.9, P(B)=0.1 at temp=1.0
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 5
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 6
      _logits_row_to_cand_i32([10.0, 0.0]),   # pos 7
    ], axis=0)
    ch_a = np.array([[1.0, 1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 1.0]], dtype=np.float32)
    ch_b = np.array([[1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0]], dtype=np.float32)
    ctrl = DFlash2ConfidenceController(mode="conf")
    m_draw_a = _extract_draft_margins_milli(cand_rows, ch_a, [1.0], [10], depth=7)
    m_draw_b = _extract_draft_margins_milli(cand_rows, ch_b, [1.0], [10], depth=7)
    self.assertEqual(m_draw_a, m_draw_b)
    tv_a = ctrl.choose_tv(m_draw_a, ["sampled"], max_tv=8, batch_size=1, max_context=10)
    tv_b = ctrl.choose_tv(m_draw_b, ["sampled"], max_tv=8, batch_size=1, max_context=10)
    self.assertEqual(tv_a, tv_b)

    rng = np.random.default_rng(20261226)
    n_trials = 20000
    tok_a, tok_b = 1, 2
    cnt_a = 0
    for _ in range(n_trials):
      d3 = tok_a if rng.random() < p_a else tok_b
      ch = ch_a if d3 == tok_a else ch_b
      margins = _extract_draft_margins_milli(cand_rows, ch, [1.0], [10], depth=7)
      tv = ctrl.choose_tv(margins, ["sampled"], max_tv=8, batch_size=1, max_context=10)
      depth = tv - 1
      drafts = np.full((depth,), 0, dtype=np.int32)
      if depth > 3:
        drafts[3] = d3
      q_ids = np.zeros((depth, 2), dtype=np.int32)
      q_probs = np.zeros((depth, 2), dtype=np.float32)
      q_probs[:, 0] = 1.0
      if depth > 3:
        q_ids[3] = [tok_a, tok_b]
        q_probs[3] = [p_a, 1.0 - p_a]
      emitted, _n_acc = _verify_dflash2_block_dist_fn(
        drafts,
        lambda k: ([tok_a, tok_b], [p_a, 1.0 - p_a]) if k == 3 else ([0], [1.0]),
        q_ids, q_probs, rng,
      )
      out_tok = emitted[3] if len(emitted) > 3 else (tok_a if rng.random() < p_a else tok_b)
      if out_tok == tok_a:
        cnt_a += 1
    p_emp = cnt_a / float(n_trials)
    self.assertAlmostEqual(p_emp, p_a, delta=0.015, msg=f"biased sampled P(A)={p_emp:.4f} expected {p_a:.2f}")

  def test_controller_env_selection_bands_censoring_and_mixed_isolation(self) -> None:
    with patch.dict(os.environ, {"QWEN4_DFLASH2_SCHED": "conf"}):
      c = DFlash2ConfidenceController(mode="adaptive")
      self.assertEqual(c.mode, "conf")
      self.assertTrue(c.is_confidence_mode)
    with patch.dict(os.environ, {"QWEN4_DFLASH2_SCHED": ""}):
      c_def = DFlash2ConfidenceController(mode="adaptive")
      self.assertEqual(c_def.mode, "adaptive")
      self.assertFalse(c_def.is_confidence_mode)

    ctrl = DFlash2ConfidenceController(mode="conf")
    sharp = [[4500] * 7]
    muddy = [[100] * 7]
    self.assertEqual(ctrl.choose_tv(sharp, ["greedy"], max_tv=8, batch_size=1, max_context=128), 8)
    self.assertEqual(ctrl.choose_tv(muddy, ["greedy"], max_tv=8, batch_size=1, max_context=128), 4)
    self.assertEqual(ctrl.choose_tv(sharp, ["greedy"], max_tv=6, batch_size=1, max_context=128), 6)
    self.assertEqual(ctrl.choose_tv(sharp, ["greedy"], max_tv=4, batch_size=1, max_context=128), 4)

    # _tv_hist counts forced and chosen steps exactly once inside record_step.
    ctrl.record_step(slot_modes=["greedy"], pos=128, batch_size=1, T_v=4, margins_per_slot=sharp, accepted_counts=[2], draft_ms=2.0, verify_ms=24.0)
    ctrl.record_step(slot_modes=["greedy", "sampled"], pos=128, batch_size=2, T_v=8, margins_per_slot=[sharp[0], muddy[0]], accepted_counts=[6, 1], draft_ms=2.2, verify_ms=36.0)
    st = ctrl.stats()
    self.assertEqual(st["tv_hist"], {4: 1, 8: 1})
    self.assertEqual(st["total_accepted"], 9)

    # Mixed-batch calibration isolation: greedy slot updates greedy table only, sampled slot updates sampled table only.
    ctrl_iso = DFlash2ConfidenceController(mode="conf")
    cal = ctrl_iso._get_sched(2).calibrator
    p_s_before = cal.p_accept("sampled", 0, 4500)
    p_g_before = cal.p_accept("greedy", 0, 100)
    for _ in range(8):
      ctrl_iso.record_step(
        slot_modes=["greedy", "sampled"], pos=64, batch_size=2, T_v=8,
        margins_per_slot=[[4500] * 7, [100] * 7], accepted_counts=[0, 7],
        draft_ms=2.0, verify_ms=34.0,
      )
    self.assertAlmostEqual(cal.p_accept("sampled", 0, 4500), p_s_before, places=6)
    self.assertAlmostEqual(cal.p_accept("greedy", 0, 100), p_g_before, places=6)

    # Multi-slot per-bucket spec_conf accuracy symmetry ([0, 7] and [7, 0] both report 50%).
    for acc_pair in ([0, 7], [7, 0]):
      ctrl_sym = DFlash2ConfidenceController(mode="conf")
      ctrl_sym.record_step(
        slot_modes=["greedy", "greedy"], pos=64, batch_size=2, T_v=8,
        margins_per_slot=[[3000] * 7, [3000] * 7], accepted_counts=acc_pair,
        draft_ms=2.0, verify_ms=34.0,
      )
      sc2 = ctrl_sym.stats()["spec_conf"]["2"]
      self.assertEqual(sc2["accepted"], 7)
      self.assertEqual(sc2["drafted"], 14)
      self.assertAlmostEqual(sc2["acc_rate"], 0.5, places=6)

    # Context-band isolation: pos=32768 must not move band 0 estimate.
    ctrl_b = DFlash2ConfidenceController(mode="conf")
    b0_before = ctrl_b._get_sched(1).est_verify_ms(8, 128)
    for _ in range(15):
      ctrl_b.record_step(
        slot_modes=["greedy"], pos=32768, batch_size=1, T_v=8,
        margins_per_slot=sharp, accepted_counts=[5], draft_ms=2.0, verify_ms=70.0,
      )
    self.assertAlmostEqual(ctrl_b._get_sched(1).est_verify_ms(8, 128), b0_before, places=4)
    self.assertGreater(ctrl_b._get_sched(1).est_verify_ms(8, 32768), 65.0)

    # Right-censoring check at depth=2 (first unverified index) + negative check.
    ctrl_c = DFlash2ConfidenceController(mode="conf")
    p2_c_before = ctrl_c._get_sched(1).calibrator.p_accept("greedy", 2, 3000)
    for _ in range(10):
      ctrl_c.record_step(
        slot_modes=["greedy"], pos=0, batch_size=1, T_v=8,
        margins_per_slot=[[3000] * 7], accepted_counts=[2], all_accepted_flags=[True],
        draft_ms=2.0, verify_ms=34.0,
      )
    self.assertAlmostEqual(ctrl_c._get_sched(1).calibrator.p_accept("greedy", 2, 3000), p2_c_before, places=6)
    ctrl_u = DFlash2ConfidenceController(mode="conf")
    p2_u_before = ctrl_u._get_sched(1).calibrator.p_accept("greedy", 2, 3000)
    for _ in range(10):
      ctrl_u.record_step(
        slot_modes=["greedy"], pos=0, batch_size=1, T_v=8,
        margins_per_slot=[[3000] * 7], accepted_counts=[2], all_accepted_flags=[False],
        draft_ms=2.0, verify_ms=34.0,
      )
    self.assertLess(ctrl_u._get_sched(1).calibrator.p_accept("greedy", 2, 3000), p2_u_before)

  def test_fail_fast_guards_and_serve_sh(self) -> None:
    bad_cli = [
      (SimpleNamespace(dflash2=None, dflash2_sched="conf", dflash2_tree=False, no_adaptive_tv=False), {}),
      (SimpleNamespace(dflash2="x", dflash2_sched="conf", dflash2_tree=True, no_adaptive_tv=False), {}),
      (SimpleNamespace(dflash2="x", dflash2_sched="conf", dflash2_tree=False, no_adaptive_tv=True), {}),
      (SimpleNamespace(dflash2=None, dflash2_sched="adaptive", dflash2_tree=False, no_adaptive_tv=False), {"QWEN4_DFLASH2_SCHED": "conf"}),
      (SimpleNamespace(dflash2="x", dflash2_sched="adaptive", dflash2_tree=True, no_adaptive_tv=False), {"QWEN4_DFLASH2_SCHED": "conf"}),
      (SimpleNamespace(dflash2="x", dflash2_sched="adaptive", dflash2_tree=False, no_adaptive_tv=True), {"QWEN4_DFLASH2_SCHED": "conf"}),
    ]
    for ns, env in bad_cli:
      self.assertIsNotNone(_validate_dflash2_sched_args(ns, env), f"expected error for {ns} {env}")
    self.assertIsNone(_validate_dflash2_sched_args(SimpleNamespace(dflash2="x", dflash2_sched="conf", dflash2_tree=False, no_adaptive_tv=False), {}))
    self.assertIsNone(_validate_dflash2_sched_args(SimpleNamespace(dflash2=None, dflash2_sched="adaptive", dflash2_tree=False, no_adaptive_tv=False), {}))

    fake_model = SimpleNamespace(dflash2=SimpleNamespace(block_size=8), mtp=None, cfg=SimpleNamespace(max_context=4096), batch_size=4)
    fake_tok = SimpleNamespace()
    with self.assertRaises(ValueError):
      Qwen4ServerEngine(fake_model, fake_tok, use_dflash2=False, dflash2_sched="conf")
    with self.assertRaises(ValueError):
      Qwen4ServerEngine(fake_model, fake_tok, use_dflash2=True, dflash2_tree=True, dflash2_sched="conf")
    with self.assertRaises(ValueError):
      Qwen4ServerEngine(fake_model, fake_tok, use_dflash2=True, dflash2_adaptive_tv=False, dflash2_sched="conf")
    with patch("server_qwen4.threading.Thread", return_value=SimpleNamespace(start=lambda: None, join=lambda **kw: None, is_alive=lambda: False)):
      eng_ok = Qwen4ServerEngine(fake_model, fake_tok, use_dflash2=True, dflash2_tree=False, dflash2_adaptive_tv=True, dflash2_sched="conf")
      self.assertEqual(eng_ok.dflash2_sched, "conf")
      self.assertIsNotNone(eng_ok.dflash2_conf_controller)

    m_err, _ = _make_mock_model(batch_size=1)
    with self.assertRaises(ValueError):
      m_err.generate_dflash2([1], max_new_tokens=4, tree_mode=True, conf_sched=True)
    with self.assertRaises(ValueError):
      m_err.generate_dflash2([1], max_new_tokens=4, adaptive_tv=False, conf_sched=True)

    # Check serve.sh emits --dflash2-sched conf only when requested, and fails fast without DFLASH2.
    repo = os.path.dirname(os.path.abspath(__file__))
    scratch = os.path.join(repo, ".test_scratch", "serve_sh_test")
    os.makedirs(scratch, exist_ok=True)
    fake_py = os.path.join(scratch, "fake_py.py")
    with open(fake_py, "w", encoding="utf-8") as f:
      f.write("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    os.chmod(fake_py, 0o755)
    base_env = dict(os.environ, PYTHON_BIN=fake_py, MODEL=scratch, DFLASH2=scratch)
    res_def = subprocess.run([os.path.join(repo, "serve.sh"), "run"], env=base_env, capture_output=True, text=True, timeout=10)
    self.assertEqual(res_def.returncode, 0, res_def.stderr)
    self.assertNotIn("--dflash2-sched", json.loads(res_def.stdout.strip()))
    res_conf = subprocess.run([os.path.join(repo, "serve.sh"), "run"], env=dict(base_env, DFLASH2_SCHED="conf"), capture_output=True, text=True, timeout=10)
    self.assertEqual(res_conf.returncode, 0, res_conf.stderr)
    argv_conf = json.loads(res_conf.stdout.strip())
    self.assertEqual(argv_conf[argv_conf.index("--dflash2-sched") + 1], "conf")
    for env_k in ("DFLASH2_SCHED", "QWEN4_DFLASH2_SCHED"):
      no_df_env = dict(os.environ, PYTHON_BIN=fake_py, MODEL=scratch, DFLASH2="", QWEN4_DFLASH2_DIR="")
      no_df_env[env_k] = "conf"
      res_bad = subprocess.run([os.path.join(repo, "serve.sh"), "run"], env=no_df_env, capture_output=True, text=True, timeout=10)
      self.assertNotEqual(res_bad.returncode, 0, f"expected fail-fast for {env_k}=conf without DFLASH2")

  def test_cand_state_partial_alloc_rollback_and_double_close(self) -> None:
    import dflash2_qwen4 as df_mod

    for fail in ("cand", "graph", "none"):
      d = object.__new__(DFlash2Qwen4Drafter)
      d.device = "CUDA"
      d.depth = 7
      d.block_size = 8
      d.is_causal = True
      d.hidden_size = 16
      d.layers = []
      d.norm = _DummyTensor()
      d.hproj = None
      d.pred_bf16 = _DummyTensor()
      d.succ_bf16 = _DummyTensor()
      d.ring_bf16 = _DummyTensor()
      d.vocab_size = 32
      d.cap = 0.0
      d.eps = 1e-6
      d.theta = 1e4
      d.q_heads = 4
      d.kv_heads = 1
      d.conv_group_size = 16
      d.target = SimpleNamespace(embed_tokens_gpu=_DummyTensor(), _draft_lm_head=lambda x: x)
      d._draft_states = {}
      d._draft_states_short = {}
      d._draft_cand_states = {}
      d._draft_tree_states = {}
      d._ingest_batch_states = {}
      d._draft_dev_ptrs = {}
      d._blk_ingest_events = []
      d._pf_ingest_events = []
      d._ingest_blk_graph = None
      d._ev_draft_done = None
      d._p_ingest_meta = None
      d._p_pf_meta = None
      d._p_pf_pb = None
      live: set[int] = set()
      freed: list[int] = []

      def _alloc(dev, shape, dtype):
        if fail == "cand" and len(live) == 9:
          raise RuntimeError("cand")
        k = len(live) + 1
        live.add(k)
        return np.zeros(shape, dtype=dtype), k

      def _free(dev, ptr):
        if ptr is None:
          return
        self.assertIn(ptr, live, f"double free detected for ptr={ptr}")
        live.remove(ptr)
        freed.append(ptr)

      def _graph(*a, **kw):
        if fail == "graph":
          raise RuntimeError("graph")
        return SimpleNamespace(close=lambda: None)

      with ExitStack() as stack:
        stack.enter_context(patch.object(df_mod, "Tensor", _DummyTensor))
        stack.enter_context(patch.object(df_mod, "Device", {"CUDA": SimpleNamespace()}))
        stack.enter_context(patch.object(df_mod, "_alloc_pinned_np", _alloc))
        stack.enter_context(patch.object(df_mod, "_free_pinned_ptr", _free))
        stack.enter_context(patch.object(df_mod, "SimpleCUDAGraph", _graph))
        if fail != "none":
          with self.assertRaises(RuntimeError):
            d._ensure_draft_state(1)
          self.assertEqual(live, set())
          self.assertEqual(d._draft_states, {})
          self.assertEqual(d._draft_cand_states, {})
        else:
          st = d._ensure_draft_state(1)
          self.assertEqual(len(st), 20)
          self.assertEqual(len(st[-1]), 9)
          self.assertEqual(len(live), 10)
          d.close()
          self.assertEqual(live, set())
          self.assertEqual(len(freed), 10)
          d.close()  # double-close must not double-free
          self.assertEqual(len(freed), 10)

  def test_resize_batch_frees_cand_states_and_top16_validates_cand_buf(self) -> None:
    import sys
    import dflash2_qwen4 as df_mod
    from cuda_kernels_qwen4 import cuda_dflash2_top16_select
    from tinygrad import dtypes
    from tinygrad.uop.ops import Ops

    d = object.__new__(DFlash2Qwen4Drafter)
    d.device = "CUDA"
    d.max_batch = 1
    d.n_layers = 1
    d.win = 16
    d.kv_heads = 1
    d.head_dim = 8
    d._ingest_blk_graph = SimpleNamespace(close=lambda: None)
    d._ingest_pf_jits = {}
    d._draft_states = {1: (SimpleNamespace(close=lambda: None), [101])}
    d._draft_states_short = {(1, 3): (SimpleNamespace(close=lambda: None), [102])}
    d._draft_cand_states = {(1, 7): (_DummyTensor(), np.zeros((7, 32), dtype=np.int32), 201), (1, 3): (_DummyTensor(), np.zeros((3, 32), dtype=np.int32), 202)}
    d._draft_tree_states = {}
    d._draft_tree_dev_ptrs = {}
    d._ingest_batch_states = {}
    d._build_ingest_blk_graph = lambda: SimpleNamespace(close=lambda: None)
    live = {101, 102, 201, 202}
    freed: list[int] = []
    fake_cuda = SimpleNamespace(cuCtxSetCurrent=lambda *a: 0, cuStreamSynchronize=lambda *a: 0)
    fake_ops_cuda = SimpleNamespace(check=lambda rc: None)
    with ExitStack() as stack:
      stack.enter_context(patch.dict(sys.modules, {
        "tinygrad.runtime.autogen": SimpleNamespace(cuda=fake_cuda),
        "tinygrad.runtime.ops_cuda": fake_ops_cuda,
      }))
      stack.enter_context(patch.object(df_mod, "Device", {"CUDA": SimpleNamespace(context=None, streams=[None])}))
      stack.enter_context(patch.object(df_mod, "Tensor", _DummyTensor))
      stack.enter_context(patch.object(df_mod, "_free_pinned_ptr", lambda _dev, p: (live.remove(p), freed.append(p))))
      d.resize_batch(4)
    self.assertEqual(live, set())
    self.assertEqual(d._draft_cand_states, {})
    self.assertEqual(sorted(freed), [101, 102, 201, 202])

    # cand_buf validation in cuda_dflash2_top16_select (bad shape, dtype, device, non-contiguous op, plus real Tensor.zeros RESHAPE->BUFFER accept)
    import cuda_kernels_qwen4 as ck_mod
    from tinygrad import Tensor as RealTensor
    def _mk_t(shape, dtype=dtypes.float32, dev="CUDA:0", op=Ops.BUFFER, src=()):
      return SimpleNamespace(shape=shape, dtype=dtype, device=dev, uop=SimpleNamespace(op=op, shape=shape, src=src))
    base_kw = dict(
      logits_f32=_mk_t((7, 256)), g_f32=_mk_t((7, 256)), anchors_i32=_mk_t((1,), dtypes.int32),
      pred_bf16=_mk_t((1,), dtypes.bfloat16), succ_bf16=_mk_t((1,), dtypes.bfloat16),
      keys_i32=_mk_t((1, 7), dtypes.int32), vocab_size=256, depth=7,
    )
    bad_bufs = [
      _mk_t((7, 16), dtypes.int32, "CUDA:0", Ops.BUFFER),
      _mk_t((7, 32), dtypes.float32, "CUDA:0", Ops.BUFFER),
      _mk_t((7, 32), dtypes.int32, "CPU", Ops.BUFFER),
      _mk_t((7, 32), dtypes.int32, "CUDA:0", Ops.RESHAPE, src=(SimpleNamespace(op=Ops.PERMUTE, shape=(7, 32), src=()),)),
      _mk_t((7, 32), dtypes.int32, "CUDA:0", Ops.RESHAPE, src=(SimpleNamespace(op=Ops.BUFFER, shape=(7, 64), src=()),)),
    ]
    real_z = RealTensor.zeros((7, 32), dtype=dtypes.int32, device="CPU").realize()
    good_buf = SimpleNamespace(
      shape=real_z.shape, dtype=real_z.dtype, device="CUDA:0", uop=real_z.uop,
      custom_kernel=lambda *ca, **ckw: (_DummyTensor(),),
    )
    with ExitStack() as stack:
      stack.enter_context(patch.object(ck_mod, "build_dflash2_top16_srcs", lambda *a, **kw: ("p", "", "m", "", "s", "")))
      stack.enter_context(patch.object(ck_mod, "_compile_cuda", lambda *a, **kw: b""))
      stack.enter_context(patch.object(ck_mod, "_as_contig", lambda t, _dt: t))
      stack.enter_context(patch.object(ck_mod, "Tensor", SimpleNamespace(empty=lambda *a, **kw: SimpleNamespace(custom_kernel=lambda *ca, **ckw: (_DummyTensor(), _DummyTensor(), _DummyTensor(), _DummyTensor())))))
      for bb in bad_bufs:
        with self.assertRaises(ValueError):
          cuda_dflash2_top16_select(cand_buf=bb, **base_kw)
      # Real tinygrad Tensor.zeros().realize() (Ops.RESHAPE -> Ops.BUFFER) must be accepted.
      cuda_dflash2_top16_select(cand_buf=good_buf, **base_kw)

  def test_decode_step_and_batch_step_conf_and_default_path(self) -> None:
    # 1. Default adaptive path passes capture_margins=False.
    m_def, _ = _make_mock_model(batch_size=1)
    with patch("model_qwen4.DFlash2Qwen4Drafter.draft_blocks", _DummyDrafter.draft_blocks):
      m_def.dflash2_decode_step(0, 3, cur_tv=8, params={"temperature": 0.0})
    self.assertFalse(m_def.dflash2.draft_calls[0]["capture_margins"])

    # 2. B=1 conf path: muddy margins shrink T_v=8 -> 4 and slice device proposal in sampled mode.
    m_b1, runners_b1 = _make_mock_model(batch_size=1)
    m_b1.dflash2._next_margins = [[100] * 7]
    ctrl_b1 = DFlash2ConfidenceController(mode="conf")
    with patch("model_qwen4.DFlash2Qwen4Drafter.draft_blocks", _DummyDrafter.draft_blocks):
      _em, _acc, tm = m_b1.dflash2_decode_step(
        0, 3, cur_tv=8,
        params={"temperature": 0.7, "top_p": 0.95, "top_k": 16, "rng": np.random.default_rng(7)},
        conf_controller=ctrl_b1,
      )
    self.assertTrue(m_b1.dflash2.draft_calls[0]["capture_margins"])
    self.assertEqual(int(tm["cur_tv"]), 4)
    self.assertEqual(m_b1.dflash2.copy_calls, [(1, 7, 3)])
    self.assertEqual(ctrl_b1.stats()["tv_hist"], {4: 1})
    self.assertEqual(max(b for r in runners_b1 for b, _ in r.seen_calls), 1)

    # When cur_tv == draft_tv (sharp margins keep T_v=8), no device proposal slice copy occurs.
    m_b1.dflash2._next_margins = [[4500] * 7]
    m_b1.dflash2.copy_calls.clear()
    with patch("model_qwen4.DFlash2Qwen4Drafter.draft_blocks", _DummyDrafter.draft_blocks):
      _em2, _acc2, tm2 = m_b1.dflash2_decode_step(
        0, 3, cur_tv=8,
        params={"temperature": 0.7, "top_p": 0.95, "top_k": 16, "rng": np.random.default_rng(8)},
        conf_controller=ctrl_b1,
      )
    self.assertEqual(int(tm2["cur_tv"]), 8)
    self.assertEqual(m_b1.dflash2.copy_calls, [])

    # 3. B=4 mixed batch conf path verifies real B=4 runner, per-slot slice copy, and accurate total_accepted.
    m_b4, runners_b4 = _make_mock_model(batch_size=4)
    m_b4.dflash2._next_margins = [[100] * 7 for _ in range(4)]
    ctrl_b4 = DFlash2ConfidenceController(mode="conf")
    params_b4 = {
      0: {"temperature": 0.0},
      1: {"temperature": 0.7, "top_p": 0.95, "top_k": 16, "rng": np.random.default_rng(1)},
      2: {"temperature": 0.0},
      3: {"temperature": 0.7, "top_p": 0.95, "top_k": 16, "rng": np.random.default_rng(2)},
    }
    with patch("model_qwen4.DFlash2Qwen4Drafter.draft_blocks", _DummyDrafter.draft_blocks):
      _emb, accb, tmb = m_b4.dflash2_decode_batch_step(
        [0, 1, 2, 3], [1, 2, 3, 4], cur_tv=8, params_by_slot=params_b4, conf_controller=ctrl_b4,
      )
    self.assertEqual(int(tmb["cur_tv"]), 4)
    self.assertEqual(m_b4.dflash2.copy_calls, [(4, 7, 3)])
    self.assertEqual(max(b for r in runners_b4 for b, _ in r.seen_calls), 4)
    self.assertEqual(ctrl_b4.stats()["total_accepted"], sum(accb.values()))
    self.assertEqual(ctrl_b4.stats()["tv_hist"], {4: 1})


if __name__ == "__main__":
  unittest.main()
