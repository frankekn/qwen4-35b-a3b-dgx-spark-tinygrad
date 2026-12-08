"""Tests for Hibana-inspired optimizations: Native NVFP4 QSA KV, Device Accept, Radix+O_DIRECT SSD."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import unittest

import numpy as np

from cuda_kernels_qwen4 import (
  build_dflash2_accept_block_src,
  get_kernel_sources,
)
from model_qwen4 import (
  PrefixCheckpoint,
  PrefixCheckpointCache,
  _verify_dflash2_topk_block,
  load_qwen4_packed,
)
from prefix_radix import BLOCK_TOKENS
from quant_sm121 import (
  E2M1_LUT,
  E4M3FN_LUT,
  _quant_e2m1_np,
  _quant_e4m3fn_pos_np,
  dequant_nvfp4,
)


def _scratch_root() -> Path:
  root = Path.home() / ".local" / "state" / "qwen4-eval"
  root.mkdir(parents=True, exist_ok=True)
  return root


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = np.asarray(a, dtype=np.float64).ravel()
  bf = np.asarray(b, dtype=np.float64).ravel()
  na = float(np.linalg.norm(af))
  nb = float(np.linalg.norm(bf))
  if na == 0.0 and nb == 0.0:
    return 1.0
  if na == 0.0 or nb == 0.0:
    return 0.0
  return float(np.dot(af, bf) / (na * nb))


def _nvfp4_kv_ref_quant_dequant(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Block-16 NVFP4 quantization/dequantization matching QSA KV (scale2=1.0)."""
  orig_shape = x_f32.shape
  hd = orig_shape[-1]
  assert hd % 16 == 0
  flat = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1, hd)
  n_rows = flat.shape[0]
  blks = flat.reshape(n_rows, hd // 16, 16)
  b_amax = np.max(np.abs(blks), axis=-1)
  sc_u8 = _quant_e4m3fn_pos_np(b_amax / 6.0)
  sc_f = E4M3FN_LUT[sc_u8].astype(np.float32)
  inv_s = np.where(sc_f > 0.0, 1.0 / np.where(sc_f > 0.0, sc_f, 1.0), 0.0).astype(np.float32)
  q_codes = _quant_e2m1_np(blks * inv_s[..., None]).reshape(n_rows, hd)
  q_u8 = (q_codes[:, 0::2] | (q_codes[:, 1::2] << np.uint8(4))).astype(np.uint8)
  deq = dequant_nvfp4(q_u8, sc_u8, 1.0).astype(np.float32)
  return (
    q_u8.reshape(*orig_shape[:-1], hd // 2),
    sc_u8.reshape(*orig_shape[:-1], hd // 16),
    deq.reshape(*orig_shape),
  )


def _make_fake_ckpt(
  tokens: list[int],
  seed: int,
  *,
  kv_format: str = "fp16",
  with_mtp: bool = False,
  with_dflash2: bool = False,
  with_last_hx: bool = True,
  qsa_layers: tuple[int, ...] = (3, 7),
  gdn_layers: tuple[int, ...] = (0, 1, 2),
  ple_layers: tuple[int, ...] = (1,),
  h_kv: int = 2,
  hd: int = 256,
  idx_hd: int = 128,
) -> PrefixCheckpoint:
  rng = np.random.default_rng(seed)
  pos = len(tokens)
  cr = 4
  n_blks = pos // cr
  tail = pos % cr
  nbytes = 0

  gdn_conv: dict[int, np.ndarray] = {}
  gdn_rec: dict[int, np.ndarray] = {}
  for li in gdn_layers:
    gc = rng.standard_normal((32, 3), dtype=np.float32)
    gr = rng.standard_normal((4, 8, 8), dtype=np.float32)
    gdn_conv[li] = gc
    gdn_rec[li] = gr
    nbytes += gc.nbytes + gr.nbytes

  ple_conv: dict[int, np.ndarray] = {}
  for li in ple_layers:
    pc = rng.standard_normal((3, 16), dtype=np.float32)
    ple_conv[li] = pc
    nbytes += pc.nbytes

  kv_k: dict[int, np.ndarray] = {}
  kv_v: dict[int, np.ndarray] = {}
  kv_ks: dict[int, np.ndarray] | None = {} if kv_format == "nvfp4" else None
  kv_vs: dict[int, np.ndarray] | None = {} if kv_format == "nvfp4" else None
  idx_blk: dict[int, np.ndarray] = {}
  idx_tail: dict[int, np.ndarray] = {}
  for li in qsa_layers:
    if kv_format == "nvfp4":
      ka = rng.integers(0, 256, size=(h_kv, pos, hd // 2), dtype=np.uint8)
      va = rng.integers(0, 256, size=(h_kv, pos, hd // 2), dtype=np.uint8)
      ksa = rng.integers(0, 127, size=(h_kv, pos, hd // 16), dtype=np.uint8)
      vsa = rng.integers(0, 127, size=(h_kv, pos, hd // 16), dtype=np.uint8)
      kv_ks[li] = ksa  # type: ignore[index]
      kv_vs[li] = vsa  # type: ignore[index]
      nbytes += ksa.nbytes + vsa.nbytes
    else:
      ka = rng.standard_normal((h_kv, pos, hd)).astype(np.float16)
      va = rng.standard_normal((h_kv, pos, hd)).astype(np.float16)
    ib = rng.standard_normal((n_blks, idx_hd)).astype(np.float16)
    it = rng.standard_normal((tail, idx_hd)).astype(np.float16)
    kv_k[li] = ka
    kv_v[li] = va
    idx_blk[li] = ib
    idx_tail[li] = it
    nbytes += ka.nbytes + va.nbytes + ib.nbytes + it.nbytes

  mk = mv = mks = mvs = mib = mir = None
  if with_mtp and pos > 1:
    mtp_pos = pos - 1
    mtp_blks = mtp_pos // cr
    mtp_tail = mtp_pos % cr
    if kv_format == "nvfp4":
      mk = rng.integers(0, 256, size=(h_kv, mtp_pos, hd // 2), dtype=np.uint8)
      mv = rng.integers(0, 256, size=(h_kv, mtp_pos, hd // 2), dtype=np.uint8)
      mks = rng.integers(0, 127, size=(h_kv, mtp_pos, hd // 16), dtype=np.uint8)
      mvs = rng.integers(0, 127, size=(h_kv, mtp_pos, hd // 16), dtype=np.uint8)
      nbytes += mks.nbytes + mvs.nbytes
    else:
      mk = rng.standard_normal((h_kv, mtp_pos, hd)).astype(np.float16)
      mv = rng.standard_normal((h_kv, mtp_pos, hd)).astype(np.float16)
    mib = rng.standard_normal((mtp_blks, idx_hd)).astype(np.float16)
    mir = rng.standard_normal((mtp_tail, idx_hd)).astype(np.float16)
    nbytes += mk.nbytes + mv.nbytes + mib.nbytes + mir.nbytes

  df2_ring = None
  df2_from = 0
  df2_end = 0
  if with_dflash2:
    df2_ring = rng.integers(0, 65536, size=(2, min(pos, 64), 32), dtype=np.uint16)
    df2_end = pos
    nbytes += df2_ring.nbytes

  lhx = rng.standard_normal((4, 32), dtype=np.float32) if with_last_hx else None
  if lhx is not None:
    nbytes += lhx.nbytes

  return PrefixCheckpoint(
    tokens=tuple(tokens),
    gdn_conv=gdn_conv,
    gdn_rec=gdn_rec,
    ple_conv=ple_conv,
    kv_k=kv_k,
    kv_v=kv_v,
    idx_k_blk=idx_blk,
    idx_k_ring_tail=idx_tail,
    mtp_kv_k=mk,
    mtp_kv_v=mv,
    mtp_idx_k_blk=mib,
    mtp_idx_k_ring_tail=mir,
    dflash2_ring_u16=df2_ring,
    dflash2_ring_from=df2_from,
    dflash2_ring_end=df2_end,
    last_hyper_x=lhx,
    nbytes=nbytes,
    kv_format=kv_format,
    kv_k_scales=kv_ks,
    kv_v_scales=kv_vs,
    mtp_kv_k_scales=mks,
    mtp_kv_v_scales=mvs,
  )


def _assert_ckpt_equal(a: PrefixCheckpoint, b: PrefixCheckpoint) -> None:
  assert a.tokens == b.tokens
  assert a.kv_format == b.kv_format
  assert a.nbytes == b.nbytes
  assert a.has_mtp == b.has_mtp
  assert a.has_dflash2 == b.has_dflash2
  for li in a.gdn_conv:
    assert np.array_equal(a.gdn_conv[li], b.gdn_conv[li])
    assert np.array_equal(a.gdn_rec[li], b.gdn_rec[li])
  for li in a.ple_conv:
    assert np.array_equal(a.ple_conv[li], b.ple_conv[li])
  for li in a.kv_k:
    assert np.array_equal(a.kv_k[li], b.kv_k[li])
    assert np.array_equal(a.kv_v[li], b.kv_v[li])
    assert np.array_equal(a.idx_k_blk[li], b.idx_k_blk[li])
    assert np.array_equal(a.idx_k_ring_tail[li], b.idx_k_ring_tail[li])
  if a.kv_format == "nvfp4":
    assert a.kv_k_scales is not None and b.kv_k_scales is not None
    assert a.kv_v_scales is not None and b.kv_v_scales is not None
    for li in a.kv_k_scales:
      assert np.array_equal(a.kv_k_scales[li], b.kv_k_scales[li])
      assert np.array_equal(a.kv_v_scales[li], b.kv_v_scales[li])
  if a.has_mtp:
    assert b.has_mtp and a.mtp_kv_k is not None and b.mtp_kv_k is not None
    assert np.array_equal(a.mtp_kv_k, b.mtp_kv_k)
    assert np.array_equal(a.mtp_kv_v, b.mtp_kv_v)
    assert np.array_equal(a.mtp_idx_k_blk, b.mtp_idx_k_blk)  # type: ignore[arg-type]
    assert np.array_equal(a.mtp_idx_k_ring_tail, b.mtp_idx_k_ring_tail)  # type: ignore[arg-type]
    if a.kv_format == "nvfp4":
      assert np.array_equal(a.mtp_kv_k_scales, b.mtp_kv_k_scales)  # type: ignore[arg-type]
      assert np.array_equal(a.mtp_kv_v_scales, b.mtp_kv_v_scales)  # type: ignore[arg-type]
  if a.dflash2_ring_u16 is not None:
    assert b.dflash2_ring_u16 is not None
    assert np.array_equal(a.dflash2_ring_u16, b.dflash2_ring_u16)
    assert a.dflash2_ring_from == b.dflash2_ring_from and a.dflash2_ring_end == b.dflash2_ring_end
  if a.last_hyper_x is not None:
    assert b.last_hyper_x is not None
    assert np.array_equal(a.last_hyper_x, b.last_hyper_x)


def test_nvfp4_kv_reference_math() -> None:
  rng = np.random.default_rng(2026)
  hd = 256
  x = rng.standard_normal((2, 32, hd), dtype=np.float32) * 3.5
  # Zero blocks row
  x[0, 5, :] = 0.0
  # Extreme magnitude saturation test
  x[1, 10, :16] = np.linspace(-5000.0, 5000.0, 16, dtype=np.float32)

  q_u8, sc_u8, deq = _nvfp4_kv_ref_quant_dequant(x)
  assert q_u8.shape == (2, 32, hd // 2) and q_u8.dtype == np.uint8
  assert sc_u8.shape == (2, 32, hd // 16) and sc_u8.dtype == np.uint8
  assert int(sc_u8.max()) <= 0x7E
  assert np.all(sc_u8[0, 5, :] == 0)
  assert np.all(deq[0, 5, :] == 0.0)
  assert sc_u8[1, 10, 0] == 0x7E
  assert float(np.max(np.abs(deq[1, 10, :16]))) <= 448.0 * 6.0 + 1e-3

  normal_cos = _cos_sim(x[0, :4, :], deq[0, :4, :])
  assert normal_cos >= 0.985, f"NVFP4 KV cosine too low: {normal_cos}"

  fp16_bytes_per_tok = hd * 2
  nvfp4_bytes_per_tok = hd // 2 + hd // 16
  ratio = fp16_bytes_per_tok / nvfp4_bytes_per_tok
  assert abs(ratio - (512.0 / 144.0)) < 1e-6 and ratio >= 3.55
  print(f"[CPU] test_nvfp4_kv_reference_math PASS (cos={normal_cos:.5f}, ratio={ratio:.3f}x)")


def test_ptxas_sm121a_zero_spills() -> None:
  nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
  assert Path(nvcc).exists(), f"nvcc not found at {nvcc}"
  sources = get_kernel_sources()
  targets = [
    "qsa_prep_nvfp4_bm_t4",
    "qsa_fd_s1_nvfp4_bm_t4",
    "qsa_fp_gqa_tc_nvfp4_1m",
    "qsa_fa_nvfp4_bm_t4",
    "df2_accept_block_t4_k64",
    "df2_accept_block_t8_k64",
    "df2_attntc_p_16q2kv_b4_c24",
    "df2_attntc_p_16q2kv_b8_c12",
    "router_topk_xbf16_256_2048",
    "bf16x_hc_down_inj_m32_ks_s1_bf16",
    "bf16x_hc_up_mix_m32_bf16",
  ]
  scratch = _scratch_root() / f"ptxas_v6_{os.getpid()}"
  scratch.mkdir(parents=True, exist_ok=True)
  spill_re = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
  reg_re = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?")
  smem_re = re.compile(r"(\d+)\s+bytes smem")
  try:
    for kname in targets:
      assert kname in sources, f"Missing kernel {kname} in get_kernel_sources()"
      cu_path = scratch / f"{kname}.cu"
      cubin_path = scratch / f"{kname}.cubin"
      cu_path.write_text(sources[kname], encoding="utf-8")
      proc = subprocess.run(
        [nvcc, "-cubin", "-arch=sm_121a", "--ptxas-options=-v", str(cu_path), "-o", str(cubin_path)],
        capture_output=True, text=True, check=False,
      )
      assert proc.returncode == 0, f"{kname} nvcc failed:\n{proc.stderr}\n{proc.stdout}"
      out = proc.stderr + "\n" + proc.stdout
      sm = spill_re.search(out)
      st, ld = (int(sm.group(1)), int(sm.group(2))) if sm else (0, 0)
      rm = reg_re.search(out)
      regs = int(rm.group(1)) if rm else -1
      mm = smem_re.search(out)
      smem = int(mm.group(1)) if mm else 0
      assert st == 0 and ld == 0, f"{kname} spilled on sm_121a: {st}B/{ld}B\n{out}"
      print(f"  [PTXAS] {kname}: regs={regs}, smem={smem}B, spills={st}B/{ld}B")
  finally:
    shutil.rmtree(scratch, ignore_errors=True)
  print(f"[CPU] test_ptxas_sm121a_zero_spills PASS ({len(targets)}/{len(targets)} 0B/0B)")


def test_radix_prefix_dedup_split_and_eviction() -> None:
  shared_520 = [1000 + i for i in range(520)]
  toks_a = shared_520 + [2000 + i for i in range(80)]   # 600 toks = 2 full 256-blocks + 88 tail
  toks_b = shared_520 + [3000 + i for i in range(100)]  # 620 toks = shares same 2 full 256-blocks
  toks_c = [9000 + i for i in range(300)]

  cache = PrefixCheckpointCache(max_checkpoints=4, max_bytes=256 * 1024 * 1024)
  try:
    ca = _make_fake_ckpt(toks_a, seed=11, kv_format="nvfp4", with_mtp=True, with_dflash2=True)
    cb = _make_fake_ckpt(toks_b, seed=22, kv_format="nvfp4", with_mtp=True, with_dflash2=True)
    # Force shared chunks of cb to differ only in tail in this test; in reality shared KV prefix matches ca
    for li in cb.kv_k:
      cb.kv_k[li][:, : 2 * BLOCK_TOKENS, :] = ca.kv_k[li][:, : 2 * BLOCK_TOKENS, :]
      cb.kv_v[li][:, : 2 * BLOCK_TOKENS, :] = ca.kv_v[li][:, : 2 * BLOCK_TOKENS, :]
      assert cb.kv_k_scales is not None and ca.kv_k_scales is not None
      assert cb.kv_v_scales is not None and ca.kv_v_scales is not None
      cb.kv_k_scales[li][:, : 2 * BLOCK_TOKENS, :] = ca.kv_k_scales[li][:, : 2 * BLOCK_TOKENS, :]
      cb.kv_v_scales[li][:, : 2 * BLOCK_TOKENS, :] = ca.kv_v_scales[li][:, : 2 * BLOCK_TOKENS, :]
      cb.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :] = ca.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :]
    assert ca.mtp_kv_k is not None and cb.mtp_kv_k is not None
    assert ca.mtp_kv_v is not None and cb.mtp_kv_v is not None
    assert ca.mtp_idx_k_blk is not None and cb.mtp_idx_k_blk is not None
    cb.mtp_kv_k[:, : 2 * BLOCK_TOKENS, :] = ca.mtp_kv_k[:, : 2 * BLOCK_TOKENS, :]
    cb.mtp_kv_v[:, : 2 * BLOCK_TOKENS, :] = ca.mtp_kv_v[:, : 2 * BLOCK_TOKENS, :]
    assert ca.mtp_kv_k_scales is not None and cb.mtp_kv_k_scales is not None
    assert ca.mtp_kv_v_scales is not None and cb.mtp_kv_v_scales is not None
    cb.mtp_kv_k_scales[:, : 2 * BLOCK_TOKENS, :] = ca.mtp_kv_k_scales[:, : 2 * BLOCK_TOKENS, :]
    cb.mtp_kv_v_scales[:, : 2 * BLOCK_TOKENS, :] = ca.mtp_kv_v_scales[:, : 2 * BLOCK_TOKENS, :]
    cb.mtp_idx_k_blk[: (2 * BLOCK_TOKENS) // 4, :] = ca.mtp_idx_k_blk[: (2 * BLOCK_TOKENS) // 4, :]

    cache.put(ca)
    cache.put(cb)
    st = cache.stats()
    assert st["entries"] == 2
    assert st["kv_blocks_total"] == 2, f"Expected 2 deduplicated chunks, got {st['kv_blocks_total']}"
    assert cache.dedup_saved_bytes > 0

    ma = cache.match(toks_a + [777], min_prefix=64, require_mtp=True, require_dflash2=True)
    assert ma is not None
    _assert_ckpt_equal(ca, ma)
    mb = cache.match(toks_b, min_prefix=64, allow_exact=True)
    assert mb is not None
    _assert_ckpt_equal(cb, mb)
    assert cache.match(toks_b, min_prefix=64, allow_exact=False) is None
    assert cache.match(toks_b[:400], min_prefix=64) is None

    # Test FP16 checkpoint exact round-trip + Fix 1A/1B eviction and overwrite with shared chunks
    cache_small = PrefixCheckpointCache(max_checkpoints=2, max_bytes=256 * 1024 * 1024)
    p1 = _make_fake_ckpt(toks_a, seed=31, kv_format="fp16", with_dflash2=True)
    p2 = _make_fake_ckpt(toks_b, seed=32, kv_format="fp16", with_dflash2=True)
    for li in p2.kv_k:
      p2.kv_k[li][:, : 2 * BLOCK_TOKENS, :] = p1.kv_k[li][:, : 2 * BLOCK_TOKENS, :]
      p2.kv_v[li][:, : 2 * BLOCK_TOKENS, :] = p1.kv_v[li][:, : 2 * BLOCK_TOKENS, :]
      p2.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :] = p1.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :]

    toks_b2 = shared_520 + [4000 + i for i in range(90)]
    p3 = _make_fake_ckpt(toks_b2, seed=33, kv_format="fp16", with_dflash2=True)
    for li in p3.kv_k:
      p3.kv_k[li][:, : 2 * BLOCK_TOKENS, :] = p1.kv_k[li][:, : 2 * BLOCK_TOKENS, :]
      p3.kv_v[li][:, : 2 * BLOCK_TOKENS, :] = p1.kv_v[li][:, : 2 * BLOCK_TOKENS, :]
      p3.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :] = p1.idx_k_blk[li][: (2 * BLOCK_TOKENS) // 4, :]

    cache_small.put(p1)
    assert len(cache_small) == 1
    cache_small.put(p2)
    assert len(cache_small) == 2
    # Adding p3 evicts p1 cleanly without deleting shared chunks needed by p2/p3 (Fix 1A & Fix 1B)
    cache_small.put(p3)
    assert len(cache_small) == 2, f"Expected max_checkpoints=2 bound, got {len(cache_small)}"
    assert cache_small.match(toks_a, min_prefix=64) is None
    m_p2 = cache_small.match(toks_b, min_prefix=64)
    assert m_p2 is not None
    _assert_ckpt_equal(p2, m_p2)
    # Overwrite existing p2 sharing the 2 chunks, must preserve ref_count and data (Fix 1B)
    cache_small.put(p2)
    assert len(cache_small) == 2
    m_p2_again = cache_small.match(toks_b + [1], min_prefix=64)
    assert m_p2_again is not None
    _assert_ckpt_equal(p2, m_p2_again)
    m_p3 = cache_small.match(toks_b2 + [1], min_prefix=64)
    assert m_p3 is not None
    _assert_ckpt_equal(p3, m_p3)
    p_unrelated = _make_fake_ckpt(toks_c, seed=34, kv_format="fp16")
    cache_small.put(p_unrelated)
    assert len(cache_small) == 2
    assert cache_small.match(toks_c + [1], min_prefix=64) is not None
  finally:
    cache.close()
  cache_default = PrefixCheckpointCache()
  try:
    assert cache_default.max_checkpoints == 48, f"Expected default max_checkpoints=48, got {cache_default.max_checkpoints}"
  finally:
    cache_default.close()
  print("[CPU] test_radix_prefix_dedup_split_and_eviction PASS")


def test_radix_split_checkpoint_discovery() -> None:
  cache_def = PrefixCheckpointCache()
  try:
    assert cache_def.max_checkpoints == 48, f"Expected default max_checkpoints=48, got {cache_def.max_checkpoints}"
  finally:
    cache_def.close()

  shared_1024 = [100 + (i % 700) for i in range(1024)]
  shared_1536 = shared_1024 + [800 + (i % 400) for i in range(512)]
  toks_ab = shared_1024 + [2000 + i for i in range(300)]
  toks_ac = shared_1024 + [3000 + i for i in range(300)]
  toks_ad = shared_1024 + [4000 + i for i in range(300)]
  toks_unrel = [9000 + i for i in range(1300)]

  cache = PrefixCheckpointCache(max_checkpoints=8, max_bytes=256 * 1024 * 1024)
  try:
    # 1. Unique non-overlapping prompt never triggers split capture
    c_ab = _make_fake_ckpt(toks_ab, seed=101, kv_format="fp16", with_dflash2=True)
    cache.put(c_ab)
    assert cache.find_split_target(toks_unrel, min_prefix=256, min_gain=256) is None

    # 2. Shared 1024 prefix via radix tree triggers split at exact divergence 1024
    sp = cache.find_split_target(toks_ac, min_prefix=256, min_gain=256, require_dflash2=True)
    assert sp == 1024, f"Expected split=1024, got {sp}"

    # 3. Once split snapshot lacking dflash2 is stored, require_dflash2=True upgrades it
    c_split_nodf = _make_fake_ckpt(shared_1024, seed=102, kv_format="fp16", with_dflash2=False)
    cache.put(c_split_nodf, is_split=True)
    assert cache.split_checkpoints_captured == 1
    assert cache.find_split_target(toks_ad, min_prefix=256, min_gain=256, require_dflash2=False) is None
    assert cache.find_split_target(toks_ad, min_prefix=256, min_gain=256, require_dflash2=True) == 1024

    # 4. Compatible dflash2 split suppresses redundant recapture and serves exact 1024 match
    c_split_df = _make_fake_ckpt(shared_1024, seed=103, kv_format="fp16", with_dflash2=True)
    cache.put(c_split_df, is_split=True)
    assert cache.split_checkpoints_captured == 2
    assert cache.find_split_target(toks_ad, min_prefix=256, min_gain=256, require_dflash2=True) is None
    m_hit = cache.match(toks_ad, min_prefix=64, require_dflash2=True)
    assert m_hit is not None and len(m_hit.tokens) == 1024

    # 5. Nested split from matched_len=1024 with >=256 extra shared tokens -> 1536
    toks_1536_b = shared_1536 + [5000 + i for i in range(300)]
    toks_1536_c = shared_1536 + [6000 + i for i in range(300)]
    cache.put(_make_fake_ckpt(toks_1536_b, seed=104, kv_format="fp16", with_dflash2=True))
    sp_nested = cache.find_split_target(
      toks_1536_c, min_prefix=256, matched_len=1024, min_gain=256, require_dflash2=True,
    )
    assert sp_nested == 1536, f"Expected nested split=1536, got {sp_nested}"

    # 6. Concurrent burst via record_prompt() detects shared prefix before first request finishes put()
    #    and snaps down to 64-token alignment (900 -> 896) while coalescing 910 onto the same 896 snapshot.
    burst_p = [7000 + (i % 500) for i in range(900)]
    cache.record_prompt(burst_p + [111 + i for i in range(300)])
    sp_burst = cache.find_split_target(burst_p + [222 + i for i in range(300)], min_prefix=256, min_gain=256)
    assert sp_burst == 896, f"Expected 64-aligned burst split=896, got {sp_burst}"
    cache.put(_make_fake_ckpt(burst_p[:896], seed=105, kv_format="fp16"), is_split=True)
    sp_coal = cache.find_split_target(burst_p + [9100 + i for i in range(300)], min_prefix=256, min_gain=256)
    assert sp_coal is None, f"Expected nearby divergence to coalesce onto 896 snapshot, got {sp_coal}"
  finally:
    cache.close()
  print("[CPU] test_radix_split_checkpoint_discovery PASS")


def test_ssd_tier_odirect_crc_and_mincore() -> None:
  ssd_dir = _scratch_root() / f"test-ssd-{os.getpid()}"
  cache = PrefixCheckpointCache(
    max_checkpoints=8,
    max_bytes=128 * 1024,  # tiny RAM budget to force SSD spill
    ssd_dir=ssd_dir,
    ssd_max_bytes=128 * 1024 * 1024,
  )
  try:
    assert cache.ssd_store is not None and cache.ssd_store.enabled
    toks_fp16 = [5000 + i for i in range(600)]
    toks_nv = [6000 + i for i in range(610)]
    c_fp16 = _make_fake_ckpt(toks_fp16, seed=41, kv_format="fp16", with_mtp=True, with_dflash2=True)
    c_nv = _make_fake_ckpt(toks_nv, seed=42, kv_format="nvfp4", with_mtp=True, with_dflash2=True)

    cache.put(c_fp16)
    cache.put(c_nv)
    spilled = cache.spill_lru_to_ssd()
    assert spilled >= 0
    cache.ssd_store.flush()
    assert cache.total_bytes == 0, f"Expected all spilled from RAM, got {cache.total_bytes}"
    st = cache.stats()
    assert st["ssd_entries"] >= 2 and st["ssd_used_mb"] > 0.0

    mc_before = cache.ssd_store.resident_page_count()
    assert mc_before == 0, f"O_DIRECT write left {mc_before} resident page-cache pages!"

    m1 = cache.match(toks_fp16 + [99], min_prefix=64, require_mtp=True, require_dflash2=True)
    assert m1 is not None
    _assert_ckpt_equal(c_fp16, m1)

    m2 = cache.match(toks_nv + [99], min_prefix=64, require_mtp=True, require_dflash2=True)
    assert m2 is not None
    _assert_ckpt_equal(c_nv, m2)

    mc_after = cache.ssd_store.resident_page_count()
    assert mc_after == 0, f"O_DIRECT read left {mc_after} resident page-cache pages!"
    assert cache.stats()["ssd_hits"] >= 2

    # Corrupt one SSD snap file and verify clean CRC32 rejection without exception
    snap_files = [p for p in cache.ssd_store.list_paths() if p.name.endswith(".snap")]
    assert len(snap_files) >= 1
    target_snap = snap_files[0]
    raw_orig = bytearray(target_snap.read_bytes())
    raw_orig[4096] ^= 0x55
    target_snap.write_bytes(bytes(raw_orig))
    # Trigger SSD check across both keys; corrupted one must cleanly miss
    res_fp16 = cache.match(toks_fp16 + [99], min_prefix=64)
    res_nv = cache.match(toks_nv + [99], min_prefix=64)
    assert (res_fp16 is None) or (res_nv is None)
    assert cache.ssd_store.crc_errors >= 1
  finally:
    cache.close()
    shutil.rmtree(ssd_dir, ignore_errors=True)

  # Test strict SSD budget LRU eviction
  ssd_dir_ev = _scratch_root() / f"test-ssd-evict-{os.getpid()}"
  try:
    toks1 = [7000 + i for i in range(600)]
    toks2 = [8000 + i for i in range(600)]
    c1 = _make_fake_ckpt(toks1, seed=51, kv_format="nvfp4")
    c2 = _make_fake_ckpt(toks2, seed=52, kv_format="nvfp4")
    # Budget allows ~1 checkpoint + its 2 chunks (< 1.5x single ckpt size)
    cache_ev = PrefixCheckpointCache(
      max_checkpoints=8,
      max_bytes=64 * 1024,
      ssd_dir=ssd_dir_ev,
      ssd_max_bytes=int(c1.nbytes * 1.45),
    )
    try:
      cache_ev.put(c1)
      cache_ev.spill_lru_to_ssd()
      cache_ev.put(c2)
      cache_ev.spill_lru_to_ssd()
      assert cache_ev.ssd_store is not None
      cache_ev.ssd_store.flush()
      assert cache_ev.ssd_store.evictions >= 1
      assert cache_ev.ssd_store.used_bytes <= cache_ev.ssd_store.max_bytes
    finally:
      cache_ev.close()
  finally:
    shutil.rmtree(ssd_dir_ev, ignore_errors=True)
  print("[CPU] test_ssd_tier_odirect_crc_and_mincore PASS (mincore=0, CRC32 & LRU ok)")


def _fp64_qsa_ref_step(
  q: np.ndarray,
  gate: np.ndarray,
  k_cache: np.ndarray,
  v_cache: np.ndarray,
  sel_blocks: np.ndarray,
  sel_meta: np.ndarray,
  end_pos: int,
  cr: int,
) -> np.ndarray:
  """FP64 reference for single-slot/batch QSA attention given dequantized K/V [H_KV, CTX, HD]."""
  # q: [T, H_Q, HD], gate: [T, H_Q*HD]
  T, H_Q, HD = q.shape
  H_KV = k_cache.shape[0]
  GQA = H_Q // H_KV
  out = np.zeros((T, H_Q * HD), dtype=np.float32)
  inv_sqrt = 1.0 / math.sqrt(float(HD))
  for t in range(T):
    ep = end_pos if T == 1 else (end_pos - (T - 1 - t))
    n_sel = int(sel_meta[t, 0])
    tail_start = int(sel_meta[t, 1])
    if n_sel < 0:
      pos_list = np.arange(ep, dtype=np.int64)
    else:
      blks = sel_blocks[t, :n_sel]
      blk_pos = (blks[:, None] * cr + np.arange(cr, dtype=np.int64)[None, :]).reshape(-1)
      tail_pos = np.arange(tail_start, ep, dtype=np.int64)
      pos_list = np.concatenate([blk_pos, tail_pos]) if tail_pos.size else blk_pos
    for hq in range(H_Q):
      hkv = hq // GQA
      qv = q[t, hq].astype(np.float64) * inv_sqrt
      kk = k_cache[hkv, pos_list].astype(np.float64)
      vv = v_cache[hkv, pos_list].astype(np.float64)
      scores = kk @ qv
      scores -= np.max(scores)
      w = np.exp(scores)
      w /= np.sum(w)
      ctx = w @ vv
      gv = gate[t, hq * HD : (hq + 1) * HD].astype(np.float64)
      sig = 1.0 / (1.0 + np.exp(-gv))
      out[t, hq * HD : (hq + 1) * HD] = (ctx * sig).astype(np.float32)
  return out


def test_gpu_nvfp4_kv_exact_roundtrip() -> None:
  from tinygrad import Device, Tensor, dtypes
  from cuda_kernels_qwen4 import (
    cuda_qsa_flash_attn,
    cuda_qsa_prep_and_cache_update_fused,
    cuda_qsa_prep_and_cache_update_fused_nvfp4,
  )

  dev = "CUDA"
  rng = np.random.default_rng(777)

  # Case A: HD=256 testing (1) TC prefill T=8 use_slot_id=True, (2) split-K decode T=1 per_slot_pos=True B=2,
  #         (3) batch_meta=True B=2 T=4
  H_Q, H_KV, HD, ROPE_DIM = 16, 2, 256, 64
  IDX_H, IDX_HD = 4, 128
  MAX_CTX, RING_SIZE, CR, TOPK = 128, 32, 4, 16
  QG_DIM = H_Q * 2 * HD
  KV_DIM = H_KV * HD
  IDX_DIM = (IDX_H + 1) * IDX_HD
  TOTAL_DIM = QG_DIM + 2 * KV_DIM + IDX_DIM

  qn = Tensor(rng.uniform(0.5, 1.5, (HD,)).astype(np.float32), device=dev).realize()
  kn = Tensor(rng.uniform(0.5, 1.5, (HD,)).astype(np.float32), device=dev).realize()
  iqn = Tensor(rng.uniform(0.5, 1.5, (IDX_HD,)).astype(np.float32), device=dev).realize()
  angles = rng.standard_normal((MAX_CTX, ROPE_DIM), dtype=np.float32)
  rcos = Tensor(np.cos(angles).astype(np.float32), device=dev).realize()
  rsin = Tensor(np.sin(angles).astype(np.float32), device=dev).realize()

  # Subtest 1: Prefill T=8 with use_slot_id=True -> exercises TC prefill NVFP4
  T_pf = 8
  B_slots = 2
  fused_np = rng.standard_normal((1, T_pf, TOTAL_DIM), dtype=np.float32) * 1.5
  fused_t = Tensor(fused_np, device=dev).realize()

  k_fp16 = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD, dtype=dtypes.float16, device=dev).realize()
  v_fp16 = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD, dtype=dtypes.float16, device=dev).realize()
  ring_fp16 = Tensor.zeros(B_slots, RING_SIZE, IDX_HD, dtype=dtypes.float16, device=dev).realize()
  k_nv = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD // 2, dtype=dtypes.uint8, device=dev).realize()
  v_nv = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD // 2, dtype=dtypes.uint8, device=dev).realize()
  ks_nv = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD // 16, dtype=dtypes.uint8, device=dev).realize()
  vs_nv = Tensor.zeros(B_slots, H_KV, MAX_CTX, HD // 16, dtype=dtypes.uint8, device=dev).realize()
  ring_nv = Tensor.zeros(B_slots, RING_SIZE, IDX_HD, dtype=dtypes.float16, device=dev).realize()

  pos_pf = Tensor(np.array([0, T_pf, 1], dtype=np.int32), device=dev).realize()  # start=0, T=8, slot=1
  q1, g1, iq1, k1a, v1a, r1a = cuda_qsa_prep_and_cache_update_fused(
    fused_t, qn, kn, iqn, rcos, rsin, k_fp16, v_fp16, ring_fp16, pos_pf,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    use_slot_id=True,
  )
  q2, g2, iq2, k2a, v2a, r2a, ks2a, vs2a = cuda_qsa_prep_and_cache_update_fused_nvfp4(
    fused_t, qn, kn, iqn, rcos, rsin, k_nv, v_nv, ring_nv, ks_nv, vs_nv, pos_pf,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    use_slot_id=True,
  )
  Tensor.realize(q1, g1, iq1, k1a, v1a, r1a, q2, g2, iq2, k2a, v2a, r2a, ks2a, vs2a)
  Device[dev].synchronize()
  assert np.allclose(q1.numpy(), q2.numpy(), atol=1e-5)
  assert np.allclose(g1.numpy(), g2.numpy(), atol=1e-5)
  assert np.allclose(r1a.numpy(), r2a.numpy(), atol=1e-5)

  k_deq_gpu = dequant_nvfp4(k2a.numpy()[1, :, :T_pf, :], ks2a.numpy()[1, :, :T_pf, :], 1.0)
  v_deq_gpu = dequant_nvfp4(v2a.numpy()[1, :, :T_pf, :], vs2a.numpy()[1, :, :T_pf, :], 1.0)
  assert _cos_sim(k1a.numpy()[1, :, :T_pf, :], k_deq_gpu) > 0.985
  assert _cos_sim(v1a.numpy()[1, :, :T_pf, :], v_deq_gpu) > 0.985

  sel_blk_pf = Tensor(np.zeros((T_pf, TOPK), dtype=np.int32), device=dev).realize()
  sel_meta_pf_np = np.array([[-1, 0]] * T_pf, dtype=np.int32)
  sel_meta_pf = Tensor(sel_meta_pf_np, device=dev).realize()
  attn_pf_nv = cuda_qsa_flash_attn(
    q2, g2, k2a, v2a, sel_blk_pf, sel_meta_pf, pos_pf,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, compress_ratio=CR, block_topk=TOPK,
    use_slot_id=True, kv_k_scales=ks2a, kv_v_scales=vs2a,
  )
  attn_pf_nv.realize()
  Device[dev].synchronize()
  k_full_deq = np.zeros((H_KV, MAX_CTX, HD), dtype=np.float32)
  v_full_deq = np.zeros((H_KV, MAX_CTX, HD), dtype=np.float32)
  k_full_deq[:, :T_pf, :] = k_deq_gpu
  v_full_deq[:, :T_pf, :] = v_deq_gpu
  ref_pf = _fp64_qsa_ref_step(
    q2.numpy()[0], g2.numpy()[0], k_full_deq, v_full_deq,
    np.zeros((T_pf, TOPK), dtype=np.int32), sel_meta_pf_np, end_pos=T_pf, cr=CR,
  )
  err_pf = float(np.max(np.abs(attn_pf_nv.numpy()[0] - ref_pf)))
  assert err_pf < 2e-2, f"TC Prefill NVFP4 attention err={err_pf}"

  # Subtest 2: Split-K decode T=1 per_slot_pos=True across B=2 slots
  dec_np = rng.standard_normal((B_slots, 1, TOTAL_DIM), dtype=np.float32)
  dec_t = Tensor(dec_np, device=dev).realize()
  pos_psp = Tensor(np.array([8, 8], dtype=np.int32), device=dev).realize()
  # Populate slot 0 positions 0..8 first by prep on slot 0 too
  fused_s0 = Tensor(rng.standard_normal((1, T_pf, TOTAL_DIM), dtype=np.float32), device=dev).realize()
  pos_pf0 = Tensor(np.array([0, T_pf, 0], dtype=np.int32), device=dev).realize()
  _, _, _, k2a, v2a, r2a, ks2a, vs2a = cuda_qsa_prep_and_cache_update_fused_nvfp4(
    fused_s0, qn, kn, iqn, rcos, rsin, k2a, v2a, r2a, ks2a, vs2a, pos_pf0,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    use_slot_id=True,
  )
  Tensor.realize(k2a, v2a, r2a, ks2a, vs2a)

  qd, gd, _, k2a, v2a, r2a, ks2a, vs2a = cuda_qsa_prep_and_cache_update_fused_nvfp4(
    dec_t, qn, kn, iqn, rcos, rsin, k2a, v2a, r2a, ks2a, vs2a, pos_psp,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    per_slot_pos=True,
  )
  sel_blk_d = Tensor(np.zeros((B_slots, TOPK), dtype=np.int32), device=dev).realize()
  sel_meta_d = Tensor(np.array([[1, 4], [-1, 0]], dtype=np.int32), device=dev).realize()
  attn_dec_nv = cuda_qsa_flash_attn(
    qd, gd, k2a, v2a, sel_blk_d, sel_meta_d, pos_psp,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, compress_ratio=CR, block_topk=TOPK,
    per_slot_pos=True, kv_k_scales=ks2a, kv_v_scales=vs2a,
  )
  Tensor.realize(attn_dec_nv, k2a, v2a, ks2a, vs2a)
  Device[dev].synchronize()
  k_all_deq = dequant_nvfp4(k2a.numpy()[:, :, :9, :], ks2a.numpy()[:, :, :9, :], 1.0)
  v_all_deq = dequant_nvfp4(v2a.numpy()[:, :, :9, :], vs2a.numpy()[:, :, :9, :], 1.0)
  for s in range(B_slots):
    ref_d = _fp64_qsa_ref_step(
      qd.numpy()[s], gd.numpy()[s], k_all_deq[s], v_all_deq[s],
      np.array([[0] + [0] * (TOPK - 1)], dtype=np.int32),
      sel_meta_d.numpy()[s : s + 1], end_pos=9, cr=CR,
    )
    err_d = float(np.max(np.abs(attn_dec_nv.numpy()[s] - ref_d)))
    assert err_d < 5e-3, f"Decode S1 NVFP4 slot {s} err={err_d}"

  # Subtest 3: batch_meta=True verify (B=2, T=4) -> exercises S1 NVFP4 batch_meta
  T_bm = 4
  bm_np = rng.standard_normal((B_slots, T_bm, TOTAL_DIM), dtype=np.float32)
  bm_t = Tensor(bm_np, device=dev).realize()
  # [start_pos, n_valid, slot_id, extra]
  bm_meta_t = Tensor(np.array([[9, T_bm, 0, T_bm], [9, T_bm, 1, T_bm]], dtype=np.int32), device=dev).realize()
  qb, gb, _, k2a, v2a, r2a, ks2a, vs2a = cuda_qsa_prep_and_cache_update_fused_nvfp4(
    bm_t, qn, kn, iqn, rcos, rsin, k2a, v2a, r2a, ks2a, vs2a, bm_meta_t,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    batch_meta=True,
  )
  sel_blk_bm = Tensor(np.zeros((B_slots * T_bm, TOPK), dtype=np.int32), device=dev).realize()
  sel_meta_bm = Tensor(np.array([[-1, 0]] * (B_slots * T_bm), dtype=np.int32), device=dev).realize()
  attn_bm = cuda_qsa_flash_attn(
    qb, gb, k2a, v2a, sel_blk_bm, sel_meta_bm, bm_meta_t,
    h_q=H_Q, h_kv=H_KV, head_dim=HD, compress_ratio=CR, block_topk=TOPK,
    batch_meta=True, kv_k_scales=ks2a, kv_v_scales=vs2a,
  )
  Tensor.realize(attn_bm, k2a, v2a, ks2a, vs2a)
  Device[dev].synchronize()
  k_bm_deq = dequant_nvfp4(k2a.numpy()[:, :, : 9 + T_bm, :], ks2a.numpy()[:, :, : 9 + T_bm, :], 1.0)
  v_bm_deq = dequant_nvfp4(v2a.numpy()[:, :, : 9 + T_bm, :], vs2a.numpy()[:, :, : 9 + T_bm, :], 1.0)
  for s in range(B_slots):
    ref_bm = _fp64_qsa_ref_step(
      qb.numpy()[s], gb.numpy()[s], k_bm_deq[s], v_bm_deq[s],
      np.zeros((T_bm, TOPK), dtype=np.int32), sel_meta_bm.numpy()[s * T_bm : (s + 1) * T_bm],
      end_pos=9 + T_bm, cr=CR,
    )
    err_bm = float(np.max(np.abs(attn_bm.numpy()[s] - ref_bm)))
    assert err_bm < 5e-3, f"Batch-meta NVFP4 slot {s} err={err_bm}"

  # Subtest 4: Fallback kernel (_QSA_FLASH_ATTN_NVFP4_TMPL) with HD=128
  HD_fb = 128
  TOTAL_FB = H_Q * 2 * HD_fb + 2 * H_KV * HD_fb + IDX_DIM
  qn_f = Tensor(rng.uniform(0.5, 1.5, (HD_fb,)).astype(np.float32), device=dev).realize()
  kn_f = Tensor(rng.uniform(0.5, 1.5, (HD_fb,)).astype(np.float32), device=dev).realize()
  fb_t = Tensor(rng.standard_normal((1, 6, TOTAL_FB), dtype=np.float32), device=dev).realize()
  k_fb = Tensor.zeros(1, H_KV, MAX_CTX, HD_fb // 2, dtype=dtypes.uint8, device=dev).realize()
  v_fb = Tensor.zeros(1, H_KV, MAX_CTX, HD_fb // 2, dtype=dtypes.uint8, device=dev).realize()
  ks_fb = Tensor.zeros(1, H_KV, MAX_CTX, HD_fb // 16, dtype=dtypes.uint8, device=dev).realize()
  vs_fb = Tensor.zeros(1, H_KV, MAX_CTX, HD_fb // 16, dtype=dtypes.uint8, device=dev).realize()
  r_fb = Tensor.zeros(1, RING_SIZE, IDX_HD, dtype=dtypes.float16, device=dev).realize()
  pos_fb = Tensor(np.array([0, 6], dtype=np.int32), device=dev).realize()
  qf, gf, _, kfa, vfa, rfa, ksfa, vsfa = cuda_qsa_prep_and_cache_update_fused_nvfp4(
    fb_t, qn_f, kn_f, iqn, rcos, rsin, k_fb, v_fb, r_fb, ks_fb, vs_fb, pos_fb,
    h_q=H_Q, h_kv=H_KV, head_dim=HD_fb, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
  )
  sel_blk_fb = Tensor(np.zeros((6, TOPK), dtype=np.int32), device=dev).realize()
  sel_meta_fb = Tensor(np.array([[-1, 0]] * 6, dtype=np.int32), device=dev).realize()
  attn_fb = cuda_qsa_flash_attn(
    qf, gf, kfa, vfa, sel_blk_fb, sel_meta_fb, pos_fb,
    h_q=H_Q, h_kv=H_KV, head_dim=HD_fb, compress_ratio=CR, block_topk=TOPK,
    kv_k_scales=ksfa, kv_v_scales=vsfa,
  )
  Tensor.realize(attn_fb, kfa, vfa, ksfa, vsfa)
  Device[dev].synchronize()
  ref_fb = _fp64_qsa_ref_step(
    qf.numpy()[0], gf.numpy()[0],
    dequant_nvfp4(kfa.numpy()[0, :, :6, :], ksfa.numpy()[0, :, :6, :], 1.0),
    dequant_nvfp4(vfa.numpy()[0, :, :6, :], vsfa.numpy()[0, :, :6, :], 1.0),
    np.zeros((6, TOPK), dtype=np.int32), sel_meta_fb.numpy(), end_pos=6, cr=CR,
  )
  err_fb = float(np.max(np.abs(attn_fb.numpy()[0] - ref_fb)))
  assert err_fb < 5e-3, f"Fallback NVFP4 HD=128 err={err_fb}"

  print(f"[GPU] test_gpu_nvfp4_kv_exact_roundtrip PASS (tc_err={err_pf:.2e}, dec_err={err_d:.2e}, bm_err={err_bm:.2e}, fb_err={err_fb:.2e})")


def _pack_accept_params_np(
  slot_ids: list[int],
  anchors: list[int],
  temps: list[float],
  top_ps: list[float],
  min_ps: list[float],
  top_ks: list[int],
  seeds: list[int],
  has_qs: list[int],
) -> np.ndarray:
  B = len(slot_ids)
  out = np.zeros((B, 9), dtype=np.int32)
  out_f = out.view(np.float32)
  out_u = out.view(np.uint32)
  for r in range(B):
    anc = int(anchors[r])
    out[r, 0] = int(slot_ids[r])
    out[r, 1] = anc
    if anc < 0:
      continue
    out_f[r, 2] = np.float32(temps[r])
    out_f[r, 3] = np.float32(top_ps[r])
    out_f[r, 4] = np.float32(min_ps[r])
    out[r, 5] = int(top_ks[r])
    out[r, 6] = int(has_qs[r]) if temps[r] > 0.0 else 0
    sd = int(seeds[r]) if temps[r] > 0.0 else 0
    out_u[r, 7] = np.uint32(sd & 0xFFFFFFFF)
    out_u[r, 8] = np.uint32((sd >> 32) & 0xFFFFFFFF)
  return out


def test_gpu_device_accept_exact_and_joint_law() -> None:
  from tinygrad import Device, Tensor, dtypes
  from cuda_kernels_qwen4 import cuda_dflash2_accept_block

  dev = "CUDA"
  B, T_V, K_OUT, Q_W = 4, 8, 64, 16
  DEPTH = T_V - 1

  # 1. Greedy & top_k=1 & padded row exact check vs CPU reference
  cand_np = np.array([
    [99, 10, 20, 30, 40, 50, 60, 70],    # accept 3, mismatch at pos 3 (target 399)
    [99, 11, 21, 31, 41, 51, 61, 71],    # accept all 7, bonus 799
    [99, 12, 22, 32, 42, 52, 62, 72],    # top_k=1 accept 0, bonus 901
    [99, 13, 23, 33, 43, 53, 63, 73],    # padded anchor=-1
  ], dtype=np.int32)
  topi_np = np.arange(B * T_V * K_OUT, dtype=np.int32).reshape(B, T_V, K_OUT) + 1000
  topv_np = np.tile(np.linspace(10.0, 0.0, K_OUT, dtype=np.float32), (B, T_V, 1))
  topi_np[0, 0, 0], topi_np[0, 1, 0], topi_np[0, 2, 0], topi_np[0, 3, 0] = 10, 20, 30, 399
  for k in range(DEPTH):
    topi_np[1, k, 0] = cand_np[1, k + 1]
  topi_np[1, DEPTH, 0] = 799
  topi_np[2, 0, 0] = 901

  cids_np = np.zeros((B, DEPTH, Q_W), dtype=np.int32)
  cprobs_np = np.zeros((B, DEPTH, Q_W), dtype=np.float32)
  params_np = _pack_accept_params_np(
    [0, 1, 2, 3], [120, 250, 30, -1],
    [0.0, 0.0, 0.7, 0.7], [1.0, 1.0, 0.95, 0.95], [0.0, 0.0, 0.0, 0.0],
    [20, 20, 1, 20], [1, 2, 3, 4], [0, 0, 0, 0],
  )
  packed_buf = Tensor.zeros(B, T_V + 1, dtype=dtypes.int32, device=dev).realize()
  imeta_buf = Tensor.zeros(B, 4, dtype=dtypes.int32, device=dev).realize()
  p_out, m_out = cuda_dflash2_accept_block(
    Tensor(cand_np, device=dev).realize(),
    Tensor(topv_np, device=dev).realize(),
    Tensor(topi_np, device=dev).realize(),
    Tensor(cids_np, device=dev).realize(),
    Tensor(cprobs_np, device=dev).realize(),
    Tensor(params_np, device=dev).realize(),
    packed_buf, imeta_buf,
  )
  Tensor.realize(p_out, m_out)
  Device[dev].synchronize()
  pn = p_out.numpy()
  mn = m_out.numpy()
  assert pn[0, 0] == 3 and pn[0, 1:5].tolist() == [10, 20, 30, 399]
  assert mn[0].tolist() == [0, 120, 4, 0]
  assert pn[1, 0] == 7 and pn[1, 1:9].tolist() == [11, 21, 31, 41, 51, 61, 71, 799]
  assert mn[1].tolist() == [1, 250, 8, 0]
  assert pn[2, 0] == 0 and pn[2, 1] == 901
  assert mn[2].tolist() == [2, 30, 1, 0]
  assert pn[3].tolist() == [0] * (T_V + 1) and mn[3].tolist() == [0, -1, 0, 0]

  # 2. Extreme low-temperature ties (temp=1e-7 and temp=1e-40): must sample uniformly over 16 tied tokens (no NaN / collapse)
  B_tie = 2000
  T_V_tie = 4
  DEPTH_tie = T_V_tie - 1
  tied_ids = np.arange(100, 116, dtype=np.int32)
  cand_tie = np.tile(np.array([[99, 100, 101, 102]], dtype=np.int32), (B_tie, 1))
  topi_tie = np.zeros((B_tie, T_V_tie, K_OUT), dtype=np.int32)
  topv_tie = np.full((B_tie, T_V_tie, K_OUT), -100.0, dtype=np.float32)
  for r in range(B_tie):
    for k in range(T_V_tie):
      topi_tie[r, k, :16] = tied_ids
      topv_tie[r, k, :16] = 5.0
      topi_tie[r, k, 16:] = 500 + np.arange(K_OUT - 16, dtype=np.int32)
  cids_tie = np.zeros((B_tie, DEPTH_tie, Q_W), dtype=np.int32)
  cprobs_tie = np.zeros((B_tie, DEPTH_tie, Q_W), dtype=np.float32)
  cids_tie[:, :, 0] = cand_tie[:, 1:]
  cprobs_tie[:, :, 0] = 1.0  # lossless greedy draft reporting probability 1 on drafted token!

  for test_temp in (1e-7, 1e-40):
    params_tie = _pack_accept_params_np(
      [0] * B_tie, [10] * B_tie,
      [test_temp] * B_tie, [1.0] * B_tie, [0.0] * B_tie, [20] * B_tie,
      list(range(1001, 1001 + B_tie)), [1] * B_tie,
    )
    pt_buf = Tensor.zeros(B_tie, T_V_tie + 1, dtype=dtypes.int32, device=dev).realize()
    mt_buf = Tensor.zeros(B_tie, 4, dtype=dtypes.int32, device=dev).realize()
    po, mo = cuda_dflash2_accept_block(
      Tensor(cand_tie, device=dev).realize(),
      Tensor(topv_tie, device=dev).realize(),
      Tensor(topi_tie, device=dev).realize(),
      Tensor(cids_tie, device=dev).realize(),
      Tensor(cprobs_tie, device=dev).realize(),
      Tensor(params_tie, device=dev).realize(),
      pt_buf, mt_buf,
    )
    Tensor.realize(po, mo)
    Device[dev].synchronize()
    pn_t = po.numpy()
    tok0_set = set(pn_t[:, 1].tolist())
    assert tok0_set.issubset(set(tied_ids.tolist())), f"Unexpected token outside ties: {tok0_set}"
    assert len(tok0_set) >= 12, f"Temp={test_temp} collapsed ties onto too few tokens: {len(tok0_set)}"

  # 3. 50,000-draw joint distribution check vs CPU Block Verification at T_V=4 (temp=0.6, top_p=0.95, top_k=20, min_p=0.05)
  N_DRAWS = 50000
  N_ROWS = 1000
  ROUNDS = N_DRAWS // N_ROWS
  T_V_s = 4
  DEPTH_s = T_V_s - 1
  rng = np.random.default_rng(314159)
  # Fixed challenging logits + proposal distribution over 8 vocab tokens
  base_cand = np.array([0, 2, 1, 3], dtype=np.int32)
  base_topi = np.tile(np.arange(K_OUT, dtype=np.int32), (T_V_s, 1))
  base_topv = np.zeros((T_V_s, K_OUT), dtype=np.float32)
  for k in range(T_V_s):
    base_topv[k, :8] = np.array([2.4, 2.1, 1.8, 1.3, 0.9, 0.2, -0.5, -1.2], dtype=np.float32) + 0.1 * k
    base_topv[k, 8:] = -30.0
  base_cids = np.tile(np.arange(Q_W, dtype=np.int32), (DEPTH_s, 1))
  raw_q = np.array([0.08, 0.14, 0.42, 0.16, 0.10, 0.05, 0.03, 0.02] + [0.0] * (Q_W - 8), dtype=np.float32)
  base_cprobs = np.tile(raw_q, (DEPTH_s, 1))

  cand_s_t = Tensor(np.tile(base_cand[None, :], (N_ROWS, 1)), device=dev).realize()
  topv_s_t = Tensor(np.tile(base_topv[None, :, :], (N_ROWS, 1, 1)), device=dev).realize()
  topi_s_t = Tensor(np.tile(base_topi[None, :, :], (N_ROWS, 1, 1)), device=dev).realize()
  cids_s_t = Tensor(np.tile(base_cids[None, :, :], (N_ROWS, 1, 1)), device=dev).realize()
  cprobs_s_t = Tensor(np.tile(base_cprobs[None, :, :], (N_ROWS, 1, 1)), device=dev).realize()
  ps_buf = Tensor.zeros(N_ROWS, T_V_s + 1, dtype=dtypes.int32, device=dev).realize()
  ms_buf = Tensor.zeros(N_ROWS, 4, dtype=dtypes.int32, device=dev).realize()

  gpu_hist: dict[tuple[int, int], int] = {}
  seed_base = 100000
  for r_idx in range(ROUNDS):
    seeds = list(range(seed_base + r_idx * N_ROWS, seed_base + (r_idx + 1) * N_ROWS))
    p_np = _pack_accept_params_np(
      [0] * N_ROWS, [64] * N_ROWS,
      [0.6] * N_ROWS, [0.95] * N_ROWS, [0.05] * N_ROWS, [20] * N_ROWS,
      seeds, [1] * N_ROWS,
    )
    po, mo = cuda_dflash2_accept_block(
      cand_s_t, topv_s_t, topi_s_t, cids_s_t, cprobs_s_t,
      Tensor(p_np, device=dev).realize(), ps_buf, ms_buf,
    )
    Tensor.realize(po, mo)
    Device[dev].synchronize()
    arr = po.numpy()
    for i in range(N_ROWS):
      kp = int(arr[i, 0])
      nt = int(arr[i, 1 + kp])
      key = (kp, nt)
      gpu_hist[key] = gpu_hist.get(key, 0) + 1

  cpu_hist: dict[tuple[int, int], int] = {}
  for _ in range(N_DRAWS):
    emitted, kp = _verify_dflash2_topk_block(
      base_cand[1:], base_topv, base_topi, base_cids, base_cprobs,
      0.6, 0.95, 20, 0.05, rng,
    )
    key = (kp, emitted[kp])
    cpu_hist[key] = cpu_hist.get(key, 0) + 1

  all_keys = set(gpu_hist.keys()) | set(cpu_hist.keys())
  l1 = sum(abs(gpu_hist.get(k, 0) - cpu_hist.get(k, 0)) for k in all_keys) / float(N_DRAWS)
  assert l1 < 0.04, f"50k joint-law L1 distance too large: {l1:.4f}"
  print(f"[GPU] test_gpu_device_accept_exact_and_joint_law PASS (50k L1={l1:.4f})")


def _kv_cache_bytes(model: Any) -> int:
  tot = 0
  for d in (model.kv_k_caches, model.kv_v_caches, model.kv_k_scales, model.kv_v_scales):
    for t in d.values():
      tot += int(t.nbytes())
  return tot


def test_gpu_40l_parity_and_speed(model_dir: Path, dflash2_dir: Path | None) -> None:
  from tinygrad import Device
  from model_qwen4 import read_meminfo_gib
  from tokenizer_qwen4 import load_qwen4_tokenizer

  tok = load_qwen4_tokenizer(model_dir)
  base_text = "def square_sum(xs):\n    return sum(x * x for x in xs)\n\n"
  prompt_ids = tok.encode(base_text * 20 + "The answer to 17 * 23 is")
  assert len(prompt_ids) >= BLOCK_TOKENS + 24, f"Expected >=280 prompt tokens, got {len(prompt_ids)}"
  alt_ids = tok.encode("Explain why asynchronous prefetching reduces stall cycles in GPU kernels.")
  ssd_dir = _scratch_root() / f"test-gpu-ssd-{os.getpid()}"

  # 1. FP16 baseline + device_accept parity + SSD checkpoint parity
  print("[GPU 40L] Loading kv_format='fp16' ...")
  mem_b0 = read_meminfo_gib().get("mem_available_gib", 0.0)
  m_fp16 = load_qwen4_packed(
    model_dir, max_context=4096, ple_cache_mb=2048, device="CUDA",
    use_cuda_graph=True, enable_mtp=False, batch_size=2,
    dflash2_dir=dflash2_dir, kv_format="fp16", use_device_accept=True, verbose=False,
  )
  try:
    fp16_kv_bytes = _kv_cache_bytes(m_fp16)
    mem_b1 = read_meminfo_gib().get("mem_available_gib", 0.0)

    # Prefill -> capture -> SSD spill -> overwrite slot -> restore -> bit-exact logits
    lg_pf = m_fp16.prefill_slot(0, prompt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
    lg_pf_np = lg_pf.numpy().reshape(-1).astype(np.float32)
    t_first = int(np.argmax(lg_pf_np))
    ckpt = m_fp16.capture_slot_checkpoint(0)
    assert ckpt is not None and ckpt.kv_format == "fp16"

    cache_fp16 = PrefixCheckpointCache(max_checkpoints=4, max_bytes=64 * 1024, ssd_dir=ssd_dir, ssd_max_bytes=512 * 1024 * 1024)
    try:
      cache_fp16.put(ckpt)
      cache_fp16.spill_lru_to_ssd()
      assert cache_fp16.ssd_store is not None
      cache_fp16.ssd_store.flush()
      assert cache_fp16.ssd_store.resident_page_count() == 0

      m_fp16.prefill_slot(0, alt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
      restored = cache_fp16.match(prompt_ids + [t_first], min_prefix=64)
      assert restored is not None
      m_fp16.restore_slot_checkpoint(0, restored)
      assert cache_fp16.ssd_store.resident_page_count() == 0
    finally:
      cache_fp16.close()

    # Run 1 decode step from direct prefill vs SSD restore and compare logits bit-for-bit
    tok_rest, lg_rest = m_fp16.decode_slot_step(0, t_first, return_logits=True)
    m_fp16.prefill_slot(0, prompt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
    tok_dir, lg_dir = m_fp16.decode_slot_step(0, t_first, return_logits=True)
    assert tok_rest == tok_dir
    assert lg_rest is not None and lg_dir is not None
    diff_rest = float(np.max(np.abs(lg_rest - lg_dir)))
    assert diff_rest == 0.0, f"FP16 Radix+SSD restore logit diff={diff_rest}"

    df2_host_ms = 0.0
    df2_dev_ms = 0.0
    if dflash2_dir is not None:
      # Compare DFlash2 greedy parity: use_device_accept=False vs True
      def _gen_df2(use_dev_acc: bool, n_steps: int = 8) -> tuple[list[int], float]:
        m_fp16.use_device_accept = use_dev_acc
        m_fp16.prefill_slot(0, prompt_ids, reset_slot=True, sync_dflash2=True)
        pend = t_first
        out_toks = [t_first]
        t0 = time.perf_counter()
        for _ in range(n_steps):
          emitted, _n_acc, _tm = m_fp16.dflash2_decode_step(0, pend, cur_tv=8, params={"temperature": 0.0})
          out_toks.extend(emitted)
          pend = emitted[-1]
        Device[m_fp16.device].synchronize()
        return out_toks, (time.perf_counter() - t0) * 1000.0 / n_steps

      toks_host, df2_host_ms = _gen_df2(False)
      toks_dev, df2_dev_ms = _gen_df2(True)
      # Warm second pass for steady timing
      toks_dev2, df2_dev_ms = _gen_df2(True)
      assert toks_host == toks_dev == toks_dev2, "Device-accept DFlash2 greedy tokens diverged from host!"
  finally:
    m_fp16.close()

  # 2. NVFP4 QSA KV load, memory delta, logit parity & SSD checkpoint parity
  print("[GPU 40L] Loading kv_format='nvfp4' ...")
  mem_n0 = read_meminfo_gib().get("mem_available_gib", 0.0)
  m_nv = load_qwen4_packed(
    model_dir, max_context=4096, ple_cache_mb=2048, device="CUDA",
    use_cuda_graph=True, enable_mtp=False, batch_size=2,
    dflash2_dir=dflash2_dir, kv_format="nvfp4", use_device_accept=True, verbose=False,
  )
  try:
    nv_kv_bytes = _kv_cache_bytes(m_nv)
    mem_n1 = read_meminfo_gib().get("mem_available_gib", 0.0)
    kv_ratio = fp16_kv_bytes / max(1, nv_kv_bytes)
    assert kv_ratio >= 3.50, f"Expected >=3.50x KV byte savings, got {kv_ratio:.3f}x"

    lg_nv_pf = m_nv.prefill_slot(0, prompt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
    lg_nv_pf_np = lg_nv_pf.numpy().reshape(-1).astype(np.float32)
    cos_pf = _cos_sim(lg_pf_np, lg_nv_pf_np)
    t_nv_first = int(np.argmax(lg_nv_pf_np))
    assert t_nv_first == t_first, f"Prefill top-1 mismatch fp16={t_first} vs nvfp4={t_nv_first} (cos={cos_pf:.5f})"
    assert cos_pf >= 0.975, f"NVFP4 40L prefill logit cosine too low: {cos_pf:.5f}"

    tok_nv_d, lg_nv_d = m_nv.decode_slot_step(0, t_nv_first, return_logits=True)
    assert lg_nv_d is not None and lg_dir is not None
    cos_dec = _cos_sim(lg_dir, lg_nv_d)
    assert cos_dec >= 0.975, f"NVFP4 40L decode logit cosine too low: {cos_dec:.5f}"

    # Verify NVFP4 SSD checkpoint capture + restore bit-exactness
    m_nv.prefill_slot(0, prompt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
    ckpt_nv = m_nv.capture_slot_checkpoint(0)
    assert ckpt_nv is not None and ckpt_nv.kv_format == "nvfp4"
    cache_nv = PrefixCheckpointCache(max_checkpoints=4, max_bytes=64 * 1024, ssd_dir=ssd_dir, ssd_max_bytes=512 * 1024 * 1024)
    try:
      cache_nv.put(ckpt_nv)
      cache_nv.spill_lru_to_ssd()
      assert cache_nv.ssd_store is not None
      cache_nv.ssd_store.flush()
      assert cache_nv.ssd_store.resident_page_count() == 0
      m_nv.prefill_slot(0, alt_ids, reset_slot=True, sync_dflash2=(dflash2_dir is not None))
      rest_nv = cache_nv.match(prompt_ids + [t_nv_first], min_prefix=64)
      assert rest_nv is not None
      m_nv.restore_slot_checkpoint(0, rest_nv)
      assert cache_nv.ssd_store.resident_page_count() == 0
    finally:
      cache_nv.close()

    tok_nv_r, lg_nv_r = m_nv.decode_slot_step(0, t_nv_first, return_logits=True)
    assert tok_nv_r == tok_nv_d and lg_nv_r is not None
    diff_nv_r = float(np.max(np.abs(lg_nv_r - lg_nv_d)))
    assert diff_nv_r == 0.0, f"NVFP4 Radix+SSD restore logit diff={diff_nv_r}"
  finally:
    m_nv.close()
    shutil.rmtree(ssd_dir, ignore_errors=True)

  print(
    f"[GPU 40L] PASS (kv_ratio={kv_ratio:.2f}x [{fp16_kv_bytes/1e6:.1f}->{nv_kv_bytes/1e6:.1f} MB], "
    f"mem_delta fp16={mem_b0-mem_b1:.2f}G vs nvfp4={mem_n0-mem_n1:.2f}G, "
    f"decode_cos={cos_dec:.5f}, df2_step host={df2_host_ms:.2f}ms vs dev={df2_dev_ms:.2f}ms)"
  )


def test_gpu_moe_striped_down_wsum_exact() -> None:
  from tinygrad import Tensor, dtypes
  from cuda_kernels_qwen4 import (
    cuda_moe_group_sort_tiles,
    cuda_moe_weighted_sum_add,
    cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in,
    cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped,
  )
  from quant_sm121 import quantize_nvfp4_cuda

  dev = "CUDA"
  E, O, I, K = 64, 2048, 512, 8
  rng = np.random.default_rng(2026)
  w_e2, s_e2, _ = quantize_nvfp4_cuda(Tensor((rng.standard_normal((E * O, I)) * 0.05).astype(np.float32), device=dev).realize())
  w_e = w_e2.reshape(E, O, I // 2).realize()
  s_e = s_e2.reshape(E, O, I // 16).realize()
  s2_e = Tensor(np.full((E,), 1.0 / (6.0 * 448.0), dtype=np.float32), device=dev).realize()

  ds_1024 = Tensor.empty((1024 * K, O // 8), dtype=dtypes.float32, device=dev).realize()
  for tile_m, M, m_eff, use_pb, ds_buf in (
    (64, 256, 256, False, None),
    (128, 1024, 777, True, ds_1024),
    (128, 1024, 1024, True, ds_1024),
  ):
    sel_t = Tensor(rng.integers(0, E, size=(M, K), dtype=np.int32), dtype=dtypes.int32, device=dev).realize()
    mid_t = Tensor((rng.standard_normal((M * K, I)) * 0.1).astype(np.float32), device=dev).cast(dtypes.bfloat16).bitcast(dtypes.uint16).realize()
    wt_t = Tensor(rng.uniform(0.05, 0.2, size=(M, K)).astype(np.float32), device=dev).realize()
    sh_out_t = Tensor((rng.standard_normal((M, O)) * 0.1).astype(np.float32), device=dev).realize()
    rsh_t = Tensor((rng.standard_normal((M, E + 1)) * 0.1).astype(np.float32), device=dev).realize()
    pb_t = Tensor(np.array([0, m_eff, 0, 0], dtype=np.int32), dtype=dtypes.int32, device=dev).realize() if use_pb else None
    sp_t, tm_t, tc_t = cuda_moe_group_sort_tiles(sel_t, pb_t, E=E, K=K, M=M, tile_m=tile_m)
    Tensor.realize(sp_t, tm_t, tc_t)

    d_ref = cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in(w_e, s_e, s2_e, mid_t, sp_t, tm_t, tc_t, E=E, K=K, M=M, tile_m=tile_m)
    o_ref = cuda_moe_weighted_sum_add(
      d_ref, wt_t, sh_out_t, rsh_t, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_t,
    ).realize()
    o_st = cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped(
      w_e, s_e, s2_e, mid_t, sp_t, tm_t, tc_t, wt_t, sh_out_t, rsh_t,
      E=E, K=K, M=M, tile_m=tile_m, stripes=8, sh_gate_stride=E + 1, sh_gate_offset=E,
      pos_buf=pb_t, d_stripe_buf=ds_buf,
    ).realize()
    diff = float(np.max(np.abs(o_st.numpy()[:m_eff] - o_ref.numpy()[:m_eff])))
    assert diff == 0.0, f"MoE S=8 striped mismatch (tile_m={tile_m} M={M} m_eff={m_eff}): max_abs={diff}"
  print("[GPU MoE S=8 striped] PASS (tile_m=64 & tile_m=128 partial/full max_abs=0.0)")


def test_gpu_v080_hc_bf16_and_router_xbf16_exact() -> None:
  from tinygrad import Tensor, dtypes
  from bf16x_qwen4 import cuda_bf16x_hc_down_inj, cuda_bf16x_hc_up_mix, pack_bf16_to_bf16x
  from cuda_kernels_qwen4 import cuda_router_topk, cuda_router_topk_xbf16

  dev = "CUDA"
  rng = np.random.default_rng(202608)
  HC, D, LR = 4, 2048, 256
  I_hc = HC * D

  def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)

  def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

  # 1. HC down_inj + up_mix with x_is_bf16=True at M in (17, 32)
  w_di_u16 = _f32_to_bf16_u16((rng.standard_normal((LR + HC, I_hc)) * 0.04).astype(np.float32))
  w_up_u16 = _f32_to_bf16_u16((rng.standard_normal((HC, D, LR)) * 0.04).astype(np.float32))
  w_up_perm = Tensor(w_up_u16, dtype=dtypes.uint16, device=dev).transpose(0, 1).contiguous().reshape(I_hc, LR).realize()
  sm_d, ex_d, hd_d, rw_d, _, _ = pack_bf16_to_bf16x(Tensor(w_di_u16, dtype=dtypes.uint16, device=dev).realize(), LR + HC, I_hc)
  sm_u, ex_u, hd_u, rw_u, _, _ = pack_bf16_to_bf16x(w_up_perm, I_hc, LR)
  w_di_f64 = _bf16_u16_to_f32(w_di_u16).astype(np.float64)
  w_up_f64 = _bf16_u16_to_f32(w_up_u16).astype(np.float64)  # [HC, D, LR]

  for M in (17, 32):
    xn_u16 = _f32_to_bf16_u16((rng.standard_normal((M, I_hc)) * 0.2).astype(np.float32))
    xn_f32 = _bf16_u16_to_f32(xn_u16)
    xn_f64 = xn_f32.astype(np.float64)
    xn_bf16_t = Tensor(xn_u16, dtype=dtypes.uint16, device=dev).realize()
    xn_f32_t = Tensor(xn_f32, dtype=dtypes.float32, device=dev).realize()

    mid_b, inj_b = cuda_bf16x_hc_down_inj(sm_d, ex_d, hd_d, rw_d, xn_bf16_t, M=M, LR=LR, HC=HC, I=I_hc, has_inject=True, x_is_bf16=True)
    mid_f, inj_f = cuda_bf16x_hc_down_inj(sm_d, ex_d, hd_d, rw_d, xn_f32_t, M=M, LR=LR, HC=HC, I=I_hc, has_inject=True, x_is_bf16=False)
    Tensor.realize(mid_b, inj_b, mid_f, inj_f)
    assert inj_b is not None and inj_f is not None
    up_b = cuda_bf16x_hc_up_mix(sm_u, ex_u, hd_u, rw_u, mid_b, xn_bf16_t, M=M, D=D, LR=LR, hc_count=HC, x_is_bf16=True).realize()
    up_f = cuda_bf16x_hc_up_mix(sm_u, ex_u, hd_u, rw_u, mid_f, xn_f32_t, M=M, D=D, LR=LR, hc_count=HC, x_is_bf16=False).realize()

    mid_b_n, mid_f_n = mid_b.numpy(), mid_f.numpy()
    inj_b_n, inj_f_n = inj_b.numpy(), inj_f.numpy()
    up_b_n, up_f_n = up_b.numpy(), up_f.numpy()
    assert float(np.max(np.abs(mid_b_n - mid_f_n))) < 5e-3
    assert float(np.max(np.abs(inj_b_n - inj_f_n))) < 5e-3
    assert float(np.max(np.abs(up_b_n - up_f_n))) < 5e-3
    assert _cos_sim(mid_b_n, mid_f_n) > 0.99999
    assert _cos_sim(up_b_n, up_f_n) > 0.99999

    hc_raw = (xn_f64 @ w_di_f64.T) / float(HC)
    mid_ref = hc_raw[:, :LR] / (1.0 + np.exp(-hc_raw[:, :LR]))
    inj_ref = 2.0 / (1.0 + np.exp(-hc_raw[:, LR:]))
    up_pre = np.einsum("ml,hdl->mhd", mid_ref, w_up_f64)
    sig_xn = (1.0 / (1.0 + np.exp(-np.clip(up_pre, -40.0, 40.0)))) * xn_f64.reshape(M, HC, D)
    up_ref = np.mean(sig_xn, axis=1)
    assert float(np.max(np.abs(mid_b_n - mid_ref))) < 5e-3
    assert float(np.max(np.abs(inj_b_n - inj_ref))) < 5e-3
    assert _cos_sim(up_b_n, up_ref) > 0.99999

  # 2. Fused prefill cuda_router_topk_xbf16 (0-ULP parity vs cuda_router_topk + x.cast(bfloat16) with pos_buf[1]=173)
  M_rt, E_rt, stride_rt, K_rt, D_rt = 256, 256, 257, 8, 2048
  m_act = 173
  lg_rt = (rng.standard_normal((M_rt, stride_rt)) * 1.5).astype(np.float32)
  lg_rt[0, 10:16] = lg_rt[0, 10]
  lg_rt[50, 200:208] = lg_rt[50, 200]
  x_rt = (rng.standard_normal((M_rt, D_rt)) * 0.3).astype(np.float32)
  lg_t = Tensor(lg_rt, dtype=dtypes.float32, device=dev).realize()
  lg_e_t = Tensor(np.ascontiguousarray(lg_rt[:, :E_rt]), dtype=dtypes.float32, device=dev).realize()
  x_rt_t = Tensor(x_rt, dtype=dtypes.float32, device=dev).realize()
  pb_rt = Tensor(np.array([0, m_act, 0, 0], dtype=np.int32), dtype=dtypes.int32, device=dev).realize()

  sel_ref, wt_ref = cuda_router_topk(lg_e_t, k=K_rt, norm_topk=True, num_experts=E_rt, pos_buf=None)
  xb_ref = x_rt_t.cast(dtypes.bfloat16).bitcast(dtypes.uint16).realize()
  sel_fus, wt_fus, xb_fus = cuda_router_topk_xbf16(lg_t, x_rt_t, k=K_rt, norm_topk=True, num_experts=E_rt, pos_buf=pb_rt)
  Tensor.realize(sel_ref, wt_ref, xb_ref, sel_fus, wt_fus, xb_fus)
  np.testing.assert_array_equal(sel_fus.numpy()[: m_act * K_rt], sel_ref.numpy()[: m_act * K_rt])
  np.testing.assert_array_equal(wt_fus.numpy()[:m_act], wt_ref.numpy()[:m_act])
  np.testing.assert_array_equal(xb_fus.numpy()[:m_act], xb_ref.numpy()[:m_act])
  print("[GPU v0.8.0 HC BF16 & Router+XBF16] PASS (0-ULP router_xbf16 + M=17,32 HC BF16)")


def _has_cuda_device() -> bool:
  if os.environ.get("DEV", "").upper() != "CUDA":
    return False
  try:
    from tinygrad import Device
    _ = Device["CUDA"]
    return True
  except Exception:
    return False


class TestHibanaIdeasQwen4(unittest.TestCase):
  def test_01_nvfp4_kv_reference_math(self) -> None:
    test_nvfp4_kv_reference_math()

  def test_02_ptxas_sm121a_zero_spills(self) -> None:
    test_ptxas_sm121a_zero_spills()

  def test_03_radix_prefix_dedup_split_and_eviction(self) -> None:
    test_radix_prefix_dedup_split_and_eviction()

  def test_04b_radix_split_checkpoint_discovery(self) -> None:
    test_radix_split_checkpoint_discovery()

  def test_04_ssd_tier_odirect_crc_and_mincore(self) -> None:
    test_ssd_tier_odirect_crc_and_mincore()

  @unittest.skipUnless(_has_cuda_device(), "DEV=CUDA required for GPU kernel verification")
  def test_05_gpu_nvfp4_kv_exact_roundtrip(self) -> None:
    test_gpu_nvfp4_kv_exact_roundtrip()

  @unittest.skipUnless(_has_cuda_device(), "DEV=CUDA required for GPU kernel verification")
  def test_06_gpu_device_accept_exact_and_joint_law(self) -> None:
    test_gpu_device_accept_exact_and_joint_law()

  @unittest.skipUnless(_has_cuda_device(), "DEV=CUDA required for GPU kernel verification")
  def test_07_gpu_moe_striped_down_wsum_exact(self) -> None:
    test_gpu_moe_striped_down_wsum_exact()

  def test_08_tree_spec_ple_prefetch_and_mincore(self) -> None:
    test_tree_spec_ple_prefetch_and_mincore()

  @unittest.skipUnless(_has_cuda_device(), "DEV=CUDA required for GPU kernel verification")
  def test_09_gpu_v080_hc_bf16_and_router_xbf16_exact(self) -> None:
    test_gpu_v080_hc_bf16_and_router_xbf16_exact()


def test_tree_spec_ple_prefetch_and_mincore() -> None:
  import mmap
  from ple_nvme import _DirectFileReader, PLEStorage, _load_ple_fast_lib, batch_tree_row_ids, count_resident_pages

  lib = _load_ple_fast_lib()
  assert hasattr(lib, "q4_ple_spec_build_rids_tree")

  mult = np.array([1315423911, 2654435761, 2246822519], dtype=np.int64)
  sizes = np.array([4096, 4096, 4096, 4096], dtype=np.int64)
  offsets = np.array([0, 4096, 8192, 12288], dtype=np.int64)
  eos = 999999
  H = len(sizes)
  n_prev = 2

  for B, tv in ((2, 4), (4, 8)):
    d_eff = tv - 1
    if tv == 4:
      parents = np.array([[-1, 0, 0, 1], [-1, -1, -1, -1]], dtype=np.int32)
      walks = np.array([[10, eos, 30, 40], [0, 0, 0, 0]], dtype=np.int32)
    else:
      parents = np.array([
        [-1, 0, 0, 1, 1, 2, 3, 4],
        [-1, 0, 1, 1, 2, 0, 3, 5],
        [-1, 0, 1, 2, 0, 4, 5, 6],
        [-1, -1, -1, -1, -1, -1, -1, -1],
      ], dtype=np.int32)
      walks = np.array([
        [11, 22, eos, 44, 55, 66, 77, 88],
        [101, eos, 103, 104, 105, 106, 107, 108],
        [201, 202, 203, 204, 205, 206, 207, 208],
        [0, 0, 0, 0, 0, 0, 0, 0],
      ], dtype=np.int32)
    cids = np.zeros((B, d_eff, 16), dtype=np.int32)
    cprobs = np.zeros((B, d_eff, 16), dtype=np.float32)
    for s in range(B - 1):
      for u in range(d_eff):
        cids[s, u, :] = 1000 + s * 200 + u * 20 + np.arange(16, dtype=np.int32)
        cprobs[s, u, :] = 0.05 / (1 + np.arange(16, dtype=np.float32))
    prev_arr = np.array([[500 + s, 600 + s] for s in range(B)], dtype=np.int64)
    if B >= 4:
      prev_arr[1, 0] = eos
    for s in range(B - 1):
      for u in range(d_eff):
        for j in (0, 3, 15):
          tok_1 = int(cids[s, u, j])
          test_cp = np.zeros_like(cprobs)
          test_cp[s, u, j] = 0.9
          raw_out = np.full(16, -1, dtype=np.int64)
          n_raw = lib.q4_ple_spec_build_rids_tree(
            B, tv, d_eff, n_prev, H, eos,
            walks.ctypes.data, parents.ctypes.data, cids.ctypes.data, test_cp.ctypes.data,
            prev_arr.ctypes.data, mult.ctypes.data, sizes.ctypes.data, offsets.ctypes.data,
            16, raw_out.ctypes.data,
          )
          assert n_raw == H, f"expected {H}, got {n_raw}"
          ref = batch_tree_row_ids(
            [list(walks[s]) + [tok_1]], [list(parents[s]) + [u]], [list(reversed(prev_arr[s].tolist()))],
            eos, mult.tolist(), sizes.tolist(), offsets.tolist(),
          )[0][-1]
          assert list(raw_out[:H]) == list(ref)

  d = _scratch_root() / f"tree_spec_ple_{os.getpid()}"
  shutil.rmtree(d, ignore_errors=True)
  d.mkdir(parents=True)
  ple_bin = d / "ple.bin"
  row_bytes = 132
  total_rows = 16384
  nbytes_aligned = ((total_rows * row_bytes + 4095) // 4096) * 4096
  rng = np.random.default_rng(7)
  raw_data = rng.integers(0, 255, size=(nbytes_aligned,), dtype=np.uint8)
  mm = mmap.mmap(-1, nbytes_aligned, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
  fd = os.open(str(ple_bin), os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_DIRECT, 0o644)
  try:
    np.frombuffer(mm, dtype=np.uint8)[:] = raw_data
    os.write(fd, mm)
  finally:
    os.close(fd)
    mm.close()
  assert count_resident_pages(ple_bin) == 0

  reader = _DirectFileReader(ple_bin, use_o_direct=True)
  st = PLEStorage(fmt="mxfp8", row_dim=128, row_bytes=row_bytes, total_rows=total_rows, flat_reader=reader, max_cache_bytes=64 * 1024 * 1024)
  try:
    st.submit_spec_prefetch(walks, cids, cprobs, prev_arr, eos, mult.tolist(), sizes.tolist(), offsets.tolist(), budget=256, parents_arr=parents)
    t0 = time.time()
    while st.spec_prefetched == 0 and time.time() - t0 < 3.0:
      time.sleep(0.01)
    assert st.spec_prefetched > 0
    sample_rid = np.array(
      batch_tree_row_ids(
        [list(walks[0]) + [int(cids[0, 3, 0])]], [list(parents[0]) + [3]], [list(reversed(prev_arr[0].tolist()))],
        eos, mult.tolist(), sizes.tolist(), offsets.tolist(),
      )[0][-1],
      dtype=np.int64,
    )
    misses_before = st.misses
    got = st.lookup_rows_raw(sample_rid)
    assert st.misses == misses_before
    for idx, rid in enumerate(sample_rid):
      np.testing.assert_array_equal(got[idx], raw_data[rid * row_bytes : (rid + 1) * row_bytes])
    assert count_resident_pages(ple_bin) == 0
  finally:
    st.close()
    reader.close()
    shutil.rmtree(d, ignore_errors=True)
  print("[CPU] test_tree_spec_ple_prefetch_and_mincore PASS (0 resident pages)")


def main() -> int:
  ap = argparse.ArgumentParser(description="Verify Hibana-inspired optimizations on CPU and/or GPU.")
  ap.add_argument("--cpu-only", action="store_true", help="Run CPU & PTXAS verification only (no GPU execution).")
  ap.add_argument("--gpu", action="store_true", help="Run GPU kernel, statistical, and optional 40L tests.")
  ap.add_argument("--model-dir", type=Path, default=None, help="Optional 40L packed model dir.")
  ap.add_argument("--dflash2-dir", type=Path, default=None, help="Optional DFlash2 drafter dir.")
  args = ap.parse_args()

  if args.cpu_only and args.gpu:
    raise SystemExit("Pass either --cpu-only or --gpu, not both.")

  run_cpu = args.cpu_only or (not args.gpu)
  run_gpu = bool(args.gpu)

  t0 = time.perf_counter()
  if run_cpu:
    test_nvfp4_kv_reference_math()
    test_ptxas_sm121a_zero_spills()
    test_radix_prefix_dedup_split_and_eviction()
    test_radix_split_checkpoint_discovery()
    test_ssd_tier_odirect_crc_and_mincore()
    test_tree_spec_ple_prefetch_and_mincore()

  if run_gpu:
    test_gpu_nvfp4_kv_exact_roundtrip()
    test_gpu_device_accept_exact_and_joint_law()
    test_gpu_moe_striped_down_wsum_exact()
    test_gpu_v080_hc_bf16_and_router_xbf16_exact()
    m_dir = args.model_dir or (Path(os.environ["QWEN4_MODEL_DIR"]) if os.environ.get("QWEN4_MODEL_DIR") else None)
    df_dir = args.dflash2_dir or (Path(os.environ["QWEN4_DFLASH2_DIR"]) if os.environ.get("QWEN4_DFLASH2_DIR") else None)
    if m_dir is not None:
      test_gpu_40l_parity_and_speed(m_dir, df_dir)
    else:
      print("[GPU] Skipping 40L real-weight parity (--model-dir not set)")

  print(f"[ALL PASS] elapsed={time.perf_counter() - t0:.2f}s")
  return 0


if __name__ == "__main__":
  sys.exit(main())
