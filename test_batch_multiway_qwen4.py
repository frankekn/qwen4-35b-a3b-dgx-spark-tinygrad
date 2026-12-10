"""Multi-way (B>1) heterogeneous batched decode, slot-targeted prefill, and 1M QSA parity tests."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np
from tinygrad import Tensor, dtypes

from bf16x_qwen4 import pack_bf16_to_bf16x
from cuda_kernels_qwen4 import cuda_qsa_flash_attn, cuda_qsa_indexer_topk
from model_qwen4 import (
  DecoderLayerWeights,
  GDNWeights,
  GatedResidualWeights,
  MTPWeights,
  MXFP8Weight,
  MoEWeights,
  NVFP4ExpertStack,
  PLEWeights,
  PrefillCancelledError,
  QSAWeights,
  Qwen4Config,
  Qwen4TinygradModel,
  sample_logits,
)
from ple_nvme import PLEStorage, count_resident_pages
from quant_sm121 import quantize_mxfp8_np, quantize_nvfp4_np

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _bf16_t(arr: np.ndarray) -> Tensor:
  u16 = (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
  return Tensor(u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()


def _mxfp8_w(rng: np.random.Generator, O: int, I: int, scale: float = 0.03) -> MXFP8Weight:
  w, s = quantize_mxfp8_np((rng.standard_normal((O, I)) * scale).astype(np.float32))
  return MXFP8Weight(w=Tensor(w, device="CUDA").realize(), s=Tensor(s, device="CUDA").realize())


def _nvfp4_stack_tiled(rng: np.random.Generator, E: int, O: int, I: int, tile_unique: int = 8) -> NVFP4ExpertStack:
  w_sub = np.empty((tile_unique, O, I // 2), dtype=np.uint8)
  s_sub = np.empty((tile_unique, O, I // 16), dtype=np.uint8)
  s2_sub = np.empty((tile_unique,), dtype=np.float32)
  for e in range(tile_unique):
    w_sub[e], s_sub[e], s2_sub[e] = quantize_nvfp4_np((rng.standard_normal((O, I)) * 0.03).astype(np.float32))
  rep = E // tile_unique
  return NVFP4ExpertStack(
    w=Tensor(np.tile(w_sub, (rep, 1, 1)), device="CUDA").realize(),
    s=Tensor(np.tile(s_sub, (rep, 1, 1)), device="CUDA").realize(),
    s2=Tensor(np.tile(s2_sub, rep), device="CUDA").realize(),
  )


def _hc_w(rng: np.random.Generator, hc: int, D: int, lr: int, has_inject: bool = True) -> GatedResidualWeights:
  I_hc = hc * D
  return GatedResidualWeights(
    hc_norm_w=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
    down_w=_bf16_t(rng.standard_normal((lr, I_hc)) * 0.03),
    up_w=_bf16_t(rng.standard_normal((I_hc, lr)) * 0.03),
    inject_w=_bf16_t(rng.standard_normal((hc, I_hc)) * 0.03) if has_inject else None,
    has_inject=has_inject,
  )


def _cos(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).ravel()
  bf = b.astype(np.float64).ravel()
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _build_synthetic_4l(seed: int = 2027, max_context: int = 128, prefill_chunk: int = 64,
                        with_mtp: bool = False, mtp_k: int = 2) -> tuple[Qwen4TinygradModel, Path]:
  rng = np.random.default_rng(seed)
  cfg = Qwen4Config(
    hidden_size=2048,
    num_hidden_layers=4,
    layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
    hc_count=4,
    hc_lowrank=256,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    partial_rotary_factor=0.25,
    indexer_budget=8,
    indexer_compress_ratio=4,
    indexer_head_dim=128,
    indexer_kv_heads=1,
    indexer_n_heads=4,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=128,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_value_head_dim=128,
    num_experts=256,
    num_experts_per_tok=8,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
    ple_layer_ids=(2,),
    ple_conv_kernel_size=4,
    ple_embed_dim=2048,
    ngram_size=3,
    vocab_size=1024,
    eos_token_id=1023,
    max_context=max_context,
  )

  SCRATCH.mkdir(parents=True, exist_ok=True)
  ple_bin = SCRATCH / f"batch4l_ple_{seed}_{os.getpid()}.bin"
  sizes = [251] * 16
  offsets = [i * 251 for i in range(16)]
  total_rows = sum(sizes)
  ple_vals = (rng.standard_normal((total_rows, 128)) * 0.1).astype(np.float32)
  p8_w, p8_s = quantize_mxfp8_np(ple_vals)
  ple_raw = np.concatenate([p8_w, p8_s], axis=-1).tobytes()
  pad = (-len(ple_raw)) % 4096
  ple_bin.write_bytes(ple_raw + b"\x00" * pad)
  fd_ev = os.open(str(ple_bin), os.O_RDONLY)
  try:
    os.fsync(fd_ev)
    os.posix_fadvise(fd_ev, 0, 0, os.POSIX_FADV_DONTNEED)
  finally:
    os.close(fd_ev)

  ple_meta = {
    "bin_file": ple_bin.name,
    "fmt": "mxfp8",
    "row_bytes": 132,
    "row_dim": 128,
    "eos": cfg.eos_token_id,
    "multipliers": [23703573157769, 20109073645365, 8052911324071],
    "sizes": sizes,
    "offsets": offsets,
    "total_rows": total_rows,
  }
  ple_storage = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)

  embed_f32 = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.05).astype(np.float32)
  embed_u16 = (embed_f32.view(np.uint32) >> 16).astype(np.uint16)

  final_hc = _hc_w(rng, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank, has_inject=False)
  lm_bf16 = _bf16_t(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.03)
  lm_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)

  D = cfg.hidden_size
  conv_dim = cfg.linear_num_key_heads * 256 + cfg.linear_num_value_heads * 128
  v_dim = cfg.linear_num_value_heads * 128
  h_v = cfg.linear_num_value_heads
  layers: list[DecoderLayerWeights] = []
  for i in range(cfg.num_hidden_layers):
    ltype = cfg.layer_types[i]
    attn_hc = _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, has_inject=True)
    mlp_hc = _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, has_inject=True)
    gdn_w = None
    qsa_w = None
    if ltype == "linear_attention":
      gdn_w = GDNWeights(
        in_proj_qkv=_mxfp8_w(rng, conv_dim, D),
        in_proj_z=_mxfp8_w(rng, v_dim, D),
        in_proj_b=_mxfp8_w(rng, h_v, D),
        in_proj_a=_mxfp8_w(rng, h_v, D),
        out_proj=_mxfp8_w(rng, D, v_dim),
        conv1d=Tensor((rng.standard_normal((conv_dim, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
        neg_exp_a=Tensor((-np.exp(rng.standard_normal((h_v,)) * 0.2 - 1.0)).astype(np.float32), device="CUDA").realize(),
        dt_bias=Tensor((rng.standard_normal((h_v,)) * 0.1).astype(np.float32), device="CUDA").realize(),
        norm_w=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      )
    else:
      qsa_w = QSAWeights(
        q_proj=_mxfp8_w(rng, cfg.num_attention_heads * 2 * cfg.head_dim, D),
        k_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
        v_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
        idx_qk_proj=_mxfp8_w(rng, (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, D),
        o_proj=_mxfp8_w(rng, D, cfg.num_attention_heads * cfg.head_dim),
        q_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        k_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_q_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_k_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      )
    ple_w = None
    if (i + 1) in cfg.ple_layer_ids:
      I_hc = cfg.hc_count * D
      ple_w = PLEWeights(
        key_proj=_bf16_t(rng.standard_normal((I_hc, cfg.ple_embed_dim)) * 0.03),
        value_proj=_bf16_t(rng.standard_normal((D, cfg.ple_embed_dim)) * 0.03),
        norm_key=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        norm_query=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        norm_conv=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        conv1d=Tensor((rng.standard_normal((I_hc, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
      )
    moe_w = MoEWeights(
      router_w=_bf16_t(rng.standard_normal((cfg.num_experts, D)) * 0.05),
      sh_gate_inp=_bf16_t(rng.standard_normal((1, D)) * 0.05),
      gate_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      up_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      down_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, D, cfg.moe_intermediate_size),
      sh_gate=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_up=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_down=_mxfp8_w(rng, D, cfg.shared_expert_intermediate_size),
    )
    layers.append(DecoderLayerWeights(
      layer_type=ltype, attn_hc=attn_hc, mlp_hc=mlp_hc, moe=moe_w, gdn=gdn_w, qsa=qsa_w, ple=ple_w,
    ))

  mtp_w: MTPWeights | None = None
  if with_mtp:
    mtp_qsa = QSAWeights(
      q_proj=_mxfp8_w(rng, cfg.num_attention_heads * 2 * cfg.head_dim, D),
      k_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
      v_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
      idx_qk_proj=_mxfp8_w(rng, (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, D),
      o_proj=_mxfp8_w(rng, D, cfg.num_attention_heads * cfg.head_dim),
      q_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      k_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      idx_q_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      idx_k_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
    )
    mtp_moe = MoEWeights(
      router_w=_bf16_t(rng.standard_normal((cfg.num_experts, D)) * 0.05),
      sh_gate_inp=_bf16_t(rng.standard_normal((1, D)) * 0.05),
      gate_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      up_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      down_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, D, cfg.moe_intermediate_size),
      sh_gate=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_up=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_down=_mxfp8_w(rng, D, cfg.shared_expert_intermediate_size),
    )
    mtp_w = MTPWeights(
      pre_fc_norm_embedding=Tensor((rng.standard_normal((D,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      pre_fc_norm_hidden=Tensor((rng.standard_normal((cfg.hc_count * D,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      fc_embedding=_bf16_t(rng.standard_normal((D, D)) * 0.03),
      fc_hidden=_bf16_t(rng.standard_normal((D, D)) * 0.03),
      layer=DecoderLayerWeights(
        "full_attention",
        _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, True),
        _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, True),
        mtp_moe,
        qsa=mtp_qsa,
      ),
      final_hc=_hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, has_inject=False),
    )

  model = Qwen4TinygradModel(
    cfg=cfg,
    embed_tokens_bf16=embed_u16,
    layers=layers,
    final_hc=final_hc,
    lm_head_bf16x=lm_bf16x,
    lm_head_bf16_fallback=None,
    ple_storage=ple_storage,
    ple_meta=ple_meta,
    device="CUDA",
    use_cuda_graph=True,
    prefill_chunk_size=prefill_chunk,
    mtp=mtp_w,
    mtp_k=mtp_k,
  )
  return model, ple_bin


class TestBatchMultiwayQwen4(unittest.TestCase):
  def test_01_b4_heterogeneous_slot_prefill_and_decode_parity_vs_b1(self):
    model, ple_bin = _build_synthetic_4l(seed=2027, max_context=128, prefill_chunk=64)
    try:
      # Heterogeneous lengths: < budget (5), > budget (11), multi-block (20), > chunk_size=64 (70)
      prompts = [
        [11, 22, 33, 44, 55],
        [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77],
        [100 + i * 7 for i in range(20)],
        [200 + (i * 13) % 700 for i in range(70)],
      ]
      n_dec = 10

      # 1. Ground truth: B=1 independent runs (prefill + decode logits & tokens)
      ref_pf_logits: list[np.ndarray] = []
      ref_dec_toks: list[list[int]] = []
      ref_dec_logits: list[list[np.ndarray]] = []
      for p in prompts:
        lg0 = model.forward_tokens([p], reset=True).numpy()[0].copy()
        ref_pf_logits.append(lg0)
        cur = int(np.argmax(lg0))
        toks = [cur]
        lgs = []
        for _ in range(n_dec):
          lg = model.forward_tokens([[cur]], reset=False).numpy()[0].copy()
          lgs.append(lg)
          cur = int(np.argmax(lg))
          toks.append(cur)
        ref_dec_toks.append(toks)
        ref_dec_logits.append(lgs)

      # 2. Multi-way B=4 slot-targeted prefill + captured overlapped B=4 batched decode
      model.reset(batch_size=4)
      cur_toks = []
      for b, p in enumerate(prompts):
        lg_b = model.prefill_slot(b, p, reset_slot=True).numpy()[0].copy()
        cos_pf = _cos(lg_b, ref_pf_logits[b])
        diff_pf = float(np.max(np.abs(lg_b - ref_pf_logits[b])))
        self.assertGreaterEqual(cos_pf, 0.99999, f"slot {b} prefill cos={cos_pf} diff={diff_pf}")
        self.assertLessEqual(diff_pf, 2e-3, f"slot {b} prefill diff={diff_pf}")
        tok_b = int(np.argmax(lg_b))
        self.assertEqual(tok_b, ref_dec_toks[b][0], f"slot {b} prefill argmax mismatch")
        cur_toks.append(tok_b)

      # Run 10 batched decode steps; deactivate slot 1 after step 5 to test pos_buf[b] < 0 isolation
      for step in range(n_dec):
        active = [True, step < 5, True, True]
        next_toks, lgs_b = model.decode_batch_greedy(cur_toks, active_mask=active, return_logits=True)
        assert lgs_b is not None
        for b in range(4):
          if not active[b]:
            continue
          cos_d = _cos(lgs_b[b], ref_dec_logits[b][step])
          diff_d = float(np.max(np.abs(lgs_b[b] - ref_dec_logits[b][step])))
          self.assertGreaterEqual(cos_d, 0.99999, f"step {step} slot {b} cos={cos_d} diff={diff_d}")
          self.assertLessEqual(diff_d, 5e-3, f"step {step} slot {b} diff={diff_d}")
          self.assertEqual(next_toks[b], ref_dec_toks[b][step + 1], f"step {step} slot {b} tok mismatch")
          cur_toks[b] = next_toks[b]

      # Verify dual-stage overlapped batch CUDA Graph was captured
      self.assertIn(4, model._compact_decode_runners)
      b4_runner = model._compact_decode_runners[4][0]
      self.assertTrue(b4_runner.is_captured)
      self.assertGreater(b4_runner.num_graph_nodes_pre, 0)
      self.assertGreater(b4_runner.num_graph_nodes_post, 0)
      # Verify inactive slot 1 position did not advance after step 5
      self.assertEqual(model.seq_positions[1], len(prompts[1]) + 5)
      self.assertEqual(model.seq_positions[0], len(prompts[0]) + n_dec)
      self.assertEqual(model.seq_positions[3], len(prompts[3]) + n_dec)
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_02_generate_batch_greedy_b2_and_b8_exact_parity(self):
    model, ple_bin = _build_synthetic_4l(seed=2028, max_context=96, prefill_chunk=32)
    try:
      prompts_8 = [
        [3 + b * 17 + i * 5 for i in range(6 + (b * 3) % 15)]
        for b in range(8)
      ]
      # Reference B=1
      ref_seqs = []
      for p in prompts_8:
        r = model.generate_greedy(p, max_new_tokens=10, stop_ids=set())
        ref_seqs.append(r["tokens"])

      for B in (2, 8):
        res = model.generate_batch_greedy(prompts_8[:B], max_new_tokens=10, ignore_eos=True)
        self.assertEqual(res["batch_size"], B)
        for b in range(B):
          self.assertEqual(res["tokens"][b], ref_seqs[b], f"B={B} slot={b} token sequence mismatch")
        self.assertGreater(res["graph_nodes_pre"], 0)
        self.assertGreater(res["graph_nodes_post"], 0)
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_03_1m_context_qsa_batch_per_slot_pos_u64_recall(self):
    """Verify B=2 per_slot_pos QSA indexer + FlashDecode at MAX_CTX=1,048,576 (u64 indexing > 2^31)."""
    B = 2
    MAX_CTX = 1_048_576
    CR = 4
    MAX_BLKS = MAX_CTX // CR
    H_Q, H_KV, HD, IDX_H, IDX_HD, BUDGET = 16, 2, 256, 4, 128, 2048

    rng = np.random.default_rng(99)
    # 2 * 2 * 1M * 256 * 2B = 2 GiB each K & V -> 4 GiB total (slot 1 offsets exceed 2^30 elements!)
    kv_k = Tensor.zeros(B, H_KV, MAX_CTX, HD, dtype=dtypes.float16, device="CUDA").realize()
    kv_v = Tensor.zeros(B, H_KV, MAX_CTX, HD, dtype=dtypes.float16, device="CUDA").realize()
    blks = Tensor.zeros(B, MAX_BLKS, IDX_HD, dtype=dtypes.float16, device="CUDA").realize()

    blks_np = rng.normal(0.0, 0.04, size=(B, MAX_BLKS, IDX_HD)).astype(np.float16)
    q_dirs = []
    v_sigs = []
    k_sigs = []
    slot_needles = [[19, 131072, 262139], [23, 65535, 131060]]
    slot_pos = [1_048_570, 524_280]
    kv_k_np = np.zeros((B, H_KV, MAX_CTX, HD), dtype=np.float16)
    kv_v_np = np.zeros((B, H_KV, MAX_CTX, HD), dtype=np.float16)

    for b in range(B):
      qd = rng.normal(0.0, 1.0, size=(IDX_HD,)).astype(np.float32)
      qd /= np.linalg.norm(qd)
      q_dirs.append(qd)
      ks = rng.normal(0.0, 1.0, size=(HD,)).astype(np.float32)
      ks /= np.linalg.norm(ks)
      k_sigs.append(ks)
      vs = rng.normal(0.0, 1.0, size=(HD,)).astype(np.float32)
      v_sigs.append(vs)
      for rank, nb in enumerate(slot_needles[b]):
        blks_np[b, nb] = (qd * (12.0 - rank)).astype(np.float16)
      # Place K/V signal at the deepest needle block for each slot
      p_sig = slot_needles[b][-1] * CR
      kv_k_np[b, :, p_sig, :] = (ks * 5.0).astype(np.float16)
      kv_v_np[b, :, p_sig, :] = vs.astype(np.float16)

    blks.assign(Tensor(blks_np, device="CUDA")).realize()
    kv_k.assign(Tensor(kv_k_np, device="CUDA")).realize()
    kv_v.assign(Tensor(kv_v_np, device="CUDA")).realize()

    iq = Tensor(np.stack([np.tile(q_dirs[b][None, None, :], (1, IDX_H, 1)) for b in range(B)], axis=0), device="CUDA").realize()
    q = Tensor(np.stack([np.tile(k_sigs[b][None, None, :], (1, H_Q, 1)) for b in range(B)], axis=0), device="CUDA").realize()
    gate = Tensor.zeros(B, 1, H_Q, HD, dtype=dtypes.float32, device="CUDA").realize()
    pb = Tensor(np.array(slot_pos, dtype=np.int32), device="CUDA").realize()

    sb, sm = cuda_qsa_indexer_topk(iq, blks, pb, BUDGET, CR, IDX_H, IDX_HD, per_slot_pos=True)
    out = cuda_qsa_flash_attn(q, gate, kv_k, kv_v, sb, sm, pb, H_Q, H_KV, HD, CR, BUDGET // CR, per_slot_pos=True)
    Tensor.realize(sb, sm, out)
    sb_np = sb.numpy()
    out_np = out.numpy().reshape(B, H_Q, HD)

    for b in range(B):
      sel_set = set(sb_np[b].tolist())
      self.assertEqual(len(sel_set), 512)
      for nb in slot_needles[b]:
        self.assertIn(nb, sel_set, f"slot {b} missed 1M needle blk {nb}")
      self.assertGreater(_cos(out_np[b, 0], v_sigs[b] * 0.5), 0.9999)

    # Also test inactive slot 1 (pos = -1) produces exact zeros without affecting slot 0
    pb_inact = Tensor(np.array([slot_pos[0], -1], dtype=np.int32), device="CUDA").realize()
    sb2, sm2 = cuda_qsa_indexer_topk(iq, blks, pb_inact, BUDGET, CR, IDX_H, IDX_HD, per_slot_pos=True)
    out2 = cuda_qsa_flash_attn(q, gate, kv_k, kv_v, sb2, sm2, pb_inact, H_Q, H_KV, HD, CR, BUDGET // CR, per_slot_pos=True)
    Tensor.realize(sb2, sm2, out2)
    out2_np = out2.numpy().reshape(B, H_Q, HD)
    self.assertGreater(_cos(out2_np[0, 0], v_sigs[0] * 0.5), 0.9999)
    self.assertEqual(float(np.max(np.abs(out2_np[1]))), 0.0)

    # Also verify batch_meta=True at 1M context with swapped slot mapping [1, 0]
    bm_meta = Tensor(np.array([[slot_pos[1], 1, 1, 0], [slot_pos[0], 1, 0, 0]], dtype=np.int32), device="CUDA").realize()
    iq_swap = Tensor(np.stack([np.tile(q_dirs[b][None, None, :], (1, IDX_H, 1)) for b in (1, 0)], axis=0), device="CUDA").realize()
    q_swap = Tensor(np.stack([np.tile(k_sigs[b][None, None, :], (1, H_Q, 1)) for b in (1, 0)], axis=0), device="CUDA").realize()
    sb_bm, sm_bm = cuda_qsa_indexer_topk(iq_swap, blks, bm_meta, BUDGET, CR, IDX_H, IDX_HD, batch_meta=True)
    out_bm = cuda_qsa_flash_attn(q_swap, gate, kv_k, kv_v, sb_bm, sm_bm, bm_meta, H_Q, H_KV, HD, CR, BUDGET // CR, batch_meta=True)
    Tensor.realize(sb_bm, sm_bm, out_bm)
    out_bm_np = out_bm.numpy().reshape(B, H_Q, HD)
    self.assertGreater(_cos(out_bm_np[0, 0], v_sigs[1] * 0.5), 0.9999)
    self.assertGreater(_cos(out_bm_np[1, 0], v_sigs[0] * 0.5), 0.9999)

  def test_04_prefill_slot_overlong_preserves_state_and_b2_to_b1_switch(self):
    """Regression for review findings: overlong prompt must not wipe active slot; B=2 -> generate_greedy works."""
    model, ple_bin = _build_synthetic_4l(seed=2029, max_context=32, prefill_chunk=16)
    try:
      model.reset(batch_size=2)
      model.prefill_slot(0, [8], reset_slot=True)
      self.assertEqual(model.seq_positions[0], 1)
      self.assertEqual(model.token_histories[0], [8])
      with self.assertRaises(AssertionError):
        model.prefill_slot(0, list(range(1, 35)), reset_slot=True)
      self.assertEqual(model.seq_positions[0], 1)
      self.assertEqual(model.token_histories[0], [8])
      self.assertEqual(model.seq_pos, 1)

      p0 = [11, 22, 33, 44, 55]
      p1 = [9, 18, 27, 36, 45, 54]
      res_b2 = model.generate_batch_greedy([p0, p1], max_new_tokens=6, ignore_eos=True)
      self.assertEqual(model.batch_size, 2)
      res_b1 = model.generate_greedy(p0, max_new_tokens=6, stop_ids=set())
      self.assertEqual(model.batch_size, 1)
      self.assertEqual(res_b1["tokens"], res_b2["tokens"][0])
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_05_hybrid_b4_mtp_to_batch_to_single_slot_exact_parity(self):
    """Verify batch_size=4 + enable_mtp=True: B=1 MTP -> B=2..4 batch -> B=1 slot>0 + sampling + cancel."""
    model, ple_bin = _build_synthetic_4l(seed=2030, max_context=128, prefill_chunk=32, with_mtp=True, mtp_k=2)
    try:
      p0 = [11, 22, 33, 44, 55, 66, 77, 88, 99]
      p1 = [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77]

      ref0 = model.generate_greedy(p0, max_new_tokens=16, stop_ids=set())["tokens"]
      ref1 = model.generate_greedy(p1, max_new_tokens=12, stop_ids=set())["tokens"]

      model.reset(batch_size=4)
      self.assertEqual(model.batch_size, 4)

      # Phase A: Single active request on slot 0 using B=1 + MTP(K=2)
      lg0 = model.prefill_slot(0, p0, reset_slot=True, sync_mtp=True).numpy()[0]
      tok0 = int(np.argmax(lg0))
      seq0 = [tok0]
      model.seed_mtp(tok0)
      for _ in range(3):
        emitted, _n_acc, _timing = model.mtp_decode_step()
        seq0.extend(emitted)
        if len(seq0) >= 8:
          break
      self.assertEqual(seq0, ref0[:len(seq0)], "Phase A (B=1 MTP inside batch_size=4) mismatch")

      # Phase B: Second request arrives -> private MTP rollback slots let slot 0 stay MTP-active during prefill_slot(1),
      # then decode_batch_greedy auto-syncs slot 0 out of MTP into canonical base slot 0 for B=4 batch decode.
      lg1 = model.prefill_slot(1, p1, reset_slot=True).numpy()[0]
      tok1 = int(np.argmax(lg1))
      seq1 = [tok1]
      self.assertTrue(model._mtp_active)
      self.assertEqual(model.seq_positions[0], len(p0) + len(seq0) - 1)
      self.assertEqual(model.seq_positions[1], len(p1))

      cur_toks = [seq0[-1], seq1[-1], 0, 0]
      for _ in range(4):
        nxt, _ = model.decode_batch_greedy(cur_toks, active_mask=[True, True, False, False], return_logits=False)
        seq0.append(nxt[0])
        seq1.append(nxt[1])
        cur_toks[0] = nxt[0]
        cur_toks[1] = nxt[1]
      self.assertFalse(model._mtp_active)
      self.assertEqual(seq0, ref0[:len(seq0)], "Phase B (slot 0 after MTP->batch transition) mismatch")
      self.assertEqual(seq1, ref1[:len(seq1)], "Phase B (slot 1 during batch) mismatch")

      # Phase C: Slot 0 finishes, only slot 1 remains -> single-slot B=1 decode_slot_step(1, ...)
      while len(seq1) < len(ref1):
        nxt1, _ = model.decode_slot_step(1, cur_toks[1], return_logits=False)
        seq1.append(nxt1)
        cur_toks[1] = nxt1
      self.assertEqual(seq1, ref1, "Phase C (slot 1 after batch->single-slot transition) mismatch")

      # Phase D: Lossless speculative sampling (temperature > 0) + PrefillCancelledError check
      lg0s = model.prefill_slot(0, p0, reset_slot=True, sync_mtp=True).numpy()[0]
      rng_s = np.random.default_rng(1234)
      t0s = sample_logits(lg0s, temperature=0.8, top_p=0.95, top_k=20, rng=rng_s)
      model.seed_mtp(t0s)
      em_s, n_acc_s, _ = model.mtp_decode_step(temperature=0.8, top_p=0.95, top_k=20, rng=rng_s)
      self.assertEqual(len(em_s), n_acc_s + 1)
      self.assertTrue(all(0 <= t < model.cfg.vocab_size for t in em_s))

      checks = {"n": 0}
      def _cancel_second_chunk() -> bool:
        checks["n"] += 1
        return checks["n"] >= 2
      with self.assertRaises(PrefillCancelledError):
        model.prefill_slot(2, list(range(1, 70)), reset_slot=True, cancel_check=_cancel_second_chunk)
      self.assertEqual(model.seq_positions[2], 0)
      self.assertEqual(model.token_histories[2], [])
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_06_multiway_batched_mtp_dynamic_transitions_and_topk_sampling(self):
    """Verify B=1 <-> B=2 <-> B=4 Batched MTP(K=2) exact token parity, GPU Top-64 sampling, and compact B=2 decode."""
    model, ple_bin = _build_synthetic_4l(seed=2031, max_context=128, prefill_chunk=32, with_mtp=True, mtp_k=2)
    try:
      prompts = [
        [11, 22, 33, 44, 55, 66, 77],
        [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91],
        [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
        [13, 26, 39, 52, 65, 78, 91, 104, 117, 130, 143],
      ]
      refs = [model.generate_greedy(p, max_new_tokens=28, stop_ids=set())["tokens"] for p in prompts]

      model.reset(batch_size=4)
      seqs: dict[int, list[int]] = {}

      def _admit_mtp(slot: int) -> None:
        lg = model.prefill_slot(slot, prompts[slot], reset_slot=True, sync_mtp=True).numpy()[0]
        ft = int(np.argmax(lg))
        seqs[slot] = [ft]
        model.seed_mtp_slot(slot, ft)

      # Phase 1: B=1 MTP on slot 0
      _admit_mtp(0)
      for _ in range(3):
        em, _, _ = model.mtp_decode_batch_step([0])
        seqs[0].extend(em[0])

      # Phase 2: B=2 MTP on non-contiguous slots [0, 2]
      _admit_mtp(2)
      for _ in range(4):
        em, _, _ = model.mtp_decode_batch_step([0, 2])
        for s in (0, 2):
          seqs[s].extend(em[s])

      # Phase 3: B=4 MTP on all slots [0, 1, 2, 3]
      _admit_mtp(1)
      _admit_mtp(3)
      for _ in range(4):
        em, _, _ = model.mtp_decode_batch_step([0, 1, 2, 3])
        for s in (0, 1, 2, 3):
          seqs[s].extend(em[s])

      # Phase 4: B=3 MTP on [1, 2, 3] (inactive padded row in B_eff=4 graph)
      for _ in range(2):
        em, _, _ = model.mtp_decode_batch_step([1, 2, 3])
        for s in (1, 2, 3):
          seqs[s].extend(em[s])

      # Phase 5: B=2 MTP on [1, 3]
      for _ in range(2):
        em, _, _ = model.mtp_decode_batch_step([1, 3])
        for s in (1, 3):
          seqs[s].extend(em[s])

      # Phase 6: B=1 MTP on slot 3 alone
      for _ in range(2):
        em, _, _ = model.mtp_decode_batch_step([3])
        seqs[3].extend(em[3])

      for s in range(4):
        self.assertGreaterEqual(len(seqs[s]), 8)
        self.assertEqual(seqs[s], refs[s][:len(seqs[s])], f"Batched MTP parity mismatch on slot {s}")

      # Verify all 3 Batched MTP CUDA graphs (B=1, 2, 4) were captured
      for b_eff in (1, 2, 4):
        self.assertIn(b_eff, model._batch_mtp_runners)
        self.assertTrue(model._batch_mtp_runners[b_eff][0].is_captured, f"B_eff={b_eff} MTP graph not captured")

      # Phase 7: Compact B=2 decode graph on non-contiguous slots [1, 3] after syncing out of MTP
      for _ in range(4):
        nt, (tv, ti), _ = model.decode_slots_batch_step([1, 3], [seqs[1][-1], seqs[3][-1]], return_logits=False)
        self.assertEqual(tv.shape, (2, 64))
        self.assertEqual(ti.shape, (2, 64))
        self.assertEqual(int(ti[0, 0]), nt[0])
        self.assertEqual(int(ti[1, 0]), nt[1])
        seqs[1].append(nt[0])
        seqs[3].append(nt[1])
      self.assertEqual(seqs[1], refs[1][:len(seqs[1])], "Compact B=2 decode mismatch on slot 1")
      self.assertEqual(seqs[3], refs[3][:len(seqs[3])], "Compact B=2 decode mismatch on slot 3")
      self.assertTrue(model._compact_decode_runners[2][0].is_captured)

      # Phase 8: GPU Top-64 speculative & compact-decode sampling vs full-logits sampling exact bit-identity
      from model_qwen4 import _filtered_distribution, sample_from_topk

      model.reset(batch_size=4)
      for s in (0, 1):
        lg = model.prefill_slot(s, prompts[s], reset_slot=True, sync_mtp=True).numpy()[0]
        model.seed_mtp_slot(s, int(np.argmax(lg)))

      # Compact decode GPU Top-64 vs full-logits exact identity across 20 RNG seeds (both top_p<1 and top_p=1.0)
      _, (tv_c, ti_c), lg_c = model.decode_slots_batch_step([0, 1], [5, 7], return_logits=True)
      assert lg_c is not None
      for top_p_val in (0.95, 1.0):
        for seed_i in range(20):
          for r in (0, 1):
            t_gpu = sample_from_topk(
              tv_c[r], ti_c[r], temperature=0.6, top_p=top_p_val, top_k=20, min_p=0.02, rng=np.random.default_rng(100 + seed_i),
            )
            t_ref = sample_logits(
              lg_c[r], temperature=0.6, top_p=top_p_val, top_k=20, min_p=0.02, rng=np.random.default_rng(100 + seed_i),
            )
            self.assertEqual(
              t_gpu, t_ref, f"Compact decode GPU Top-64 != full-logits at top_p={top_p_val} seed={seed_i} row={r}",
            )

      # Re-seed MTP on slots [0, 1] and verify speculative rejection sampling matches full-logits bit-for-bit
      model.reset(batch_size=4)
      for s in (0, 1):
        lg = model.prefill_slot(s, prompts[s], reset_slot=True, sync_mtp=True).numpy()[0]
        model.seed_mtp_slot(s, int(np.argmax(lg)))
      cfg_s = {
        0: {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 777},
        1: {"temperature": 0.6, "top_p": 0.9, "top_k": 16, "min_p": 0.0, "seed": 888},
      }
      p_topk = {
        s: {
          "temperature": c["temperature"], "top_p": c["top_p"], "top_k": c["top_k"], "min_p": c["min_p"],
          "rng": np.random.default_rng(c["seed"]),
        }
        for s, c in cfg_s.items()
      }
      em_topk, acc_topk, _ = model.mtp_decode_batch_step([0, 1], params_by_slot=p_topk)
      runner2 = model._batch_mtp_runners[2][0]
      cand_last = runner2._h_cand.copy()
      v_lgs_full = runner2.read_vlogits()
      for r, s in enumerate((0, 1)):
        c = cfg_s[s]
        rng_ref = np.random.default_rng(c["seed"])
        n_acc_ref = 0
        em_ref: list[int] = []
        rejected = False
        for k in range(model.mtp_k):
          d_id = int(cand_last[r, k + 1])
          idx_k, probs_k = _filtered_distribution(
            v_lgs_full[r, k], temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"], min_p=c["min_p"],
          )
          pos_arr = np.flatnonzero(idx_k == d_id)
          p_d = float(probs_k[pos_arr[0]]) if pos_arr.size > 0 else 0.0
          if float(rng_ref.random()) < p_d:
            em_ref.append(d_id)
            n_acc_ref += 1
          else:
            if pos_arr.size > 0:
              probs_k = probs_k.copy()
              probs_k[pos_arr[0]] = 0.0
              s_rem = float(np.sum(probs_k))
              if s_rem > 1e-12:
                probs_k /= s_rem
              else:
                probs_k[pos_arr[0]] = 1.0
            em_ref.append(int(idx_k[int(rng_ref.choice(idx_k.size, p=probs_k))]))
            rejected = True
            break
        if not rejected:
          em_ref.append(sample_logits(
            v_lgs_full[r, model.mtp_k], temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"],
            min_p=c["min_p"], rng=rng_ref,
          ))
        self.assertEqual(acc_topk[s], n_acc_ref, f"MTP Top-64 n_acc mismatch on slot {s}")
        self.assertEqual(em_topk[s], em_ref, f"MTP Top-64 emitted mismatch on slot {s}")
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_07_prefix_checkpoint_cache_and_chunked_prefill_exact_parity(self):
    """Verify PrefixCheckpointCache at non-4-aligned pos + chunked prefill interleaving exact target+MTP parity."""
    from model_qwen4 import PrefixCheckpointCache

    model, ple_bin = _build_synthetic_4l(seed=2032, max_context=128, prefill_chunk=16, with_mtp=True, mtp_k=2)
    try:
      prefix = [5 + (i * 11) % 200 for i in range(23)]  # 23 % 4 == 3 (tests idx_k_ring tail + mtp_idx_k_ring tail!)
      suffix = [3 + (i * 17) % 200 for i in range(21)]  # 21 > prefill_chunk=16 (tests multi-chunk interleaved prefill!)
      full_prompt = prefix + suffix
      other_prompt = [9, 18, 27, 36, 45, 54, 63, 72]

      # Cold reference (full prefill + MTP decode)
      model.reset(batch_size=4)
      ref_lg_full = model.prefill_slot(0, full_prompt, reset_slot=True, sync_mtp=True).numpy()[0].copy()
      ref_ft_full = int(np.argmax(ref_lg_full))
      model.seed_mtp_slot(0, ref_ft_full)
      ref_mtp_seq = [ref_ft_full]
      for _ in range(4):
        em, _, _ = model.mtp_decode_batch_step([0])
        ref_mtp_seq.extend(em[0])

      # Cold reference for exact-match prefix
      ref_lg_pref = model.prefill_slot(0, prefix, reset_slot=True, sync_mtp=True).numpy()[0].copy()
      ref_ft_pref = int(np.argmax(ref_lg_pref))
      model.seed_mtp_slot(0, ref_ft_pref)
      ref_pref_seq = [ref_ft_pref]
      for _ in range(3):
        em, _, _ = model.mtp_decode_batch_step([0])
        ref_pref_seq.extend(em[0])

      # 1. Capture checkpoint of `prefix` on slot 0 into PrefixCheckpointCache
      cache = PrefixCheckpointCache(max_checkpoints=4, max_bytes=256 * 1024 * 1024)
      model.reset(batch_size=4)
      model.prefill_slot(0, prefix, reset_slot=True, sync_mtp=True)
      ckpt = model.capture_slot_checkpoint(0)
      self.assertTrue(ckpt.has_mtp)
      cache.put(ckpt)

      # Start another active request on slot 1 to test interleaved chunked prefill
      lg1 = model.prefill_slot(1, other_prompt, reset_slot=True, sync_mtp=True).numpy()[0]
      ft1 = int(np.argmax(lg1))
      model.seed_mtp_slot(1, ft1)
      ref1 = model.generate_greedy(other_prompt, max_new_tokens=12, stop_ids=set())["tokens"]
      # Re-establish slot 1 after generate_greedy reset
      model.reset(batch_size=4)
      lg1 = model.prefill_slot(1, other_prompt, reset_slot=True, sync_mtp=True).numpy()[0]
      ft1 = int(np.argmax(lg1))
      seq1 = [ft1]
      model.seed_mtp_slot(1, ft1)

      # 2. Match `full_prompt` -> restore checkpoint onto slot 2 + interleaved chunked prefill of `suffix`
      hit = cache.match(full_prompt, min_prefix=8, require_mtp=True)
      self.assertIsNotNone(hit)
      assert hit is not None
      self.assertEqual(len(hit.tokens), len(prefix))
      rem = full_prompt[len(hit.tokens):]
      model.restore_slot_checkpoint(2, hit, next_token=rem[0], sync_mtp=True)

      off = 0
      logits_t = None
      chunks_run = 0
      while logits_t is None:
        off, logits_t = model.prefill_slot_one_chunk(2, rem, off, reset_slot=False, sync_mtp=True)
        chunks_run += 1
        # Interleave a live MTP decode step on slot 1 between chunks!
        em1, _, _ = model.mtp_decode_batch_step([1])
        seq1.extend(em1[1])
      self.assertGreaterEqual(chunks_run, 2)
      self.assertEqual(seq1, ref1[:len(seq1)], "Interleaved slot 1 corrupted during chunked prefill on slot 2")

      restored_lg = logits_t.numpy()[0]
      cos_pf = _cos(restored_lg, ref_lg_full)
      max_diff = float(np.max(np.abs(restored_lg - ref_lg_full)))
      self.assertGreaterEqual(cos_pf, 0.999999, f"Restored+suffix prefill cos={cos_pf} diff={max_diff}")
      self.assertLessEqual(max_diff, 5e-4, f"Restored+suffix prefill diff={max_diff}")
      ft2 = int(np.argmax(restored_lg))
      self.assertEqual(ft2, ref_ft_full)

      model.seed_mtp_slot(2, ft2)
      restored_seq = [ft2]
      for _ in range(4):
        em2, _, _ = model.mtp_decode_batch_step([2])
        restored_seq.extend(em2[2])
      self.assertEqual(restored_seq, ref_mtp_seq, "Restored+suffix Batched MTP sequence mismatch")

      # 3. Exact 100% prompt match restore on slot 3 (0 prefill tokens!)
      exact_hit = cache.match(prefix, min_prefix=8, require_mtp=True, allow_exact=True)
      self.assertIsNotNone(exact_hit)
      assert exact_hit is not None
      exact_lg_t = model.restore_slot_checkpoint(3, exact_hit, next_token=None, sync_mtp=True)
      assert exact_lg_t is not None
      exact_lg = exact_lg_t.numpy()[0]
      self.assertLessEqual(float(np.max(np.abs(exact_lg - ref_lg_pref))), 1e-5)
      ft3 = int(np.argmax(exact_lg))
      model.seed_mtp_slot(3, ft3)
      exact_seq = [ft3]
      for _ in range(3):
        em3, _, _ = model.mtp_decode_batch_step([3])
        exact_seq.extend(em3[3])
      self.assertEqual(exact_seq, ref_pref_seq, "Exact-match restored MTP sequence mismatch")

      # 4. Multi-flush pinned staging test (force staging buffer smaller than checkpoint) + bit-exact verify
      if model._ckpt_pin_ptr is not None:
        from cuda_runtime import _free_pinned_ptr
        from tinygrad import Device as _Dev
        _free_pinned_ptr(_Dev[model.device], model._ckpt_pin_ptr)
        model._ckpt_pin_ptr = None
        model._ckpt_pin_u8 = None
      model._ckpt_pin_default_bytes = 64 * 1024  # force multi-flush staging across tensors
      model.prefill_slot(0, prefix, reset_slot=True, sync_mtp=True)
      ckpt_mf = model.capture_slot_checkpoint(0)
      for d_a, d_b in (
        (ckpt_mf.gdn_conv, exact_hit.gdn_conv),
        (ckpt_mf.gdn_rec, exact_hit.gdn_rec),
        (ckpt_mf.ple_conv, exact_hit.ple_conv),
        (ckpt_mf.kv_k, exact_hit.kv_k),
        (ckpt_mf.kv_v, exact_hit.kv_v),
        (ckpt_mf.idx_k_blk, exact_hit.idx_k_blk),
        (ckpt_mf.idx_k_ring_tail, exact_hit.idx_k_ring_tail),
      ):
        for li in d_a:
          np.testing.assert_array_equal(d_a[li], d_b[li])
      mf_lg_t = model.restore_slot_checkpoint(3, ckpt_mf, next_token=None, sync_mtp=True)
      assert mf_lg_t is not None
      self.assertEqual(float(np.max(np.abs(mf_lg_t.numpy()[0] - exact_lg))), 0.0)
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()
      self.assertIsNone(model._ckpt_pin_ptr)
      ple_bin.unlink(missing_ok=True)

  def test_08_mrope_window_ckpt_decode_and_max_context_edges(self):
    """Verify windowed mRoPE, post-decode ckpt invalidation, mRoPE ckpt roundtrip, and batch/MTP max_context bounds."""
    from model_qwen4 import PrefixCheckpointCache

    # 1. Windowed mRoPE + lazy expansion + dirty HWM reset + multimodal checkpoint + post-decode invalidation
    model, ple_bin = _build_synthetic_4l(seed=2088, max_context=1024, prefill_chunk=64, with_mtp=True, mtp_k=2)
    try:
      model.reset(batch_size=1)
      writes: list[tuple[int, int]] = []
      orig_write = model._write_rope_segment

      def _spy_write(slot: int, start_pos: int, cos_seg: np.ndarray, sin_seg: np.ndarray) -> None:
        writes.append((int(start_pos), int(cos_seg.shape[0])))
        orig_write(slot, start_pos, cos_seg, sin_seg)

      model._write_rope_segment = _spy_write  # type: ignore[method-assign]
      try:
        prompt_mm = [5 + (i * 7) % 150 for i in range(64)]
        pos_custom = np.arange(64, dtype=np.float64)
        pos_custom[10:20] = 5.0  # image tokens reduce next_rope_pos from 64 to 62 (delta=-2)
        freqs = np.outer(pos_custom, model._inv_freq_f64)
        m_cos = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1).astype(np.float32)
        m_sin = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
        model.prefill_slot(0, prompt_mm, reset_slot=True, sync_mtp=True, mrope_cos=m_cos, mrope_sin=m_sin, next_rope_pos=62)
        # Single initial window write (64 + 512 = 576 rows << max_context=1024)
        self.assertEqual(writes, [(0, 576)])
        self.assertEqual(model._slot_rope_deltas[0], -2)
        rc_now = model.rope_cos.numpy()
        np.testing.assert_allclose(rc_now[64], model._base_rope_cos_np[62], rtol=0, atol=0)

        # Multimodal checkpoint preserves rope_delta + tail mRoPE rows across PrefixCheckpointCache
        ckpt_mm = model.capture_slot_checkpoint(0)
        self.assertEqual(ckpt_mm.rope_delta, -2)
        cache_mm = PrefixCheckpointCache(max_checkpoints=4, max_bytes=256 * 1024 * 1024)
        cache_mm.put(ckpt_mm)
        hit_mm = cache_mm.match(prompt_mm, min_prefix=8, allow_exact=True)
        self.assertIsNotNone(hit_mm)
        assert hit_mm is not None
        self.assertEqual(hit_mm.rope_delta, -2)

        # Continuous decode vs restored checkpoint decode match bit-for-bit
        tok_cont, _ = model.decode_slot_step(0, 42, return_logits=True)
        model.reset(batch_size=1)
        # Reset only wrote dirty HWM rows (576), not full 1024
        self.assertEqual(writes[-1], (0, 576))
        self.assertIsNotNone(model.restore_slot_checkpoint(0, hit_mm, next_token=None, sync_mtp=True))
        np.testing.assert_allclose(model.rope_cos.numpy()[64], model._base_rope_cos_np[62], rtol=0, atol=0)
        tok_rest, _ = model.decode_slot_step(0, 42, return_logits=True)
        self.assertEqual(tok_rest, tok_cont)

        # Post-decode capture invalidates stale last_hyper_x
        ckpt_post_dec = model.capture_slot_checkpoint(0)
        self.assertIsNone(ckpt_post_dec.last_hyper_x)
        # Extending past 576 triggers lazy window growth with delta=-2 shift
        writes.clear()
        model._ensure_slot_rope_ready(0, 600)
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0][0], 576)
        self.assertGreaterEqual(writes[0][0] + writes[0][1], 600)
        np.testing.assert_allclose(model.rope_cos.numpy()[599], model._base_rope_cos_np[597], rtol=0, atol=0)
        model.reset(batch_size=1)
        # Restoring post-decode checkpoint sets state cleanly without stale logits
        self.assertIsNone(model.restore_slot_checkpoint(0, ckpt_post_dec, next_token=None, sync_mtp=True))
        nxt_direct, _ = model.decode_slot_step(0, 77, return_logits=True)
        model.reset(batch_size=1)
        model.prefill_slot(0, prompt_mm, reset_slot=True, sync_mtp=True, mrope_cos=m_cos, mrope_sin=m_sin, next_rope_pos=62)
        model.decode_slot_step(0, 42, return_logits=False)
        nxt_oracle, _ = model.decode_slot_step(0, 77, return_logits=True)
        self.assertEqual(nxt_direct, nxt_oracle)
      finally:
        model._write_rope_segment = orig_write  # type: ignore[method-assign]
    finally:
      model.close()
      ple_bin.unlink(missing_ok=True)

    # 2. generate_batch_greedy handles full slot alongside short slot without max_context AssertionError
    m_bg, p_bg = _build_synthetic_4l(seed=2089, max_context=128, prefill_chunk=64, with_mtp=False)
    try:
      p_full = [10 + (i * 3) % 100 for i in range(128)]
      p_short = [10, 20, 30, 40, 50, 60, 70, 80]
      ref_short = m_bg.generate_greedy(p_short, max_new_tokens=2, stop_ids=set())["tokens"]
      res_bg = m_bg.generate_batch_greedy([p_full, p_short], max_new_tokens=2, stop_ids=set())
      self.assertEqual(len(res_bg["tokens"][0]), 1)
      self.assertEqual(res_bg["tokens"][1], ref_short)
    finally:
      m_bg.close()
      p_bg.unlink(missing_ok=True)

    # 3. generate_mtp falls back to single-token decode when remaining space < t_v
    m_mtp, p_mtp = _build_synthetic_4l(seed=2090, max_context=16, prefill_chunk=16, with_mtp=True, mtp_k=2)
    try:
      prompt_14 = [4 + (i * 5) % 90 for i in range(14)]
      ref_greedy = m_mtp.generate_greedy(prompt_14, max_new_tokens=2, stop_ids=set())["tokens"]
      res_mtp = m_mtp.generate_mtp(prompt_14, max_new_tokens=2, stop_ids=set())
      self.assertEqual(res_mtp["tokens"], ref_greedy)
    finally:
      m_mtp.close()
      p_mtp.unlink(missing_ok=True)

  def test_09_dense_qsa_b4_mtp_0ulp_parity(self):
    """Dense QSA batched MTP at B=4 (BT=12) must match standalone B=1 MTP to 0.0 ULP."""
    m, ple_bin = _build_synthetic_4l(seed=2027, max_context=256, prefill_chunk=128, with_mtp=True)
    m.cfg.indexer_budget = 2048
    try:
      prompts = [list(range(5, 47)), list(range(10, 56)), list(range(20, 62)), list(range(30, 68))]
      alone: dict[int, list[np.ndarray]] = {}
      for s in range(4):
        m.reset(batch_size=4)
        lg = m.prefill_slot(0, prompts[s], reset_slot=True, sync_mtp=True).numpy()[0]
        m.seed_mtp_slot(0, int(np.argmax(lg)))
        steps = []
        for _ in range(10):
          m.mtp_decode_batch_step([0])
          steps.append(m._batch_mtp_runners[1][0].read_vlogits()[0, 0].copy())
        alone[s] = steps

      m.reset(batch_size=4)
      sidx = {s: 0 for s in range(4)}

      def admit(slot: int) -> None:
        lg = m.prefill_slot(slot, prompts[slot], reset_slot=True, sync_mtp=True).numpy()[0]
        m.seed_mtp_slot(slot, int(np.argmax(lg)))

      def run_phase(tag: str, active_sids: list[int], n_steps: int) -> None:
        b_eff = 1 if len(active_sids) == 1 else (2 if len(active_sids) == 2 else 4)
        for st in range(n_steps):
          m.mtp_decode_batch_step(active_sids)
          vl = m._batch_mtp_runners[b_eff][0].read_vlogits()
          for r, s in enumerate(active_sids):
            ma = float(np.max(np.abs(vl[r, 0] - alone[s][sidx[s]])))
            self.assertEqual(ma, 0.0, f"{tag} st={st} slot={s} BT={len(active_sids)*3} diverged max_abs={ma:.3e}")
            sidx[s] += 1

      admit(0)
      run_phase("P1", [0], 3)
      admit(2)
      run_phase("P2", [0, 2], 3)
      admit(1)
      admit(3)
      run_phase("P3", [0, 1, 2, 3], 3)
    finally:
      m.close()
      ple_bin.unlink(missing_ok=True)


if __name__ == "__main__":
  unittest.main(verbosity=2)
