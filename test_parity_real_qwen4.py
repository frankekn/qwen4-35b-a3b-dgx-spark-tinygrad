"""Real-checkpoint parity gate for Qwen4-35B-A3B on DGX Spark (GB10 sm_121a).

Gate 1 (Single-layer real HF BF16 HTTP-Range reference vs Packed CUDA engine):
  - Bit-exact embed_tokens row verification via HTTP Range slice
  - Layer 0: 4-stream HC + GDN (16k32v GROUP=2) + MoE router + active top-8 routed experts + shared expert
  - Layer 1: O_DIRECT MXFP8 PLE + exact 128 HF BF16 n-gram rows via HTTP Range + D=3 causal conv1d
  - Layer 3: 4-stream HC + QSA (16q2kv D=256) + Compressed Indexer (4Q/1K D=128 CR=4)

Gate 2 (Full 40-layer 248,320-vocab logits parity on real prompts):
  - 40L B=1 CUDA Graph vs 40L B=1 Eager
  - 40L Prefill Graph (chunk=1024) vs 40L B=1 Decode
  - 40L B=1 Decode vs 40L MTP(K=2, grouped) Verify (logits + greedy token parity)

Gate 2b (Full 40-layer multi-way Batched MTP, Compact B=2, GPU Top-64, and Prefix Checkpoint Cache parity):
  - 40L Batched MTP(K=2) non-contiguous slot transitions ([0]->[0,2]->[0,1,2,3]->[1,2,3]->[1,3]->[3]) full logits + rollback vs B=1
  - 40L Compact B=2 Decode (batch_meta, slots [1,3]) full logits vs B=1
  - 40L GPU Top-64 sampling vs full-logits sampling exact bit-identity (248,320 vocab)
  - 40L PrefixCheckpointCache restore + suffix vs independent 40L HF BF16 reference (.test_scratch/bf16_ref_40l.npz) & long pos > 2048

Gate 2c (requires QWEN4_DFLASH2_DIR): FP16 KV tree verification vs single-slot greedy decode.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import unittest

import numpy as np
from tinygrad import Tensor, dtypes

from checkpoint import QWEN4_35B_A3B, Shard, fetch_json
from cuda_kernels_qwen4 import cuda_bf16_linear
from model_qwen4 import (
  PrefixCheckpointCache,
  Qwen4TinygradModel,
  _filtered_distribution,
  load_qwen4_packed,
  sample_from_topk,
  sample_logits,
)
from ple_nvme import batch_row_ids, count_resident_pages
from tokenizer_qwen4 import load_qwen4_tokenizer


PACKED_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-35b-a3b/packed"))
PLE_DIR = Path(os.environ["QWEN4_PLE_DIR"]) if os.environ.get("QWEN4_PLE_DIR") else PACKED_DIR


def _cos(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _bf16_bytes_to_f64(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  f32 = (u16.astype(np.uint32) << 16).view(np.float32)
  return f32.reshape(shape).astype(np.float64)


def _rmsnorm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
  return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _apply_partial_rope_f64(x: np.ndarray, pos_ids: np.ndarray, rope_dim: int, theta: float) -> np.ndarray:
  # x: [..., D], pos_ids broadcastable to x.shape[:-1]
  half = rope_dim // 2
  inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
  freqs = pos_ids[..., None].astype(np.float64) * inv_freq
  cos_f = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1)
  sin_f = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1)
  out = x.copy()
  xr = x[..., :rope_dim]
  rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
  out[..., :rope_dim] = xr * cos_f + rot * sin_f
  return out


def _hc_pre_f64(hx: np.ndarray, norm_w: np.ndarray, down_w: np.ndarray, up_w: np.ndarray,
                inj_w: np.ndarray | None, hc_count: int, hidden: int, eps: float) -> tuple[np.ndarray, np.ndarray | None]:
  T = hx.shape[0]
  hx_g = hx.reshape(T, hc_count, hidden)
  xn = (hx_g / np.sqrt(np.mean(hx_g * hx_g, axis=-1, keepdims=True) + eps)).reshape(T, hc_count * hidden) * norm_w
  d_out = (xn @ down_w.T) / float(hc_count)
  d_silu = d_out / (1.0 + np.exp(-d_out))
  u_sig = 1.0 / (1.0 + np.exp(-(d_silu @ up_w.T)))
  mixed = np.mean(u_sig.reshape(T, hc_count, hidden) * xn.reshape(T, hc_count, hidden), axis=1)
  inj = (2.0 / (1.0 + np.exp(-((xn @ inj_w.T) / float(hc_count))))) if inj_w is not None else None
  return mixed, inj


def _hc_inject_f64(hx: np.ndarray, sub: np.ndarray, inj: np.ndarray, hc_count: int, hidden: int) -> np.ndarray:
  return hx + (sub[:, None, :] * inj[:, :, None]).reshape(hx.shape[0], hc_count * hidden)


class _HFRangeClient:
  """Zero-download HTTP Range reader for raw BF16/F32 tensors from Qwen/Qwen4-35B-A3B."""

  def __init__(self) -> None:
    idx = fetch_json("model.safetensors.index.json", checkpoint=QWEN4_35B_A3B)
    self.wmap: dict[str, str] = idx["weight_map"]
    self._shards: dict[str, Shard] = {}

  def shard(self, tensor_name: str) -> Shard:
    sh_name = self.wmap[tensor_name]
    sh = self._shards.get(sh_name)
    if sh is None:
      sh = Shard(sh_name, checkpoint=QWEN4_35B_A3B)
      self._shards[sh_name] = sh
    return sh

  def tensor_f64(self, name: str, add_one: bool = False) -> np.ndarray:
    sh = self.shard(name)
    meta = sh.tensor_meta(name)
    raw = sh.tensor_bytes(name)
    shape = tuple(int(x) for x in meta["shape"])
    dt = meta["dtype"]
    if dt == "BF16":
      arr = _bf16_bytes_to_f64(raw, shape)
    elif dt == "F32":
      arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float64)
    else:
      raise ValueError(f"Unsupported HF dtype {dt} for {name}")
    return (arr + 1.0) if add_one else arr

  def slice_bf16_f64(self, name: str, byte_offset: int, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = 1
    for d in shape:
      n_elems *= d
    raw = self.shard(name).tensor_slice(name, byte_offset, n_elems * 2)
    return _bf16_bytes_to_f64(raw, shape)


@unittest.skipUnless(
  PACKED_DIR.is_dir() and (PLE_DIR / "ple_packed.json").is_file(),
  f"Packed Qwen4-35B-A3B checkpoint/PLE not present at {PACKED_DIR} / {PLE_DIR} (set QWEN4_MODEL_DIR / QWEN4_PLE_DIR)",
)
class TestParityRealQwen4(unittest.TestCase):
  model: Qwen4TinygradModel
  tok = None

  @classmethod
  def setUpClass(cls) -> None:
    cls.tok = load_qwen4_tokenizer(PACKED_DIR)
    cls.model = load_qwen4_packed(
      PACKED_DIR,
      ple_dir=PLE_DIR,
      max_context=4096,
      ple_cache_mb=2048,
      use_cuda_graph=True,
      prefill_chunk_size=1024,
      enable_mtp=True,
      mtp_k=2,
      draft_lm_head_mode="nvfp4",
      verify_moe_grouped=True,
      verbose=True,
    )

  @classmethod
  def tearDownClass(cls) -> None:
    if getattr(cls, "model", None) is not None:
      cls.model.close()

  def test_01_gate1_real_hf_bf16_single_layers(self) -> None:
    m = self.model
    cfg = m.cfg
    hf = _HFRangeClient()

    en_ids = self.tok.render_messages(
      [{"role": "user", "content": "What is 17 * 23? Answer with the number and one short sentence."}],
      reasoning_effort="off",
      preserve_thinking=True,
    )
    toks = en_ids[:8]
    T = len(toks)
    D = cfg.hidden_size
    HC = cfg.hc_count
    eps = cfg.rms_norm_eps

    # 0. Bit-exact embed_tokens verification vs HF BF16 HTTP Range
    emb_key = "model.language_model.embed_tokens.weight"
    hf_emb = np.stack([hf.slice_bf16_f64(emb_key, tid * D * 2, (D,)) for tid in toks], axis=0)  # [8, 2048]
    pk_emb = m._embed_np(np.asarray([toks], dtype=np.int64))[0].astype(np.float64)
    emb_max_abs = float(np.max(np.abs(pk_emb - hf_emb)))
    print(f"\n[Gate 1] embed_tokens (8 real tokens) vs HF BF16: max_abs={emb_max_abs:.3e}", flush=True)
    self.assertEqual(emb_max_abs, 0.0, "Packed embed_tokens must be bit-exact with HF BF16")

    hx0_ref = np.tile(hf_emb[:, None, :], (1, HC, 1)).reshape(T, HC * D)
    hx0_t = Tensor(hx0_ref.astype(np.float32).reshape(1, T, HC * D), device=m.device).realize()
    pb = Tensor(np.array([0, T, 0, 0], dtype=np.int32), dtype=dtypes.int32, device=m.device).realize()

    # ==========================================================================
    # 1. Layer 0: 4-stream HC + GDN (16k32v GROUP=2) + MoE (256E top-8 + shared)
    # ==========================================================================
    p0 = "model.language_model.layers.0"
    l0 = m.layers[0]
    assert l0.gdn is not None

    # Fetch Layer 0 dense BF16/F32 weights from HF
    a_hc_nw = hf.tensor_f64(f"{p0}.attn_hyper_connection.hc_norm.weight", add_one=True)
    a_hc_dn = hf.tensor_f64(f"{p0}.attn_hyper_connection.input_mix_weight_down.weight")
    a_hc_up = hf.tensor_f64(f"{p0}.attn_hyper_connection.input_mix_weight_up.weight")
    a_hc_in = hf.tensor_f64(f"{p0}.attn_hyper_connection.block_inject_weight.weight")

    gdn_qkv_w = hf.tensor_f64(f"{p0}.linear_attn.in_proj_qkv.weight")
    gdn_z_w = hf.tensor_f64(f"{p0}.linear_attn.in_proj_z.weight")
    gdn_b_w = hf.tensor_f64(f"{p0}.linear_attn.in_proj_b.weight")
    gdn_a_w = hf.tensor_f64(f"{p0}.linear_attn.in_proj_a.weight")
    gdn_out_w = hf.tensor_f64(f"{p0}.linear_attn.out_proj.weight")
    gdn_conv_w = hf.tensor_f64(f"{p0}.linear_attn.conv1d.weight").reshape(-1, cfg.linear_conv_kernel_dim)
    gdn_neg_exp_a = -np.exp(hf.tensor_f64(f"{p0}.linear_attn.A_log"))
    gdn_dt_bias = hf.tensor_f64(f"{p0}.linear_attn.dt_bias", add_one=False)
    gdn_norm_w = hf.tensor_f64(f"{p0}.linear_attn.norm.weight", add_one=False)

    # FP64 Layer 0 Attention HC + GDN reference
    x_gdn_ref, inj_a_ref = _hc_pre_f64(hx0_ref, a_hc_nw, a_hc_dn, a_hc_up, a_hc_in, HC, D, eps)
    assert inj_a_ref is not None
    qkv_ref = x_gdn_ref @ gdn_qkv_w.T  # [T, 8192]
    z_ref = x_gdn_ref @ gdn_z_w.T      # [T, 4096]
    b_ref = x_gdn_ref @ gdn_b_w.T      # [T, 32]
    a_ref = x_gdn_ref @ gdn_a_w.T      # [T, 32]

    H_K, H_V, HD_G = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim
    conv_dim = H_K * 256 + H_V * 128
    conv_st = np.zeros((cfg.linear_conv_kernel_dim - 1, conv_dim), dtype=np.float64)
    gdn_st = np.zeros((H_V, HD_G, HD_G), dtype=np.float64)
    gdn_core_ref = np.zeros((T, H_V * HD_G), dtype=np.float64)
    for t in range(T):
      x_t = qkv_ref[t]
      win = np.vstack([conv_st, x_t[None, :]])
      acc = np.sum(win * gdn_conv_w.T, axis=0)
      c_t = acc / (1.0 + np.exp(-acc))
      conv_st = np.vstack([conv_st[1:], x_t[None, :]])

      q = c_t[:H_K * HD_G].reshape(H_K, HD_G)
      k = c_t[H_K * HD_G:2 * H_K * HD_G].reshape(H_K, HD_G)
      v = c_t[2 * H_K * HD_G:].reshape(H_V, HD_G)
      q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps) / math.sqrt(HD_G)
      k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
      z_t = z_ref[t].reshape(H_V, HD_G)
      for hv in range(H_V):
        hk = hv // (H_V // H_K)
        bt = 1.0 / (1.0 + math.exp(-float(b_ref[t, hv])))
        av = float(a_ref[t, hv] + gdn_dt_bias[hv])
        sp = math.log1p(math.exp(av)) if av < 20.0 else av
        dec = math.exp(float(gdn_neg_exp_a[hv]) * sp)
        gdn_st[hv] *= dec
        kv_mem = gdn_st[hv] @ k[hk]
        delta = (v[hv] - kv_mem) * bt
        gdn_st[hv] += np.outer(delta, k[hk])
        o = gdn_st[hv] @ q[hk]
        o = o / math.sqrt(float(np.mean(o * o)) + eps) * gdn_norm_w
        o = o / (1.0 + np.exp(-z_t[hv]))
        gdn_core_ref[t, hv * HD_G:(hv + 1) * HD_G] = o
    gdn_out_ref = gdn_core_ref @ gdn_out_w.T
    hx_mid_ref = _hc_inject_f64(hx0_ref, gdn_out_ref, inj_a_ref, HC, D)

    # Packed CUDA Engine Layer 0 Attention HC + GDN
    m.reset(1)
    x_gdn_gpu, inj_a_gpu = m._gated_residual_pre(hx0_t, l0.attn_hc, pos_buf=None)
    assert inj_a_gpu is not None
    gdn_out_gpu = m._gdn_forward(0, x_gdn_gpu, l0.gdn, pb, use_pb=False)
    hx_mid_gpu = m._gated_residual_inject(hx0_t, gdn_out_gpu, inj_a_gpu, pos_buf=None)
    Tensor.realize(gdn_out_gpu, hx_mid_gpu)
    cos_gdn = _cos(gdn_out_gpu.numpy()[0], gdn_out_ref)
    print(f"[Gate 1] Layer 0 GDN (MXFP8 vs HF BF16): cos={cos_gdn:.6f}", flush=True)
    self.assertGreaterEqual(cos_gdn, 0.998)

    # Layer 0 MLP HC + MoE Router + Active Top-8 Routed Experts + Shared Expert
    m_hc_nw = hf.tensor_f64(f"{p0}.mlp_hyper_connection.hc_norm.weight", add_one=True)
    m_hc_dn = hf.tensor_f64(f"{p0}.mlp_hyper_connection.input_mix_weight_down.weight")
    m_hc_up = hf.tensor_f64(f"{p0}.mlp_hyper_connection.input_mix_weight_up.weight")
    m_hc_in = hf.tensor_f64(f"{p0}.mlp_hyper_connection.block_inject_weight.weight")
    rt_w = hf.tensor_f64(f"{p0}.mlp.gate.weight")
    shg_w = hf.tensor_f64(f"{p0}.mlp.shared_expert_gate.weight")
    sh_gate_w = hf.tensor_f64(f"{p0}.mlp.shared_expert.gate_proj.weight")
    sh_up_w = hf.tensor_f64(f"{p0}.mlp.shared_expert.up_proj.weight")
    sh_down_w = hf.tensor_f64(f"{p0}.mlp.shared_expert.down_proj.weight")

    x_moe_ref, inj_m_ref = _hc_pre_f64(hx_mid_ref, m_hc_nw, m_hc_dn, m_hc_up, m_hc_in, HC, D, eps)
    assert inj_m_ref is not None
    x_moe_gpu, inj_m_gpu = m._gated_residual_pre(hx_mid_gpu, l0.mlp_hc, pos_buf=None)
    assert inj_m_gpu is not None
    assert l0.moe.router_sh_w is not None
    rt_iso = cuda_bf16_linear(
      l0.moe.router_sh_w, Tensor(x_moe_ref.astype(np.float32), device=m.device),
    ).realize().numpy()[:, :cfg.num_experts]
    rt_gpu = cuda_bf16_linear(l0.moe.router_sh_w, x_moe_gpu.reshape(T, D)).realize().numpy()[:, :cfg.num_experts]
    rt_ref = x_moe_ref @ rt_w.T  # [T, 256]

    # Router parity: isolated (identical x_moe_ref) + coupled Layer 0 trajectory (x_moe_gpu)
    rt_iso_ma = float(np.max(np.abs(rt_iso.astype(np.float64) - rt_ref)))
    rt_cpl_cos = _cos(rt_gpu, rt_ref)
    rt_cpl_ma = float(np.max(np.abs(rt_gpu.astype(np.float64) - rt_ref)))
    K_EXP = cfg.num_experts_per_tok
    ref_tops = []
    active_eids: set[int] = set()
    iso_overlaps = []
    cpl_overlaps = []
    for t in range(T):
      rl = rt_ref[t] - np.max(rt_ref[t])
      pr = np.exp(rl) / np.sum(np.exp(rl))
      top_r = np.argsort(-pr, kind="stable")[:K_EXP]
      il = rt_iso[t].astype(np.float64) - np.max(rt_iso[t].astype(np.float64))
      pi = np.exp(il) / np.sum(np.exp(il))
      top_i = np.argsort(-pi, kind="stable")[:K_EXP]
      gl = rt_gpu[t].astype(np.float64) - np.max(rt_gpu[t].astype(np.float64))
      pg = np.exp(gl) / np.sum(np.exp(gl))
      top_g = np.argsort(-pg, kind="stable")[:K_EXP]
      ref_tops.append((top_r, pr[top_r] / np.sum(pr[top_r])))
      active_eids.update(int(e) for e in top_r.tolist())
      iso_overlaps.append(len(set(top_r.tolist()) & set(top_i.tolist())))
      cpl_overlaps.append(len(set(top_r.tolist()) & set(top_g.tolist())))
    mean_iso_ov = float(np.mean(iso_overlaps))
    mean_cpl_ov = float(np.mean(cpl_overlaps))
    print(
      f"[Gate 1] Layer 0 MoE router (8 toks, {len(active_eids)} unique active experts): "
      f"iso_max_abs={rt_iso_ma:.4e} iso_top8={mean_iso_ov:.2f}/8.0 | "
      f"coupled_cos={rt_cpl_cos:.6f} coupled_max_abs={rt_cpl_ma:.4e} coupled_top8={mean_cpl_ov:.2f}/8.0",
      flush=True,
    )
    self.assertLess(rt_iso_ma, 2e-2)
    self.assertEqual(mean_iso_ov, 8.0)
    self.assertGreaterEqual(rt_cpl_cos, 0.998)
    self.assertGreaterEqual(mean_cpl_ov, 7.0)

    # Fetch ONLY active experts via HTTP Range slice (~25-45 experts instead of all 256!)
    inter = cfg.moe_intermediate_size
    gu_name = f"{p0}.mlp.experts.gate_up_proj"
    dn_name = f"{p0}.mlp.experts.down_proj"
    gu_exp_bytes = (2 * inter) * D * 2
    dn_exp_bytes = D * inter * 2
    exp_gu: dict[int, np.ndarray] = {}
    exp_dn: dict[int, np.ndarray] = {}
    for eid in sorted(active_eids):
      exp_gu[eid] = hf.slice_bf16_f64(gu_name, eid * gu_exp_bytes, (2 * inter, D))
      exp_dn[eid] = hf.slice_bf16_f64(dn_name, eid * dn_exp_bytes, (D, inter))

    moe_out_ref = np.zeros((T, D), dtype=np.float64)
    for t in range(T):
      xt = x_moe_ref[t]
      top_r, top_w = ref_tops[t]
      acc = np.zeros((D,), dtype=np.float64)
      for eid, ew in zip(top_r.tolist(), top_w.tolist()):
        gu_w = exp_gu[eid]
        g = gu_w[:inter] @ xt
        u = gu_w[inter:] @ xt
        h = (g / (1.0 + np.exp(-g))) * u
        acc += ew * (exp_dn[eid] @ h)
      sg = sh_gate_w @ xt
      su = sh_up_w @ xt
      sh_o = sh_down_w @ ((sg / (1.0 + np.exp(-sg))) * su)
      sh_gate_val = 1.0 / (1.0 + math.exp(-float((shg_w @ xt)[0])))
      moe_out_ref[t] = acc + sh_gate_val * sh_o
    l0_out_ref = _hc_inject_f64(hx_mid_ref, moe_out_ref, inj_m_ref, HC, D)

    moe_out_gpu = m._moe_forward(0, x_moe_gpu, l0.moe, pb, is_prefill_graph=False)
    l0_out_gpu = m._gated_residual_inject(hx_mid_gpu, moe_out_gpu, inj_m_gpu, pos_buf=None)
    Tensor.realize(moe_out_gpu, l0_out_gpu)
    cos_moe = _cos(moe_out_gpu.numpy()[0], moe_out_ref)
    cos_l0 = _cos(l0_out_gpu.numpy()[0], l0_out_ref)
    print(f"[Gate 1] Layer 0 MoE (NVFP4/MXFP8 vs HF BF16): moe_cos={cos_moe:.6f} full_L0_cos={cos_l0:.6f}", flush=True)
    self.assertGreaterEqual(cos_l0, 0.995)

    # ==========================================================================
    # 2. Layer 1: PLE (O_DIRECT MXFP8 vs exact 128 HF BF16 n-gram rows + D=3 conv)
    # ==========================================================================
    p1 = "model.language_model.layers.1"
    l1 = m.layers[1]
    assert l1.ple is not None and m.ple_meta is not None

    rids = batch_row_ids(
      [toks], [[]],
      eos=m.ple_meta["eos"], multipliers=m.ple_meta["multipliers"],
      sizes=m.ple_meta["sizes"], offsets=m.ple_meta["offsets"],
    )[0]  # [8, 16]
    rows_per_shard = int(m.ple_meta["total_rows"]) // 128
    row_dim = int(m.ple_meta["row_dim"])
    ple_emb_ref = np.empty((T, rids.shape[1], row_dim), dtype=np.float64)
    for t in range(T):
      for h_i in range(rids.shape[1]):
        rid = int(rids[t, h_i])
        sh_idx = rid // rows_per_shard
        loc_r = rid % rows_per_shard
        tname = f"{p1}.ple.ple_embedding.ngram_embedding.shard_{sh_idx}.weight"
        ple_emb_ref[t, h_i] = hf.slice_bf16_f64(tname, loc_r * row_dim * 2, (row_dim,))
    ple_emb_ref2 = ple_emb_ref.reshape(T, cfg.ple_embed_dim)

    ple_k_w = hf.tensor_f64(f"{p1}.ple.key_proj.weight")
    ple_v_w = hf.tensor_f64(f"{p1}.ple.value_proj.weight")
    ple_nk = hf.tensor_f64(f"{p1}.ple.norm_key.weight", add_one=True)
    ple_nq = hf.tensor_f64(f"{p1}.ple.norm_query.weight", add_one=True)
    ple_nc = hf.tensor_f64(f"{p1}.ple.norm_conv.weight", add_one=True)
    ple_conv_w = hf.tensor_f64(f"{p1}.ple.conv1d.weight").reshape(-1, cfg.ple_conv_kernel_size)

    # Feed identical real Layer-0 output to both FP64 PLE ref and packed CUDA PLE
    hx1_in = l0_out_ref.astype(np.float32)
    hx1_in64 = hx1_in.astype(np.float64)
    k_lin = (ple_emb_ref2 @ ple_k_w.T).reshape(T, HC, D)
    k_n = (k_lin / np.sqrt(np.mean(k_lin * k_lin, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_nk
    v_lin = ple_emb_ref2 @ ple_v_w.T  # [T, D]
    q_in = hx1_in64.reshape(T, HC, D)
    q_n = (q_in / np.sqrt(np.mean(q_in * q_in, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_nq
    dot = np.sum(k_n.reshape(T, HC, D) * q_n.reshape(T, HC, D), axis=-1, keepdims=True) / math.sqrt(D)
    g_val = np.sqrt(np.maximum(np.abs(dot), 1e-6)) * np.sign(dot)
    gated = (1.0 / (1.0 + np.exp(-g_val))) * v_lin[:, None, :]  # [T, HC, D]
    conv_in = (gated / np.sqrt(np.mean(gated * gated, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_nc
    # Causal D=3 dilated conv1d + SiLU (kernel_size=4, lags 9, 6, 3, 0)
    conv_out = np.zeros_like(conv_in)
    dil = cfg.ngram_size
    ks = cfg.ple_conv_kernel_size
    for t in range(T):
      acc = np.zeros((HC * D,), dtype=np.float64)
      for k_i in range(ks):
        src_t = t - (ks - 1 - k_i) * dil
        if src_t >= 0:
          acc += conv_in[src_t] * ple_conv_w[:, k_i]
      conv_out[t] = acc / (1.0 + np.exp(-acc))
    ple_out_ref = hx1_in64 + gated.reshape(T, HC * D) + conv_out

    m.reset(1)
    ple_raw = m._lookup_ple_raw([toks])
    assert ple_raw is not None
    ple_raw_t = Tensor(ple_raw.reshape(-1, m.ple_row_bytes), dtype=dtypes.uint8, device=m.device).realize()
    hx1_t = Tensor(hx1_in.reshape(1, T, HC * D), device=m.device).realize()
    ple_out_gpu = m._ple_forward(1, hx1_t, l1.ple, ple_raw_t, pb, use_pb=False).realize()
    cos_ple = _cos(ple_out_gpu.numpy()[0], ple_out_ref)
    ple_path = PLE_DIR / m.ple_meta["bin_file"]
    mincore_pages = count_resident_pages(ple_path)
    print(f"[Gate 1] Layer 1 PLE (O_DIRECT MXFP8 vs 128 HF BF16 rows): cos={cos_ple:.6f} mincore_pages={mincore_pages}", flush=True)
    self.assertGreaterEqual(cos_ple, 0.998)
    self.assertEqual(mincore_pages, 0)

    # ==========================================================================
    # 3. Layer 3: QSA (16q2kv D=256) + Compressed Indexer (4Q/1K D=128) + HC
    # ==========================================================================
    p3 = "model.language_model.layers.3"
    l3 = m.layers[3]
    assert l3.qsa is not None

    q_hc_nw = hf.tensor_f64(f"{p3}.attn_hyper_connection.hc_norm.weight", add_one=True)
    q_hc_dn = hf.tensor_f64(f"{p3}.attn_hyper_connection.input_mix_weight_down.weight")
    q_hc_up = hf.tensor_f64(f"{p3}.attn_hyper_connection.input_mix_weight_up.weight")
    q_hc_in = hf.tensor_f64(f"{p3}.attn_hyper_connection.block_inject_weight.weight")

    q_proj_w = hf.tensor_f64(f"{p3}.self_attn.q_proj.weight")
    k_proj_w = hf.tensor_f64(f"{p3}.self_attn.k_proj.weight")
    v_proj_w = hf.tensor_f64(f"{p3}.self_attn.v_proj.weight")
    o_proj_w = hf.tensor_f64(f"{p3}.self_attn.o_proj.weight")
    q_norm_w = hf.tensor_f64(f"{p3}.self_attn.q_norm.weight", add_one=True)
    k_norm_w = hf.tensor_f64(f"{p3}.self_attn.k_norm.weight", add_one=True)
    idx_qk_w = hf.tensor_f64(f"{p3}.self_attn.indexer.index_qk_proj.weight")
    idx_kn_w = hf.tensor_f64(f"{p3}.self_attn.indexer.k_layernorm.weight", add_one=True)

    hx3_in = ple_out_ref.astype(np.float32)
    hx3_in64 = hx3_in.astype(np.float64)
    x_qsa_ref, inj_q_ref = _hc_pre_f64(hx3_in64, q_hc_nw, q_hc_dn, q_hc_up, q_hc_in, HC, D, eps)
    assert inj_q_ref is not None

    H_Q, H_KV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    RDIM = cfg.rope_dim
    pos_arr = np.arange(T, dtype=np.float64)
    qg = (x_qsa_ref @ q_proj_w.T).reshape(T, H_Q, 2, HD)
    q_r = _apply_partial_rope_f64(_rmsnorm_f64(qg[:, :, 0, :], q_norm_w, eps), pos_arr[:, None], RDIM, cfg.rope_theta)
    gate_r = qg[:, :, 1, :]
    k_r = _apply_partial_rope_f64(
      _rmsnorm_f64((x_qsa_ref @ k_proj_w.T).reshape(T, H_KV, HD), k_norm_w, eps),
      pos_arr[:, None], RDIM, cfg.rope_theta,
    )
    v_r = (x_qsa_ref @ v_proj_w.T).reshape(T, H_KV, HD)

    # Dense causal GQA (T=8 <= indexer_budget=2048)
    attn_ref = np.zeros((T, H_Q, HD), dtype=np.float64)
    scale = 1.0 / math.sqrt(HD)
    for hq in range(H_Q):
      hkv = hq // (H_Q // H_KV)
      scores = (q_r[:, hq, :] @ k_r[:, hkv, :].T) * scale
      mask = np.triu(np.ones((T, T), dtype=bool), k=1)
      scores = np.where(mask, -1e30, scores)
      scores -= np.max(scores, axis=-1, keepdims=True)
      probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
      attn_ref[:, hq, :] = (probs @ v_r[:, hkv, :]) / (1.0 + np.exp(-gate_r[:, hq, :]))
    qsa_out_ref = attn_ref.reshape(T, H_Q * HD) @ o_proj_w.T
    l3_attn_blk_ref = _hc_inject_f64(hx3_in64, qsa_out_ref, inj_q_ref, HC, D)

    # Compressed indexer block keys (CR=4 -> 2 blocks: [0..3] at pos=0, [4..7] at pos=4)
    CR = cfg.indexer_compress_ratio
    IDX_H, IDX_D = cfg.indexer_n_heads, cfg.indexer_head_dim
    ik_raw = (x_qsa_ref @ idx_qk_w.T)[:, IDX_H * IDX_D:]  # [8, 128]
    blk_k_ref = np.zeros((T // CR, IDX_D), dtype=np.float64)
    for b_i in range(T // CR):
      avg = np.mean(ik_raw[b_i * CR:(b_i + 1) * CR], axis=0)
      kn = _rmsnorm_f64(avg, idx_kn_w, eps)
      blk_k_ref[b_i] = _apply_partial_rope_f64(kn, np.array(b_i * CR, dtype=np.float64), RDIM, cfg.rope_theta)

    m.reset(1)
    hx3_t = Tensor(hx3_in.reshape(1, T, HC * D), device=m.device).realize()
    x_qsa_gpu, inj_q_gpu = m._gated_residual_pre(hx3_t, l3.attn_hc, pos_buf=None)
    assert inj_q_gpu is not None
    qsa_out_gpu = m._qsa_forward(3, x_qsa_gpu, l3.qsa, pb, is_prefill_graph=False)
    l3_attn_blk_gpu = m._gated_residual_inject(hx3_t, qsa_out_gpu, inj_q_gpu, pos_buf=None)
    Tensor.realize(qsa_out_gpu, l3_attn_blk_gpu, m.idx_k_blk_caches[3])

    cos_qsa = _cos(qsa_out_gpu.numpy()[0], qsa_out_ref)
    cos_idx = _cos(m.idx_k_blk_caches[3].numpy()[0, :T // CR].astype(np.float64), blk_k_ref)
    cos_l3 = _cos(l3_attn_blk_gpu.numpy()[0], l3_attn_blk_ref)
    print(f"[Gate 1] Layer 3 QSA (MXFP8 vs HF BF16): qsa_cos={cos_qsa:.6f} idx_blk_cos={cos_idx:.6f} attn_blk_cos={cos_l3:.6f}", flush=True)
    self.assertGreaterEqual(cos_qsa, 0.998)
    self.assertGreaterEqual(cos_idx, 0.998)
    self.assertGreaterEqual(cos_l3, 0.998)

  def test_02_gate2_full_40l_logits_parity(self) -> None:
    m = self.model
    stop_ids = {self.tok.eos_id, self.tok.eot_id}
    prompts = [
      ("EN_math", self.tok.render_messages(
        [{"role": "user", "content": "What is 17 * 23? Answer with the number and one short sentence."}],
        reasoning_effort="off", preserve_thinking=True,
      )),
      ("PY_code", self.tok.render_messages(
        [{"role": "user", "content": "Write a concise Python function `is_prime(n: int) -> bool` using 6k+-1 optimization."}],
        reasoning_effort="off", preserve_thinking=True,
      )),
    ]

    # ==========================================================================
    # 1. TRUE 40L B=1 CUDA Graph vs 40L B=1 Eager (12 real EN_math tokens)
    # ==========================================================================
    saved_mtp = m.mtp
    try:
      m.mtp = None
      sub_ids = prompts[0][1][:12]
      m.use_cuda_graph = True
      m.reset(1)
      lg_graph = None
      for tid in sub_ids:
        lg_graph = m.forward_tokens([[tid]], reset=False).numpy()[0].copy()
      assert lg_graph is not None

      m.use_cuda_graph = False
      m.reset(1)
      lg_eager = None
      for tid in sub_ids:
        lg_eager = m.forward_tokens([[tid]], reset=False).numpy()[0].copy()
      assert lg_eager is not None
      m.use_cuda_graph = True
    finally:
      m.mtp = saved_mtp

    ge_max_abs = float(np.max(np.abs(lg_graph - lg_eager)))
    ge_cos = _cos(lg_graph, lg_eager)
    ge_top1_eq = int(np.argmax(lg_graph)) == int(np.argmax(lg_eager))
    print(f"\n[Gate 2] 40L B=1 Graph vs Eager (12 toks): max_abs={ge_max_abs:.3e} cos={ge_cos:.8f} argmax_match={ge_top1_eq}", flush=True)
    self.assertLess(ge_max_abs, 1e-4)
    self.assertGreaterEqual(ge_cos, 0.999999)
    self.assertTrue(ge_top1_eq)

    # ==========================================================================
    # 2. 40L Prefill Graph (chunk=1024, W8A8+W4A16) vs 40L B=1 Decode + MTP(K=2)
    # ==========================================================================
    for pname, ids in prompts:
      # Prefill Graph (chunk=1024, W8A8 MXFP8 + W4A16 BF16-TC MoE)
      lg_pf = m.forward_tokens([ids], reset=True).numpy()[0].copy()

      # True token-by-token B=1 CUDA Graph decode
      try:
        m.mtp = None
        m.reset(1)
        lg_dec = None
        for tid in ids:
          lg_dec = m.forward_tokens([[tid]], reset=False).numpy()[0].copy()
        assert lg_dec is not None
      finally:
        m.mtp = saved_mtp

      pf_cos = _cos(lg_pf, lg_dec)
      pf_max_abs = float(np.max(np.abs(lg_pf - lg_dec)))
      pf_max_rel = pf_max_abs / max(1e-12, float(np.max(np.abs(lg_dec))))
      top1_pf, top1_dec = int(np.argmax(lg_pf)), int(np.argmax(lg_dec))
      top5_pf = set(np.argsort(-lg_pf)[:5].tolist())
      top5_dec = set(np.argsort(-lg_dec)[:5].tolist())
      top5_ov = len(top5_pf & top5_dec)
      print(
        f"[Gate 2] 40L Prefill vs B=1 Decode [{pname:7s} ({len(ids)} toks)]: "
        f"cos={pf_cos:.6f} max_abs={pf_max_abs:.4e} max_rel={pf_max_rel:.4e} "
        f"top1_match={top1_pf == top1_dec} ({top1_pf}/{top1_dec}) top5_overlap={top5_ov}/5",
        flush=True,
      )
      self.assertGreaterEqual(pf_cos, 0.95)
      ord_pf = np.argsort(-lg_pf)[:2]
      ord_dec = np.argsort(-lg_dec)[:2]
      dec_margin = float(lg_dec[ord_dec[0]] - lg_dec[ord_dec[1]])
      if (m.expert_fmt == "mxfp8" or m.expert_fmt.startswith("mixed(")) and top1_pf != top1_dec:
        print(
          f"[Gate 2] 40L MXFP8 near-tie check [{pname}]: dec_margin={dec_margin:.4f} "
          f"ord_pf={ord_pf.tolist()} ord_dec={ord_dec.tolist()} top5_ov={top5_ov}/5",
          flush=True,
        )
        self.assertLess(dec_margin, 1.0)
        self.assertEqual(set(ord_pf.tolist()), set(ord_dec.tolist()))
        self.assertEqual(top5_ov, 5)
      else:
        self.assertEqual(top1_pf, top1_dec)
      self.assertGreaterEqual(top5_ov, 4)

      # 40L B=1 Decode vs 40L MTP(K=2, grouped) Verify: step-0 logits + 16-tok greedy parity
      lg_p0 = m.forward_tokens([ids], reset=True).numpy()[0].copy()
      first_tok = int(np.argmax(lg_p0))
      m.seed_mtp(first_tok)
      runner, _, _, _ = m._ensure_batch_mtp_runner(1)
      emitted0, n_acc0, _ = m.mtp_decode_step()
      lg_mtp_step0 = runner.read_vlogits()[0, 0].copy()

      # Exact same step via TRUE B=1 CUDA Graph decode after prefill
      _ = m.forward_tokens([ids], reset=True)
      try:
        m.mtp = None
        lg_b1_step0 = m.forward_tokens([[first_tok]], reset=False).numpy()[0].copy()
      finally:
        m.mtp = saved_mtp
      mtp_lg_cos = _cos(lg_mtp_step0, lg_b1_step0)
      mtp_lg_ma = float(np.max(np.abs(lg_mtp_step0 - lg_b1_step0)))
      mtp_top1_eq = int(np.argmax(lg_mtp_step0)) == int(np.argmax(lg_b1_step0))

      # Full 16-token greedy generation comparison (B=1 vs MTP K=2)
      res_b1 = m.generate_greedy(ids, max_new_tokens=16, stop_ids=stop_ids)
      res_mtp = m.generate_mtp(ids, max_new_tokens=16, stop_ids=stop_ids)
      n_cmp = min(len(res_b1["tokens"]), len(res_mtp["tokens"]))
      exact_matches = sum(1 for a, b in zip(res_b1["tokens"], res_mtp["tokens"]) if a == b)
      first_diff = next((i for i in range(n_cmp) if res_b1["tokens"][i] != res_mtp["tokens"][i]), None)
      print(
        f"[Gate 2] 40L B=1 vs MTP(K=2) [{pname:7s}]: step0_logits_cos={mtp_lg_cos:.6f} "
        f"max_abs={mtp_lg_ma:.4e} top1_match={mtp_top1_eq} | "
        f"tokens_match={exact_matches}/{n_cmp} (first_diff={first_diff}, n_acc0={n_acc0})",
        flush=True,
      )
      self.assertGreaterEqual(mtp_lg_cos, 0.995)
      self.assertTrue(mtp_top1_eq)
      self.assertEqual(res_mtp["tokens"], res_b1["tokens"], f"40L MTP(K=2) vs B=1 greedy tokens diverged on {pname}")

    assert m.ple_meta is not None
    ple_path = PLE_DIR / m.ple_meta["bin_file"]
    self.assertEqual(count_resident_pages(ple_path), 0, "PLE file leaked into OS page cache")

  def test_03_gate2b_40l_batched_mtp_compact_and_prefix_cache_parity(self) -> None:
    """Gate 2b: 40L Batched MTP transitions, Compact B=2, GPU Top-64 exact identity, and PrefixCache vs HF BF16."""
    m = self.model
    assert m.ple_meta is not None
    ple_path = PLE_DIR / m.ple_meta["bin_file"]

    def _kl_f64(ref_l: np.ndarray, test_l: np.ndarray) -> float:
      r = ref_l.astype(np.float64).reshape(-1)
      t = test_l.astype(np.float64).reshape(-1)
      r -= np.max(r)
      t -= np.max(t)
      pr = np.exp(r)
      pr /= np.sum(pr)
      log_pr = r - np.log(np.sum(np.exp(r)))
      log_pt = t - np.log(np.sum(np.exp(t)))
      return float(np.sum(pr * (log_pr - log_pt)))

    def _b1_replay_logits(prompt: list[int], gen_prefix: list[int]) -> np.ndarray:
      """Replay `prompt` via prefill_slot + `gen_prefix` via B=1 decode_slot_step and return final logits."""
      m.reset(1)
      lg = m.prefill_slot(0, prompt, reset_slot=True, sync_mtp=False).numpy()[0].copy()
      for tk in gen_prefix:
        _, lg_s = m.decode_slot_step(0, int(tk), return_logits=True)
        assert lg_s is not None
        lg = lg_s.copy()
      return lg

    prompts_txt = [
      "What is 17 * 23? Answer with the number and one short sentence.",
      "Write a concise Python function `is_prime(n: int) -> bool` using 6k+-1 optimization.",
      "Summarize the key differences between Raft and Multi-Paxos consensus in two bullet points.",
      "What causes TCP incast collapse in datacenter storage networks?",
    ]
    prompts = [
      self.tok.render_messages([{"role": "user", "content": p}], add_generation_prompt=True, reasoning_effort="off")
      for p in prompts_txt
    ]

    # ==========================================================================
    # 1. 40L Batched MTP(K=2) non-contiguous slot transitions + rollback logits parity vs B=1
    # ==========================================================================
    # First collect standalone B=1 MTP reference sequences & step-by-step verify logits for all 4 prompts
    alone_seqs: dict[int, list[int]] = {}
    alone_steps: dict[int, list[tuple[list[int], np.ndarray]]] = {s: [] for s in range(4)}
    for s in range(4):
      m.reset(batch_size=4)
      lg_a = m.prefill_slot(0, prompts[s], reset_slot=True, sync_mtp=True).numpy()[0]
      ft_a = int(np.argmax(lg_a))
      m.seed_mtp_slot(0, ft_a)
      seq_a = [ft_a]
      for _ in range(10):
        pre_a = list(seq_a)
        em_a, _, _ = m.mtp_decode_batch_step([0])
        vl_a = m._batch_mtp_runners[1][0].read_vlogits()[0, 0].copy()
        alone_steps[s].append((pre_a, vl_a))
        seq_a.extend(em_a[0])
      alone_seqs[s] = seq_a

    m.reset(batch_size=4)
    seqs: dict[int, list[int]] = {}
    step_idx = {s: 0 for s in range(4)}
    phase_snapshots: list[tuple[str, int, int, list[int], np.ndarray]] = []

    def _admit_mtp(slot: int) -> None:
      lg = m.prefill_slot(slot, prompts[slot], reset_slot=True, sync_mtp=True).numpy()[0]
      ft = int(np.argmax(lg))
      seqs[slot] = [ft]
      m.seed_mtp_slot(slot, ft)

    def _run_phase(tag: str, active_sids: list[int], n_steps: int) -> None:
      b_eff = 1 if len(active_sids) == 1 else (2 if len(active_sids) == 2 else 4)
      for st in range(n_steps):
        pre_gen = {s: (step_idx[s], list(seqs[s])) for s in active_sids}
        em, acc, _ = m.mtp_decode_batch_step(active_sids)
        for s in active_sids:
          seqs[s].extend(em[s])
          step_idx[s] += 1
        if st == n_steps - 1:
          vl = m._batch_mtp_runners[b_eff][0].read_vlogits()
          for r, s in enumerate(active_sids):
            phase_snapshots.append((tag, s, pre_gen[s][0], pre_gen[s][1], vl[r, 0].copy()))

    _admit_mtp(0)
    _run_phase("P1_B1_[0]", [0], 3)
    _admit_mtp(2)
    _run_phase("P2_B2_[0,2]", [0, 2], 3)
    _admit_mtp(1)
    _admit_mtp(3)
    _run_phase("P3_B4_[0,1,2,3]", [0, 1, 2, 3], 3)
    _run_phase("P4_B3_[1,2,3]", [1, 2, 3], 2)
    _run_phase("P5_B2_[1,3]", [1, 3], 2)
    _run_phase("P6_B1_[3]", [3], 2)

    for b_eff in (1, 2, 4):
      self.assertTrue(m._batch_mtp_runners[b_eff][0].is_captured, f"40L Batched MTP B={b_eff} graph not captured")

    # Sync all 4 slots out of MTP rollback slots -> capture post-rollback B=1 decode logits
    post_rb_snapshots: list[tuple[int, list[int], np.ndarray]] = []
    for s in range(4):
      m.sync_state_slot_to_base(s)
      _, lg_rb = m.decode_slot_step(s, seqs[s][-1], return_logits=True)
      assert lg_rb is not None
      post_rb_snapshots.append((s, list(seqs[s]), lg_rb.copy()))

    # 1a. Exact token parity across ALL 4 slots vs standalone B=1 MTP (zero cross-slot interference)
    total_toks_checked = 0
    for s in range(4):
      k_cmp = min(len(seqs[s]), len(alone_seqs[s]))
      self.assertEqual(seqs[s][:k_cmp], alone_seqs[s][:k_cmp], f"[Gate 2b] slot {s} tokens diverged from standalone B=1 MTP")
      total_toks_checked += k_cmp

    # 1b. Every transition snapshot vs standalone B=1 MTP (aligned steps) AND independent B=1 GEMV replay
    min_iso_cos = 1.0
    iso_checked = 0
    min_bmtp_cos = 1.0
    bmtp_top1_hits = 0
    for tag, s, st_i, gen_pref, vl_s in phase_snapshots:
      ref_lg = _b1_replay_logits(prompts[s], gen_pref)
      c_b1 = _cos(vl_s, ref_lg)
      min_bmtp_cos = min(min_bmtp_cos, c_b1)
      t1 = int(np.argmax(vl_s)) == int(np.argmax(ref_lg))
      bmtp_top1_hits += int(t1)
      self.assertTrue(t1, f"[Gate 2b] {tag} slot {s} top1 mismatch vs B=1 GEMV")
      self.assertGreaterEqual(c_b1, 0.990, f"[Gate 2b] {tag} slot {s} logits cos={c_b1:.6f} vs B=1 GEMV")
      al_pref, al_vl = alone_steps[s][st_i]
      if gen_pref == al_pref:
        c_iso = _cos(vl_s, al_vl)
        min_iso_cos = min(min_iso_cos, c_iso)
        iso_checked += 1
        self.assertGreaterEqual(c_iso, 0.998, f"[Gate 2b] {tag} slot {s} vs standalone B=1 MTP cos={c_iso:.6f}")
        self.assertEqual(int(np.argmax(vl_s)), int(np.argmax(al_vl)))

    min_rb_cos = 1.0
    rb_top1_hits = 0
    for s, gen_pref, lg_rb in post_rb_snapshots:
      ref_lg = _b1_replay_logits(prompts[s], gen_pref)
      c = _cos(lg_rb, ref_lg)
      min_rb_cos = min(min_rb_cos, c)
      t1 = int(np.argmax(lg_rb)) == int(np.argmax(ref_lg))
      rb_top1_hits += int(t1)
      self.assertTrue(t1, f"[Gate 2b] post-rollback slot {s} top1 mismatch vs B=1 GEMV")
      self.assertGreaterEqual(c, 0.995, f"[Gate 2b] post-rollback slot {s} logits cos={c:.6f}")

    print(
      f"\n[Gate 2b] 40L Batched MTP non-contiguous transitions ({len(phase_snapshots)} checks across B=1/2/3/4): "
      f"tokens_vs_alone_MTP={total_toks_checked}/{total_toks_checked} EXACT | "
      f"iso_cos_vs_alone_MTP({iso_checked})>={min_iso_cos:.6f} | "
      f"vs_B1_GEMV min_cos={min_bmtp_cos:.6f} top1={bmtp_top1_hits}/{len(phase_snapshots)} | "
      f"post-rollback (4 slots): min_cos={min_rb_cos:.6f} top1={rb_top1_hits}/4",
      flush=True,
    )

    # ==========================================================================
    # 2. 40L Compact B=2 Decode (batch_meta, slots [1,3]) + GPU Top-64 exact identity
    # ==========================================================================
    m.reset(batch_size=4)
    c_seqs: dict[int, list[int]] = {}
    for s in (1, 3):
      lg = m.prefill_slot(s, prompts[s], reset_slot=True, sync_mtp=False).numpy()[0]
      c_seqs[s] = [int(np.argmax(lg))]
    for _ in range(4):
      nt, (tv_c, ti_c), lg_c = m.decode_slots_batch_step([1, 3], [c_seqs[1][-1], c_seqs[3][-1]], return_logits=True)
      c_seqs[1].append(nt[0])
      c_seqs[3].append(nt[1])
    assert lg_c is not None
    self.assertTrue(m._compact_decode_runners[2][0].is_captured)

    # Verify GPU Top-64 sampling == full-logits sampling across 20 seeds (both top_p=0.95 and top_p=1.0) on 248,320 vocab
    for top_p_val in (0.95, 1.0):
      for seed_i in range(20):
        for r in (0, 1):
          t_gpu = sample_from_topk(
            tv_c[r], ti_c[r], temperature=0.6, top_p=top_p_val, top_k=20, min_p=0.01, rng=np.random.default_rng(500 + seed_i),
          )
          t_ref = sample_logits(
            lg_c[r], temperature=0.6, top_p=top_p_val, top_k=20, min_p=0.01, rng=np.random.default_rng(500 + seed_i),
          )
          self.assertEqual(
            t_gpu, t_ref, f"[Gate 2b] 40L Compact decode Top-64 != full-logits (top_p={top_p_val} seed={seed_i} row={r})",
          )

    # Verify Compact B=2 final-step logits against independent B=1 replay
    c2_cos_list = []
    c2_top1_list = []
    for r, s in enumerate((1, 3)):
      ref_lg = _b1_replay_logits(prompts[s], c_seqs[s][:-1])
      c = _cos(lg_c[r], ref_lg)
      c2_cos_list.append(c)
      c2_top1_list.append(int(np.argmax(lg_c[r])) == int(np.argmax(ref_lg)))
      self.assertGreaterEqual(c, 0.9998, f"[Gate 2b] Compact B=2 slot {s} cos={c:.6f}")

    # Verify 40L Batched MTP GPU Top-64 speculative rejection sampling == full-logits bit-for-bit
    m.reset(batch_size=4)
    for s in (0, 2):
      lg = m.prefill_slot(s, prompts[s], reset_slot=True, sync_mtp=True).numpy()[0]
      m.seed_mtp_slot(s, int(np.argmax(lg)))
    mtp_cfg = {
      0: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 2026},
      2: {"temperature": 0.7, "top_p": 0.90, "top_k": 16, "min_p": 0.0, "seed": 2027},
    }
    p_bmtp = {
      s: {
        "temperature": c["temperature"], "top_p": c["top_p"], "top_k": c["top_k"], "min_p": c["min_p"],
        "rng": np.random.default_rng(c["seed"]),
      }
      for s, c in mtp_cfg.items()
    }
    em_gpu, acc_gpu, _ = m.mtp_decode_batch_step([0, 2], params_by_slot=p_bmtp)
    r2_mtp = m._batch_mtp_runners[2][0]
    cand_40l = r2_mtp._h_cand.copy()
    vl_40l = r2_mtp.read_vlogits()
    for r, s in enumerate((0, 2)):
      c = mtp_cfg[s]
      rng_ref = np.random.default_rng(c["seed"])
      n_acc_ref = 0
      em_ref: list[int] = []
      rejected = False
      for k in range(m.mtp_k):
        d_id = int(cand_40l[r, k + 1])
        idx_k, probs_k = _filtered_distribution(
          vl_40l[r, k], temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"], min_p=c["min_p"],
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
          vl_40l[r, m.mtp_k], temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"],
          min_p=c["min_p"], rng=rng_ref,
        ))
      self.assertEqual(acc_gpu[s], n_acc_ref, f"[Gate 2b] 40L MTP Top-64 n_acc mismatch on slot {s}")
      self.assertEqual(em_gpu[s], em_ref, f"[Gate 2b] 40L MTP Top-64 emitted mismatch on slot {s}")
    print(
      f"[Gate 2b] 40L Compact B=2 [1,3]: cos=({c2_cos_list[0]:.6f}, {c2_cos_list[1]:.6f}) top1={c2_top1_list} | "
      f"GPU Top-64 vs full-logits: 80/80 compact (top_p=0.95 & 1.0) + 2/2 MTP speculative EXACT MATCH",
      flush=True,
    )

    # ==========================================================================
    # 3. 40L PrefixCheckpointCache end-to-end vs independent 40L HF BF16 ref + pos > 2048
    # ==========================================================================
    ref_npz_path = Path(".test_scratch/bf16_ref_40l.npz")
    if not ref_npz_path.is_file():
      self.skipTest("Missing 40L HF BF16 cache at .test_scratch/bf16_ref_40l.npz; run verify_bf16_ref_40l.py first")
    with np.load(ref_npz_path, allow_pickle=False) as ref_data:
      ref_ids = [int(x) for x in ref_data["tokens"].tolist()]
      ref_last_logits = ref_data["bf16_logits"][-1].astype(np.float32).copy()

    split_pos = 7  # 7 % 4 == 3 (non-4-aligned: exercises idx_k_ring tail and mtp_idx_k_ring tail)
    cache = PrefixCheckpointCache(max_checkpoints=4, max_bytes=2 * 1024**3)
    m.reset(batch_size=4)
    # Cold full prefill for exact-restore check
    lg_cold_pf = m.prefill_slot(0, ref_ids, reset_slot=True, sync_mtp=True).numpy()[0].copy()
    ckpt_full = m.capture_slot_checkpoint(0)
    # Cold B=1 decode reference for split_pos + suffix check
    m.reset(batch_size=4)
    m.prefill_slot(1, ref_ids[:split_pos], reset_slot=True, sync_mtp=True)
    ckpt_split = m.capture_slot_checkpoint(1)
    cache.put(ckpt_split)
    for tk in ref_ids[split_pos:-1]:
      m.decode_slot_step(1, tk, return_logits=False)
    _, lg_cold_dec = m.decode_slot_step(1, ref_ids[-1], return_logits=True)
    assert lg_cold_dec is not None

    # Restore split checkpoint onto slot 2 -> suffix prefill (with MTP bridge)
    hit = cache.match(ref_ids, min_prefix=4, require_mtp=True)
    self.assertIsNotNone(hit)
    assert hit is not None
    suffix_ref = ref_ids[split_pos:]
    m.restore_slot_checkpoint(2, hit, next_token=suffix_ref[0], sync_mtp=True)
    lg_rest_pf = m.prefill_slot(2, suffix_ref, reset_slot=False, sync_mtp=True).numpy()[0].copy()

    # Restore split checkpoint onto slot 3 -> token-by-token decode
    m.restore_slot_checkpoint(3, hit, next_token=None, sync_mtp=False)
    for tk in suffix_ref[:-1]:
      m.decode_slot_step(3, tk, return_logits=False)
    _, lg_rest_dec = m.decode_slot_step(3, suffix_ref[-1], return_logits=True)
    assert lg_rest_dec is not None

    # Exact 100% restore onto slot 3
    lg_exact_t = m.restore_slot_checkpoint(3, ckpt_full, next_token=None, sync_mtp=True)
    assert lg_exact_t is not None
    lg_exact = lg_exact_t.numpy()[0].copy()

    cos_rest_pf_hf = _cos(lg_rest_pf, ref_last_logits)
    kl_rest_pf_hf = _kl_f64(ref_last_logits, lg_rest_pf)
    cos_rest_dec_hf = _cos(lg_rest_dec, ref_last_logits)
    kl_rest_dec_hf = _kl_f64(ref_last_logits, lg_rest_dec)
    cos_rest_dec_cold = _cos(lg_rest_dec, lg_cold_dec)
    ma_rest_dec_cold = float(np.max(np.abs(lg_rest_dec - lg_cold_dec)))
    ma_exact = float(np.max(np.abs(lg_exact - lg_cold_pf)))
    t1_ref = int(np.argmax(ref_last_logits))
    print(
      f"[Gate 2b] 40L PrefixCache vs HF BF16 (split={split_pos}/11 mod4=3): "
      f"rest_pf cos={cos_rest_pf_hf:.6f} KL={kl_rest_pf_hf:.4f} top1={int(np.argmax(lg_rest_pf))==t1_ref} | "
      f"rest_dec cos={cos_rest_dec_hf:.6f} KL={kl_rest_dec_hf:.4f} top1={int(np.argmax(lg_rest_dec))==t1_ref} | "
      f"rest_dec vs cold_dec: cos={cos_rest_dec_cold:.8f} max_abs={ma_rest_dec_cold:.3e} | "
      f"exact_restore max_abs={ma_exact:.3e}",
      flush=True,
    )
    self.assertGreaterEqual(cos_rest_pf_hf, 0.985)
    self.assertLessEqual(kl_rest_pf_hf, 0.05)
    self.assertEqual(int(np.argmax(lg_rest_pf)), t1_ref)
    self.assertGreaterEqual(cos_rest_dec_hf, 0.985)
    self.assertLessEqual(kl_rest_dec_hf, 0.05)
    self.assertEqual(int(np.argmax(lg_rest_dec)), t1_ref)
    self.assertGreaterEqual(cos_rest_dec_cold, 0.999999)
    self.assertLessEqual(ma_rest_dec_cold, 1e-4)
    self.assertEqual(ma_exact, 0.0)

    # Long non-repeated prompt (pos > 2048 -> QSA compressed indexer active!) bit-exact state + MTP continuation
    long_lines = [
      f"Record {i:04d}: module_{i%37} checked invariant_v{(i*7)%97} with checksum {(i*131+17)%9973}."
      for i in range(135)
    ]
    p_long = self.tok.render_messages(
      [{"role": "user", "content": "\n".join(long_lines)}], add_generation_prompt=True, reasoning_effort="off",
    )
    # Trim/pad to a non-4-aligned length > 2060
    if len(p_long) % 4 == 0:
      p_long = p_long[:-1]
    self.assertGreater(len(p_long), 2060)
    self.assertNotEqual(len(p_long) % 4, 0)
    m.reset(batch_size=4)
    lg_l0 = m.prefill_slot(0, p_long, reset_slot=True, sync_mtp=True).numpy()[0].copy()
    ckpt_long = m.capture_slot_checkpoint(0)
    lg_l2_t = m.restore_slot_checkpoint(2, ckpt_long, next_token=None, sync_mtp=True)
    assert lg_l2_t is not None
    lg_l2 = lg_l2_t.numpy()[0].copy()
    self.assertEqual(float(np.max(np.abs(lg_l0 - lg_l2))), 0.0)

    # Bit-exact GPU tensor audit across all state caches for slot 0 vs restored slot 2
    pos_l = len(p_long)
    cr = m.cfg.indexer_compress_ratio
    gdn_s_len = m.cfg.linear_conv_kernel_dim - 1
    ple_s_len = (m.cfg.ple_conv_kernel_size - 1) * m.cfg.ngram_size
    for st in m.gdn_rec_states.values():
      arr = st.numpy()
      self.assertEqual(float(np.max(np.abs(arr[0] - arr[2]))), 0.0)
    for st_dict, s_len in ((m.gdn_conv_states, gdn_s_len), (m.ple_conv_states, ple_s_len)):
      for st in st_dict.values():
        arr = st.numpy()
        ring_sz = int(arr.shape[1])
        rows = [((pos_l - s_len + i) % ring_sz) for i in range(s_len)]
        self.assertEqual(float(np.max(np.abs(arr[0, rows] - arr[2, rows]))), 0.0)
    for st_dict in (m.kv_k_caches, m.kv_v_caches):
      for st in st_dict.values():
        arr = st.numpy()
        self.assertEqual(float(np.max(np.abs(arr[0, :, :pos_l].astype(np.float32) - arr[2, :, :pos_l].astype(np.float32)))), 0.0)
    for st in m.idx_k_blk_caches.values():
      arr = st.numpy()
      nb = pos_l // cr
      self.assertEqual(float(np.max(np.abs(arr[0, :nb].astype(np.float32) - arr[2, :nb].astype(np.float32)))), 0.0)
    for st in m.idx_k_rings.values():
      arr = st.numpy()
      rs = arr.shape[1]
      tail = pos_l % cr
      r0 = (pos_l - tail) % rs
      self.assertEqual(float(np.max(np.abs(arr[0, r0:r0 + tail].astype(np.float32) - arr[2, r0:r0 + tail].astype(np.float32)))), 0.0)
    assert m.mtp_kv_k is not None and m.mtp_kv_v is not None and m.mtp_idx_k_blk is not None and m.mtp_idx_k_ring is not None
    mpos = pos_l - 1
    for st in (m.mtp_kv_k, m.mtp_kv_v):
      arr = st.numpy()
      self.assertEqual(float(np.max(np.abs(arr[0, :, :mpos].astype(np.float32) - arr[2, :, :mpos].astype(np.float32)))), 0.0)
    mblk_arr = m.mtp_idx_k_blk.numpy()
    mnb = mpos // cr
    self.assertEqual(float(np.max(np.abs(mblk_arr[0, :mnb].astype(np.float32) - mblk_arr[2, :mnb].astype(np.float32)))), 0.0)
    mring_arr = m.mtp_idx_k_ring.numpy()
    mtail = mpos % cr
    if mtail > 0:
      mr0 = (mpos - mtail) % mring_arr.shape[1]
      self.assertEqual(float(np.max(np.abs(mring_arr[0, mr0:mr0 + mtail].astype(np.float32) - mring_arr[2, mr0:mr0 + mtail].astype(np.float32)))), 0.0)

    ft_l = int(np.argmax(lg_l0))
    m.seed_mtp_slot(0, ft_l)
    m.seed_mtp_slot(2, ft_l)
    seq_l0 = [ft_l]
    seq_l2 = [ft_l]
    for _ in range(4):
      em_l, _, _ = m.mtp_decode_batch_step([0, 2])
      seq_l0.extend(em_l[0])
      seq_l2.extend(em_l[2])
    print(
      f"[Gate 2b] 40L PrefixCache long (pos={pos_l} > 2048, mod4={pos_l%4}): "
      f"GPU state max_abs=0.0 | MTP continuation match={seq_l0 == seq_l2} ({len(seq_l0)} toks)",
      flush=True,
    )
    self.assertEqual(seq_l0, seq_l2)
    self.assertEqual(count_resident_pages(ple_path), 0, "PLE file leaked into OS page cache")
    m.reset(1)


@unittest.skipUnless(
  PACKED_DIR.is_dir() and (PLE_DIR / "ple_packed.json").is_file() and os.environ.get("QWEN4_DFLASH2_DIR"),
  "Set QWEN4_MODEL_DIR, QWEN4_PLE_DIR and QWEN4_DFLASH2_DIR for the real DFlash2 tree gate",
)
class TestRealDFlash2Tree(unittest.TestCase):
  def test_tree_matches_greedy(self) -> None:
    tok = load_qwen4_tokenizer(PACKED_DIR)
    prompts = [tok.render_messages([{"role": "user", "content": text}], reasoning_effort="off", preserve_thinking=True)
               for text in (
                 "Explain how to audit a scientific measurement pipeline when the input records contain gaps and conflicting units.",
                 "A field engineer must choose between recalibration and replacement after a sensor drift alert. Give a concise decision procedure.",
               )]
    model = load_qwen4_packed(
      PACKED_DIR, ple_dir=PLE_DIR, max_context=4096, batch_size=2, prefill_chunk_size=1024,
      dflash2_dir=os.environ["QWEN4_DFLASH2_DIR"], kv_format="fp16", enable_vision=False, use_cuda_graph=True,
    )
    try:
      if not model.expert_fmt.startswith("mixed("):
        self.skipTest("Tree parity gate requires a mixed MXFP8/NVFP4 checkpoint")
      self.assertEqual(model.expert_fmt, "mixed(14mxfp8/26nvfp4)")
      self.assertTrue(model._tree_match_decode, "Tree parity gate requires MXFP8 layers 0-13 and NVFP4 layers 14-39")
      self.assertEqual((len(model.layers), model.cfg.num_experts, model.cfg.num_experts_per_tok), (40, 256, 8))
      self._check_tree(model, prompts, steps=35)
      # Start at a block boundary and just before one, past the sparse threshold.
      budget = model.cfg.indexer_budget
      prefix = tok.encode("".join(f"Record {i}: reading {i % 37} millimetres.\n" for i in range(512)))
      long_prompts = [prefix[:budget + offset - len(prompt)] + prompt for offset, prompt in zip((3, 12), prompts, strict=True)]
      self.assertEqual([len(p) for p in long_prompts], [budget + 3, budget + 12])
      self._check_tree(model, long_prompts, steps=17)
    finally:
      model.close()

  def _check_tree(self, model: Qwen4TinygradModel, prompts: list[list[int]], steps: int) -> None:
    # Compare the entire accepted path with single-slot logits at each prefix.
    reference = []
    logits_by_prompt = []
    for prompt in prompts:
      model.reset(batch_size=2)
      seed = int(model.prefill_slot(0, prompt).numpy()[0].argmax())
      tokens = [seed]
      logits_by_step = []
      for _ in range(steps):
        token, logits = model.decode_slot_step(0, tokens[-1], return_logits=True)
        assert logits is not None
        logits_by_step.append(logits.copy())
        tokens.append(token)
      reference.append(tokens)
      logits_by_prompt.append(logits_by_step)

    model.reset(batch_size=2)
    pair = [[int(model.prefill_slot(s, prompt).numpy()[0].argmax())] for s, prompt in enumerate(prompts)]
    for _ in range(steps):
      tokens, _, _ = model.decode_slots_batch_step([0, 1], [row[-1] for row in pair])
      for row, token in zip(pair, tokens, strict=True):
        row.append(token)
    self.assertEqual(pair, reference)

    model.reset(batch_size=2)
    adaptive = model.generate_dflash2(prompts[0], max_new_tokens=steps + 1, stop_ids=set(), adaptive_tv=True, tree_mode=True)
    self.assertTrue(adaptive["tree_mode"] and adaptive["adaptive_tv"])
    self.assertEqual(adaptive["tokens"], reference[0])

    for widths in ((4,), (8,), (8, 4)):
      for indices in ((0,), (1,), (0, 1)):
        with self.subTest(widths=widths, prompts=indices, steps=steps):
          model.reset(batch_size=2)
          rows = [[int(model.prefill_slot(s, prompts[i], sync_dflash2=True).numpy()[0].argmax())]
                  for s, i in enumerate(indices)]
          step = 0
          while slots := [s for s, row in enumerate(rows) if len(row) <= steps]:
            tv = widths[step % len(widths)]
            pending = [rows[s][-1] for s in slots]
            if len(slots) == 1:
              emitted, _, _ = model.dflash2_decode_step(slots[0], pending[0], cur_tv=tv, tree_mode=True, sync_commit=False)
              outputs = {slots[0]: emitted}
            else:
              outputs, _, _ = model.dflash2_decode_batch_step(slots, pending, cur_tv=tv, tree_mode=True, sync_commit=False)
            runner = model._dflash2_tree_verify_runners[(len(slots), tv)][0]
            logits = runner.read_vlogits()
            for r, s in enumerate(slots):
              expected = reference[indices[s]]
              self.assertTrue(outputs[s])
              # Deferred commit holds the winning node indices, three bits per depth.
              _, kept, src, _, path = model._gdn_pending[s]
              self.assertEqual((kept, src), (len(outputs[s]), r))
              for depth, token in enumerate(outputs[s][:len(expected) - len(rows[s])]):
                node = (path >> (3 * depth)) & 7
                np.testing.assert_array_equal(logits[r, node], logits_by_prompt[indices[s]][len(rows[s]) - 1],
                                              err_msg=f"step={step} tv={tv} slot={s} depth={depth}")
                rows[s].append(token)
              self.assertEqual(rows[s], expected[:len(rows[s])])
            step += 1
          self.assertEqual(rows, [reference[i] for i in indices])


if __name__ == "__main__":
  unittest.main()
