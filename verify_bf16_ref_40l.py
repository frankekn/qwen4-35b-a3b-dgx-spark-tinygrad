"""End-to-end 40-layer streaming unquantized HF BF16 reference logits gate for Qwen4-35B-A3B.

Streams raw HF BF16/F32 tensors via parallel HTTP Range (`checkpoint.py`), letting the
independent 40-layer FP64-accumulated BF16 reference pick its own top-8 active experts per
layer and fetching only those active expert slices (no large files written to disk).
Compares final 248,320-vocab logits and per-layer hidden states/routing against the packed
40-layer TinyGrad CUDA engine (`B=1` CUDA Graph and `Prefill chunk=1024 W8A8+W4A16`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from urllib.parse import urljoin
import urllib3

import numpy as np
from tinygrad import Tensor, dtypes

from checkpoint import QWEN4_35B_A3B, _auth_headers, fetch_json
from cuda_kernels_qwen4 import cuda_bf16_linear
from model_qwen4 import Qwen4Config, load_qwen4_packed
from ple_nvme import batch_row_ids, count_resident_pages
from tokenizer_qwen4 import load_qwen4_tokenizer


DEFAULT_PACKED_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-35b-a3b/packed"))
DEFAULT_PROMPT = "The answer to 17 * 23 is"
DEFAULT_CACHE_NPZ = Path(".test_scratch/bf16_ref_40l.npz")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _softmax_f64(x: np.ndarray) -> np.ndarray:
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / np.sum(e, axis=-1, keepdims=True)


def _kl_div(lg_ref: np.ndarray, lg_got: np.ndarray) -> float:
  p = _softmax_f64(lg_ref.astype(np.float64))
  q = _softmax_f64(lg_got.astype(np.float64))
  return float(np.sum(p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(q, 1e-30)))))


def _bf16_bytes_to_f64(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  f32 = (u16.astype(np.uint32) << 16).view(np.float32)
  return f32.reshape(shape).astype(np.float64)


def _rmsnorm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
  return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _apply_partial_rope_f64(x: np.ndarray, pos_ids: np.ndarray, rope_dim: int, theta: float) -> np.ndarray:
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


class _FastShard:
  """Safetensors shard header + cached resolved CDN URL for keep-alive HTTP Range."""

  def __init__(self, rel_path: str, client: _ParallelHFRangeClient) -> None:
    self.rel_path = rel_path
    self.client = client
    self.url = f"https://huggingface.co/{QWEN4_35B_A3B.model}/resolve/{QWEN4_35B_A3B.revision}/{rel_path}"
    self.cdn_url: str | None = None
    self._resolve_url()
    hdr_len, = struct.unpack("<Q", self.read_range(0, 8))
    self.header: dict[str, dict] = json.loads(self.read_range(8, hdr_len).decode("utf-8"))
    self.header.pop("__metadata__", None)
    self.data_start = 8 + hdr_len

  def _resolve_url(self) -> None:
    cur = self.url
    for _ in range(5):
      hdrs = _auth_headers() if cur == self.url else {"User-Agent": "qwen4-35b-a3b-dgx-spark-tinygrad/0.1"}
      resp = self.client.http.request("HEAD", cur, headers=hdrs, redirect=False, timeout=30.0)
      loc = resp.headers.get("Location")
      if resp.status in (301, 302, 303, 307, 308) and loc:
        cur = urljoin(cur, loc)
      else:
        break
    self.cdn_url = cur

  def read_range(self, start: int, size: int) -> bytes:
    if size == 0:
      return b""
    end = start + size - 1
    delay = 0.3
    for attempt in range(6):
      target = self.cdn_url or self.url
      headers = {"User-Agent": "qwen4-35b-a3b-dgx-spark-tinygrad/0.1", "Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
      if target == self.url:
        headers.update(_auth_headers())
      try:
        resp = self.client.http.request("GET", target, headers=headers, redirect=True, timeout=60.0)
        if resp.status == 206 and len(resp.data) == size:
          return resp.data
        if resp.status in (401, 403, 410):
          self._resolve_url()
      except Exception:
        if attempt >= 2:
          try:
            self._resolve_url()
          except Exception:
            pass
      if attempt == 5:
        raise RuntimeError(f"HTTP Range failed for {self.rel_path} [{start}-{end}]")
      time.sleep(delay)
      delay = min(4.0, delay * 2.0)
    raise AssertionError("unreachable")

  def tensor_meta(self, name: str) -> dict:
    return self.header[name]

  def tensor_bytes(self, name: str) -> bytes:
    start, end = self.header[name]["data_offsets"]
    return self.read_range(self.data_start + start, end - start)

  def tensor_slice(self, name: str, byte_offset: int, nbytes: int) -> bytes:
    start, end = self.header[name]["data_offsets"]
    assert 0 <= byte_offset and start + byte_offset + nbytes <= end
    return self.read_range(self.data_start + start + byte_offset, nbytes)


class _ParallelHFRangeClient:
  """Thread-safe urllib3 keep-alive HTTP Range client with resolved CDN URLs & byte accounting."""

  def __init__(self, max_workers: int = 16) -> None:
    idx = fetch_json("model.safetensors.index.json", checkpoint=QWEN4_35B_A3B)
    self.wmap: dict[str, str] = idx["weight_map"]
    self.http = urllib3.PoolManager(num_pools=32, maxsize=max(32, max_workers * 2), retries=False)
    self._shards: dict[str, _FastShard] = {}
    self._lock = threading.Lock()
    self._bytes_lock = threading.Lock()
    self.total_bytes = 0
    self.pool = ThreadPoolExecutor(max_workers=max_workers)

  def close(self) -> None:
    self.pool.shutdown(wait=True)
    self.http.clear()

  def _add_bytes(self, n: int) -> None:
    with self._bytes_lock:
      self.total_bytes += n

  def shard_by_name(self, sh_name: str) -> _FastShard:
    with self._lock:
      sh = self._shards.get(sh_name)
    if sh is not None:
      return sh
    sh_new = _FastShard(sh_name, self)
    with self._lock:
      self._shards.setdefault(sh_name, sh_new)
      return self._shards[sh_name]

  def shard(self, tensor_name: str) -> _FastShard:
    return self.shard_by_name(self.wmap[tensor_name])

  def prefetch_headers(self, shard_names: set[str]) -> None:
    missing = [s for s in sorted(shard_names) if s not in self._shards]
    if missing:
      list(self.pool.map(self.shard_by_name, missing))

  def tensor_f64(self, name: str, add_one: bool = False) -> np.ndarray:
    sh = self.shard(name)
    meta = sh.tensor_meta(name)
    raw = sh.tensor_bytes(name)
    self._add_bytes(len(raw))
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
    nbytes = n_elems * 2
    raw = self.shard(name).tensor_slice(name, byte_offset, nbytes)
    self._add_bytes(len(raw))
    return _bf16_bytes_to_f64(raw, shape)

  def fetch_expert_runs_f64(self, name: str, eids: list[int], exp_shape: tuple[int, int]) -> dict[int, np.ndarray]:
    """Fetch active experts coalescing adjacent expert IDs into single HTTP Range requests."""
    exp_bytes = exp_shape[0] * exp_shape[1] * 2
    runs: list[tuple[int, int]] = []
    for e in sorted(eids):
      if runs and e == runs[-1][0] + runs[-1][1]:
        runs[-1] = (runs[-1][0], runs[-1][1] + 1)
      else:
        runs.append((e, 1))
    futs = [
      (e0, cnt, self.pool.submit(self.slice_bf16_f64, name, e0 * exp_bytes, (cnt, exp_shape[0], exp_shape[1])))
      for e0, cnt in runs
    ]
    out: dict[int, np.ndarray] = {}
    for e0, cnt, fut in futs:
      arr = fut.result()
      for k in range(cnt):
        out[e0 + k] = arr[k]
    return out

  def fetch_many_f64(self, specs: list[tuple[str, bool]]) -> dict[str, np.ndarray]:
    futs = {name: self.pool.submit(self.tensor_f64, name, add_one) for name, add_one in specs}
    return {name: fut.result() for name, fut in futs.items()}


def run_bf16_ref_40l(prompt: str, toks: list[int], cfg: Qwen4Config, ple_meta: dict, workers: int = 8) -> dict:
  T = len(toks)
  D = cfg.hidden_size
  HC = cfg.hc_count
  eps = cfg.rms_norm_eps
  t_start = time.perf_counter()

  hf = _ParallelHFRangeClient(max_workers=workers)
  try:
    # Prefetch all non-vision, non-MTP shard headers once in parallel (~1s)
    needed_shards = {
      sh for k, sh in hf.wmap.items()
      if not k.startswith("model.visual.") and not k.startswith("mtp.")
    }
    hf.prefetch_headers(needed_shards)
    print(f"[BF16-Ref] Prefetched {len(needed_shards)} HF shard headers in {time.perf_counter() - t_start:.1f}s", flush=True)

    # 0. Embed tokens
    emb_key = "model.language_model.embed_tokens.weight"
    futs_emb = [hf.pool.submit(hf.slice_bf16_f64, emb_key, tid * D * 2, (D,)) for tid in toks]
    emb = np.stack([f.result() for f in futs_emb], axis=0)  # [T, D]
    hx = np.tile(emb[:, None, :], (1, HC, 1)).reshape(T, HC * D)

    hx_last = np.empty((cfg.num_hidden_layers, HC * D), dtype=np.float32)
    router_top8 = np.empty((cfg.num_hidden_layers, T, cfg.num_experts_per_tok), dtype=np.int32)
    active_exp_counts: list[int] = []

    for i in range(cfg.num_hidden_layers):
      t_l0 = time.perf_counter()
      p = f"model.language_model.layers.{i}"
      ltype = cfg.layer_types[i]

      # Layer 1 PLE (before attn HC)
      if (i + 1) in cfg.ple_layer_ids:
        rids = batch_row_ids(
          [toks], [[]],
          eos=ple_meta["eos"], multipliers=ple_meta["multipliers"],
          sizes=ple_meta["sizes"], offsets=ple_meta["offsets"],
        )[0]  # [T, 16]
        rows_per_shard = int(ple_meta["total_rows"]) // 128
        row_dim = int(ple_meta["row_dim"])
        ple_futs = []
        for t in range(T):
          for h_i in range(rids.shape[1]):
            rid = int(rids[t, h_i])
            sh_idx = rid // rows_per_shard
            loc_r = rid % rows_per_shard
            tname = f"{p}.ple.ple_embedding.ngram_embedding.shard_{sh_idx}.weight"
            ple_futs.append(hf.pool.submit(hf.slice_bf16_f64, tname, loc_r * row_dim * 2, (row_dim,)))
        ple_dense = hf.fetch_many_f64([
          (f"{p}.ple.key_proj.weight", False),
          (f"{p}.ple.value_proj.weight", False),
          (f"{p}.ple.norm_key.weight", True),
          (f"{p}.ple.norm_query.weight", True),
          (f"{p}.ple.norm_conv.weight", True),
          (f"{p}.ple.conv1d.weight", False),
        ])
        ple_emb = np.stack([f.result() for f in ple_futs], axis=0).reshape(T, cfg.ple_embed_dim)
        k_lin = (ple_emb @ ple_dense[f"{p}.ple.key_proj.weight"].T).reshape(T, HC, D)
        k_n = (k_lin / np.sqrt(np.mean(k_lin * k_lin, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_dense[f"{p}.ple.norm_key.weight"]
        v_lin = ple_emb @ ple_dense[f"{p}.ple.value_proj.weight"].T
        q_in = hx.reshape(T, HC, D)
        q_n = (q_in / np.sqrt(np.mean(q_in * q_in, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_dense[f"{p}.ple.norm_query.weight"]
        dot = np.sum(k_n.reshape(T, HC, D) * q_n.reshape(T, HC, D), axis=-1, keepdims=True) / math.sqrt(D)
        g_val = np.sqrt(np.maximum(np.abs(dot), 1e-6)) * np.sign(dot)
        gated = (1.0 / (1.0 + np.exp(-g_val))) * v_lin[:, None, :]
        conv_in = (gated / np.sqrt(np.mean(gated * gated, axis=-1, keepdims=True) + eps)).reshape(T, HC * D) * ple_dense[f"{p}.ple.norm_conv.weight"]
        ple_conv_w = ple_dense[f"{p}.ple.conv1d.weight"].reshape(-1, cfg.ple_conv_kernel_size)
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
        hx = hx + gated.reshape(T, HC * D) + conv_out
        del ple_dense, ple_emb

      # Fetch all dense weights for layer i in parallel
      specs: list[tuple[str, bool]] = [
        (f"{p}.attn_hyper_connection.hc_norm.weight", True),
        (f"{p}.attn_hyper_connection.input_mix_weight_down.weight", False),
        (f"{p}.attn_hyper_connection.input_mix_weight_up.weight", False),
        (f"{p}.attn_hyper_connection.block_inject_weight.weight", False),
        (f"{p}.mlp_hyper_connection.hc_norm.weight", True),
        (f"{p}.mlp_hyper_connection.input_mix_weight_down.weight", False),
        (f"{p}.mlp_hyper_connection.input_mix_weight_up.weight", False),
        (f"{p}.mlp_hyper_connection.block_inject_weight.weight", False),
        (f"{p}.mlp.gate.weight", False),
        (f"{p}.mlp.shared_expert_gate.weight", False),
        (f"{p}.mlp.shared_expert.gate_proj.weight", False),
        (f"{p}.mlp.shared_expert.up_proj.weight", False),
        (f"{p}.mlp.shared_expert.down_proj.weight", False),
      ]
      if ltype == "linear_attention":
        specs.extend([
          (f"{p}.linear_attn.in_proj_qkv.weight", False),
          (f"{p}.linear_attn.in_proj_z.weight", False),
          (f"{p}.linear_attn.in_proj_b.weight", False),
          (f"{p}.linear_attn.in_proj_a.weight", False),
          (f"{p}.linear_attn.out_proj.weight", False),
          (f"{p}.linear_attn.conv1d.weight", False),
          (f"{p}.linear_attn.A_log", False),
          (f"{p}.linear_attn.dt_bias", False),
          (f"{p}.linear_attn.norm.weight", False),
        ])
      else:
        specs.extend([
          (f"{p}.self_attn.q_proj.weight", False),
          (f"{p}.self_attn.k_proj.weight", False),
          (f"{p}.self_attn.v_proj.weight", False),
          (f"{p}.self_attn.o_proj.weight", False),
          (f"{p}.self_attn.q_norm.weight", True),
          (f"{p}.self_attn.k_norm.weight", True),
        ])
      w = hf.fetch_many_f64(specs)

      # Attention HC pre + GDN or QSA + Attention HC inject
      x_sub, inj_a = _hc_pre_f64(
        hx,
        w[f"{p}.attn_hyper_connection.hc_norm.weight"],
        w[f"{p}.attn_hyper_connection.input_mix_weight_down.weight"],
        w[f"{p}.attn_hyper_connection.input_mix_weight_up.weight"],
        w[f"{p}.attn_hyper_connection.block_inject_weight.weight"],
        HC, D, eps,
      )
      assert inj_a is not None
      if ltype == "linear_attention":
        qkv = x_sub @ w[f"{p}.linear_attn.in_proj_qkv.weight"].T
        z_all = x_sub @ w[f"{p}.linear_attn.in_proj_z.weight"].T
        b_all = x_sub @ w[f"{p}.linear_attn.in_proj_b.weight"].T
        a_all = x_sub @ w[f"{p}.linear_attn.in_proj_a.weight"].T
        conv_w = w[f"{p}.linear_attn.conv1d.weight"].reshape(-1, cfg.linear_conv_kernel_dim)
        neg_exp_a = -np.exp(w[f"{p}.linear_attn.A_log"])
        dt_bias = w[f"{p}.linear_attn.dt_bias"]
        norm_w = w[f"{p}.linear_attn.norm.weight"]

        H_K, H_V, HD_G = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim
        conv_dim = H_K * 256 + H_V * 128
        conv_st = np.zeros((cfg.linear_conv_kernel_dim - 1, conv_dim), dtype=np.float64)
        gdn_st = np.zeros((H_V, HD_G, HD_G), dtype=np.float64)
        gdn_core = np.zeros((T, H_V * HD_G), dtype=np.float64)
        for t in range(T):
          x_t = qkv[t]
          win = np.vstack([conv_st, x_t[None, :]])
          acc = np.sum(win * conv_w.T, axis=0)
          c_t = acc / (1.0 + np.exp(-acc))
          conv_st = np.vstack([conv_st[1:], x_t[None, :]])

          q = c_t[:H_K * HD_G].reshape(H_K, HD_G)
          k = c_t[H_K * HD_G:2 * H_K * HD_G].reshape(H_K, HD_G)
          v = c_t[2 * H_K * HD_G:].reshape(H_V, HD_G)
          q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps) / math.sqrt(HD_G)
          k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
          z_t = z_all[t].reshape(H_V, HD_G)
          for hv in range(H_V):
            hk = hv // (H_V // H_K)
            bt = 1.0 / (1.0 + math.exp(-float(b_all[t, hv])))
            av = float(a_all[t, hv] + dt_bias[hv])
            sp = math.log1p(math.exp(av)) if av < 20.0 else av
            dec = math.exp(float(neg_exp_a[hv]) * sp)
            gdn_st[hv] *= dec
            kv_mem = gdn_st[hv] @ k[hk]
            delta = (v[hv] - kv_mem) * bt
            gdn_st[hv] += np.outer(delta, k[hk])
            o = gdn_st[hv] @ q[hk]
            o = o / math.sqrt(float(np.mean(o * o)) + eps) * norm_w
            o = o / (1.0 + np.exp(-z_t[hv]))
            gdn_core[t, hv * HD_G:(hv + 1) * HD_G] = o
        sub_out = gdn_core @ w[f"{p}.linear_attn.out_proj.weight"].T
      else:
        H_Q, H_KV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        pos_arr = np.arange(T, dtype=np.float64)
        qg = (x_sub @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(T, H_Q, 2, HD)
        q_r = _apply_partial_rope_f64(
          _rmsnorm_f64(qg[:, :, 0, :], w[f"{p}.self_attn.q_norm.weight"], eps),
          pos_arr[:, None], cfg.rope_dim, cfg.rope_theta,
        )
        gate_r = qg[:, :, 1, :]
        k_r = _apply_partial_rope_f64(
          _rmsnorm_f64((x_sub @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(T, H_KV, HD), w[f"{p}.self_attn.k_norm.weight"], eps),
          pos_arr[:, None], cfg.rope_dim, cfg.rope_theta,
        )
        v_r = (x_sub @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(T, H_KV, HD)
        attn_out = np.zeros((T, H_Q, HD), dtype=np.float64)
        scale = 1.0 / math.sqrt(HD)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        for hq in range(H_Q):
          hkv = hq // (H_Q // H_KV)
          sc = np.where(mask, -1e30, (q_r[:, hq, :] @ k_r[:, hkv, :].T) * scale)
          pr = _softmax_f64(sc)
          attn_out[:, hq, :] = (pr @ v_r[:, hkv, :]) / (1.0 + np.exp(-gate_r[:, hq, :]))
        sub_out = attn_out.reshape(T, H_Q * HD) @ w[f"{p}.self_attn.o_proj.weight"].T
      hx = _hc_inject_f64(hx, sub_out, inj_a, HC, D)

      # MLP HC pre + independent BF16 router -> fetch ONLY active experts via HTTP Range
      x_moe, inj_m = _hc_pre_f64(
        hx,
        w[f"{p}.mlp_hyper_connection.hc_norm.weight"],
        w[f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"],
        w[f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"],
        w[f"{p}.mlp_hyper_connection.block_inject_weight.weight"],
        HC, D, eps,
      )
      assert inj_m is not None
      rt_logits = x_moe @ w[f"{p}.mlp.gate.weight"].T  # [T, 256]
      K_EXP = cfg.num_experts_per_tok
      tok_tops: list[tuple[np.ndarray, np.ndarray]] = []
      active_eids: set[int] = set()
      for t in range(T):
        pr = _softmax_f64(rt_logits[t])
        top_idx = np.argsort(-pr, kind="stable")[:K_EXP]
        top_w = pr[top_idx] / np.sum(pr[top_idx])
        tok_tops.append((top_idx, top_w))
        router_top8[i, t] = top_idx.astype(np.int32)
        active_eids.update(int(e) for e in top_idx.tolist())
      active_exp_counts.append(len(active_eids))

      inter = cfg.moe_intermediate_size
      gu_name = f"{p}.mlp.experts.gate_up_proj"
      dn_name = f"{p}.mlp.experts.down_proj"
      sorted_eids = sorted(active_eids)
      fut_gu_map = hf.pool.submit(hf.fetch_expert_runs_f64, gu_name, sorted_eids, (2 * inter, D))
      fut_dn_map = hf.pool.submit(hf.fetch_expert_runs_f64, dn_name, sorted_eids, (D, inter))
      exp_gu = fut_gu_map.result()
      exp_dn = fut_dn_map.result()

      sh_gate_w = w[f"{p}.mlp.shared_expert.gate_proj.weight"]
      sh_up_w = w[f"{p}.mlp.shared_expert.up_proj.weight"]
      sh_dn_w = w[f"{p}.mlp.shared_expert.down_proj.weight"]
      shg_w = w[f"{p}.mlp.shared_expert_gate.weight"]

      moe_out = np.zeros((T, D), dtype=np.float64)
      for t in range(T):
        xt = x_moe[t]
        top_idx, top_w = tok_tops[t]
        acc = np.zeros((D,), dtype=np.float64)
        for eid, ew in zip(top_idx.tolist(), top_w.tolist()):
          gu_w = exp_gu[eid]
          g = gu_w[:inter] @ xt
          u = gu_w[inter:] @ xt
          h = (g / (1.0 + np.exp(-g))) * u
          acc += ew * (exp_dn[eid] @ h)
        sg = sh_gate_w @ xt
        su = sh_up_w @ xt
        sh_o = sh_dn_w @ ((sg / (1.0 + np.exp(-sg))) * su)
        sh_g = 1.0 / (1.0 + math.exp(-float((shg_w @ xt)[0])))
        moe_out[t] = acc + sh_g * sh_o
      hx = _hc_inject_f64(hx, moe_out, inj_m, HC, D)
      hx_last[i] = hx[-1].astype(np.float32)

      del w, exp_gu, exp_dn, fut_gu_map, fut_dn_map
      if (i + 1) % 5 == 0:
        gc.collect()
      print(
        f"[BF16 L{i+1:02d}/40] type={ltype[:3]} active_exp={len(active_eids):2d}/256 "
        f"fetched={hf.total_bytes/1024**3:5.2f} GiB dt={time.perf_counter()-t_l0:4.1f}s "
        f"total={time.perf_counter()-t_start:5.1f}s",
        flush=True,
      )

    # Final HC mixer (has_inject=False) + LM Head (streamed in 4 parallel slices)
    fhc = hf.fetch_many_f64([
      ("model.language_model.hyper_connection_mixer.hc_norm.weight", True),
      ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", False),
      ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", False),
    ])
    final_h, _ = _hc_pre_f64(
      hx,
      fhc["model.language_model.hyper_connection_mixer.hc_norm.weight"],
      fhc["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
      fhc["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
      None, HC, D, eps,
    )
    V = cfg.vocab_size
    n_parts = 4
    v_chunk = (V + n_parts - 1) // n_parts
    futs_lm = []
    for pi in range(n_parts):
      v0 = pi * v_chunk
      vc = min(v_chunk, V - v0)
      futs_lm.append((v0, vc, hf.pool.submit(hf.slice_bf16_f64, "lm_head.weight", v0 * D * 2, (vc, D))))
    bf16_logits = np.empty((T, V), dtype=np.float32)
    for v0, vc, fut in futs_lm:
      w_part = fut.result()
      bf16_logits[:, v0:v0 + vc] = (final_h @ w_part.T).astype(np.float32)
      del w_part

    elapsed = time.perf_counter() - t_start
    print(
      f"[BF16-Ref] Completed 40L + LM head in {elapsed:.1f}s | total HTTP Range={hf.total_bytes/1024**3:.3f} GiB | "
      f"mean active experts/layer={np.mean(active_exp_counts):.1f}/256",
      flush=True,
    )
    return {
      "prompt": prompt,
      "tokens": np.asarray(toks, dtype=np.int32),
      "bf16_logits": bf16_logits,
      "bf16_hx_last": hx_last,
      "bf16_router_top8": router_top8,
      "active_exp_counts": np.asarray(active_exp_counts, dtype=np.int32),
      "total_bytes": np.int64(hf.total_bytes),
      "elapsed_s": np.float64(elapsed),
    }
  finally:
    hf.close()


def compare_packed_vs_bf16(ref: dict, model_dir: Path, tok, ple_dir: Path | None = None) -> dict:
  ple_root = ple_dir if ple_dir is not None else model_dir
  toks = ref["tokens"].tolist()
  T = len(toks)
  bf16_logits = ref["bf16_logits"]        # [T, V]
  bf16_hx_last = ref["bf16_hx_last"]      # [40, 8192]
  bf16_rtop8 = ref["bf16_router_top8"]    # [40, T, 8]

  m = load_qwen4_packed(
    model_dir,
    max_context=4096,
    ple_cache_mb=2048,
    ple_dir=ple_root,
    use_cuda_graph=True,
    prefill_chunk_size=1024,
    enable_mtp=False,
    verbose=False,
  )
  try:
    # 1. Packed 40L B=1 CUDA Graph token-by-token (all T positions logits)
    m.reset(1)
    b1_logits = np.empty_like(bf16_logits)
    for t, tid in enumerate(toks):
      b1_logits[t] = m.forward_tokens([[tid]], reset=False).numpy()[0]

    # 2. Packed 40L Prefill Graph (chunk=1024, W8A8+W4A16) last-token logits
    pf_logits_last = m.forward_tokens([toks], reset=True).numpy()[0].copy()

    # 3. Per-layer last-token hyper_x & MoE top-8 routing trace (exact B=1 eager, bit-exact with B=1 Graph)
    emb_all = m._embed_np(np.asarray([toks], dtype=np.int64))
    m.reset(1)
    ple_all = m._lookup_ple_raw([toks])
    assert ple_all is not None
    m.reset(1)
    pk_hx_last = np.empty_like(bf16_hx_last)
    pk_rtop8 = np.empty_like(bf16_rtop8)
    for t in range(T):
      pb = Tensor(np.array([t, 1, 0, 0], dtype=np.int32), dtype=dtypes.int32, device=m.device).realize()
      hx = Tensor(np.tile(emb_all[0, t:t + 1, None, :], (1, 4, 1)).reshape(1, 1, 8192).astype(np.float32), device=m.device).realize()
      ple_t = Tensor(ple_all[0, t].reshape(-1, m.ple_row_bytes), dtype=dtypes.uint8, device=m.device).realize()
      for i, l in enumerate(m.layers):
        if l.ple is not None:
          hx = m._ple_forward(i, hx, l.ple, ple_t, pb, use_pb=False)
        x_sub, inj_a = m._gated_residual_pre(hx, l.attn_hc, pos_buf=None)
        sub_a = m._gdn_forward(i, x_sub, l.gdn, pb, use_pb=False) if l.gdn is not None else m._qsa_forward(i, x_sub, l.qsa, pb, is_prefill_graph=False)
        hx = m._gated_residual_inject(hx, sub_a, inj_a, pos_buf=None)
        x_m, inj_m = m._gated_residual_pre(hx, l.mlp_hc, pos_buf=None)
        assert l.moe.router_sh_w is not None
        rl = cuda_bf16_linear(l.moe.router_sh_w, x_m.reshape(1, m.cfg.hidden_size)).realize().numpy()[0, :m.cfg.num_experts]
        pk_rtop8[i, t] = np.argsort(-rl.astype(np.float64), kind="stable")[:m.cfg.num_experts_per_tok].astype(np.int32)
        sub_m = m._moe_forward(i, x_m, l.moe, pb, is_prefill_graph=False)
        hx = m._gated_residual_inject(hx, sub_m, inj_m, pos_buf=None)
        if t == T - 1:
          pk_hx_last[i] = hx.realize().numpy()[0, 0]
      hx.realize()

    assert m.ple_meta is not None
    ple_pages = count_resident_pages(ple_root / m.ple_meta["bin_file"])

    print("\n=== [1] Per-Layer Packed B=1 vs Independent 40L HF BF16 Reference ===", flush=True)
    layer_rows = []
    for i in range(40):
      c = _cos(pk_hx_last[i], bf16_hx_last[i])
      ovs = [len(set(pk_rtop8[i, t].tolist()) & set(bf16_rtop8[i, t].tolist())) for t in range(T)]
      ov_m = float(np.mean(ovs))
      layer_rows.append((i, c, ov_m))
      if i in (0, 1, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        print(f"  L{i:02d}: hx_cos={c:.6f} | MoE top-8 overlap={ov_m:.2f}/8.0", flush=True)

    def _summarize_logits(label: str, ref_l: np.ndarray, got_l: np.ndarray) -> dict:
      c = _cos(got_l, ref_l)
      ma = float(np.max(np.abs(got_l.astype(np.float64) - ref_l.astype(np.float64))))
      mr = ma / max(1e-12, float(np.max(np.abs(ref_l.astype(np.float64)))))
      kl = _kl_div(ref_l, got_l)
      t1_r, t1_g = int(np.argmax(ref_l)), int(np.argmax(got_l))
      t5_r = np.argsort(-ref_l)[:5].tolist()
      t5_g = np.argsort(-got_l)[:5].tolist()
      t10_r = set(np.argsort(-ref_l)[:10].tolist())
      t10_g = set(np.argsort(-got_l)[:10].tolist())
      ov5 = len(set(t5_r) & set(t5_g))
      ov10 = len(t10_r & t10_g)
      print(
        f"  [{label:30s}] cos={c:.6f} max_abs={ma:.3e} max_rel={mr:.4f} KL={kl:.4f} | "
        f"top1={t1_r == t1_g} ({t1_r}/{t1_g}) top5={ov5}/5 top10={ov10}/10",
        flush=True,
      )
      pr_r = _softmax_f64(ref_l.astype(np.float64))
      pr_g = _softmax_f64(got_l.astype(np.float64))
      print("    Ref  top-5:", [(tid, tok.decode([tid]), round(float(pr_r[tid]), 4)) for tid in t5_r], flush=True)
      print("    Pack top-5:", [(tid, tok.decode([tid]), round(float(pr_g[tid]), 4)) for tid in t5_g], flush=True)
      return {"cos": c, "max_abs": ma, "max_rel": mr, "kl": kl, "top1": t1_r == t1_g, "top5": ov5, "top10": ov10}

    print(f"\n=== [2] Final 248,320-Vocab Logits (prompt={ref['prompt']!r}, T={T}, PLE mincore={ple_pages}) ===", flush=True)
    m_b1 = _summarize_logits("40L Packed B=1 vs HF BF16", bf16_logits[-1], b1_logits[-1])
    m_pf = _summarize_logits("40L Packed Prefill vs HF BF16", bf16_logits[-1], pf_logits_last)

    pos_cos = [_cos(b1_logits[t], bf16_logits[t]) for t in range(T)]
    pos_t1 = [int(np.argmax(b1_logits[t])) == int(np.argmax(bf16_logits[t])) for t in range(T)]
    pos_t5 = [len(set(np.argsort(-b1_logits[t])[:5].tolist()) & set(np.argsort(-bf16_logits[t])[:5].tolist())) for t in range(T)]
    pos_kl = [_kl_div(bf16_logits[t], b1_logits[t]) for t in range(T)]
    print(
      f"\n=== [3] All {T} Token Positions (B=1 vs 40L HF BF16) ===\n"
      f"  mean_cos={np.mean(pos_cos):.6f} (min={np.min(pos_cos):.6f}) | mean_KL={np.mean(pos_kl):.4f} | "
      f"top1_match={sum(pos_t1)}/{T} | mean_top5={np.mean(pos_t5):.2f}/5.0",
      flush=True,
    )
    return {"b1_last": m_b1, "pf_last": m_pf, "mean_cos": float(np.mean(pos_cos)), "top1_all": f"{sum(pos_t1)}/{T}", "ple_pages": ple_pages}
  finally:
    m.close()


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model-dir", type=Path, default=DEFAULT_PACKED_DIR)
  ap.add_argument("--ple-dir", type=Path, default=None, help="Directory holding ple_packed.json and ple_packed_*.bin (defaults to --model-dir)")
  ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
  ap.add_argument("--cache-npz", type=Path, default=DEFAULT_CACHE_NPZ)
  ap.add_argument("--reuse-cache", action="store_true", default=False, help="Reuse existing cached 40L BF16 reference NPZ")
  ap.add_argument("--workers", type=int, default=16)
  ap.add_argument("--min-last-cos", type=float, default=0.985)
  ap.add_argument("--min-mean-cos", type=float, default=0.97)
  ap.add_argument("--max-last-kl", type=float, default=0.05)
  args = ap.parse_args()

  ple_dir = args.ple_dir if args.ple_dir is not None else args.model_dir
  tok = load_qwen4_tokenizer(args.model_dir)
  cfg = Qwen4Config.from_hf_config(json.loads((args.model_dir / "config.json").read_text(encoding="utf-8")), max_context=4096)
  ple_meta = json.loads((ple_dir / "ple_packed.json").read_text(encoding="utf-8"))
  toks = tok.encode(args.prompt)
  print(f"[prompt] {args.prompt!r} -> {len(toks)} tokens: {toks}", flush=True)

  if args.reuse_cache and args.cache_npz.is_file():
    data = dict(np.load(args.cache_npz, allow_pickle=False))
    cached_prompt = str(data["prompt"].item())
    cached_tokens = np.asarray(data["tokens"], dtype=np.int64)
    if cached_prompt != args.prompt or not np.array_equal(cached_tokens, np.asarray(toks, dtype=np.int64)):
      raise SystemExit(
        f"[FAIL] Cached BF16 reference {args.cache_npz} prompt/tokens mismatch requested --prompt "
        f"(cached={cached_prompt!r} [{cached_tokens.size} tok], requested={args.prompt!r} [{len(toks)} tok]). "
        f"Re-run without --reuse-cache or pass matching --prompt/--cache-npz."
      )
    data["prompt"] = cached_prompt
    print(f"[BF16-Ref] Reusing cached 40L BF16 reference from {args.cache_npz}", flush=True)
  else:
    data = run_bf16_ref_40l(args.prompt, toks, cfg, ple_meta, workers=args.workers)
    args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      args.cache_npz,
      prompt=np.array(data["prompt"]),
      tokens=data["tokens"],
      bf16_logits=data["bf16_logits"],
      bf16_hx_last=data["bf16_hx_last"],
      bf16_router_top8=data["bf16_router_top8"],
      active_exp_counts=data["active_exp_counts"],
      total_bytes=data["total_bytes"],
      elapsed_s=data["elapsed_s"],
    )
    print(f"[BF16-Ref] Cached golden reference ({args.cache_npz.stat().st_size/1024**2:.1f} MiB) -> {args.cache_npz}", flush=True)

  res = compare_packed_vs_bf16(data, args.model_dir, tok, ple_dir=ple_dir)
  failures: list[str] = []
  if res["b1_last"]["cos"] < args.min_last_cos:
    failures.append(f"b1_last.cos={res['b1_last']['cos']:.6f} < {args.min_last_cos}")
  if res["pf_last"]["cos"] < args.min_last_cos:
    failures.append(f"pf_last.cos={res['pf_last']['cos']:.6f} < {args.min_last_cos}")
  if res["b1_last"]["kl"] > args.max_last_kl:
    failures.append(f"b1_last.kl={res['b1_last']['kl']:.4f} > {args.max_last_kl}")
  if res["pf_last"]["kl"] > args.max_last_kl:
    failures.append(f"pf_last.kl={res['pf_last']['kl']:.4f} > {args.max_last_kl}")
  if not res["b1_last"]["top1"]:
    failures.append("b1_last.top1 mismatch")
  if not res["pf_last"]["top1"]:
    failures.append("pf_last.top1 mismatch")
  if res["mean_cos"] < args.min_mean_cos:
    failures.append(f"mean_cos={res['mean_cos']:.6f} < {args.min_mean_cos}")
  if res["ple_pages"] != 0:
    failures.append(f"ple_pages={res['ple_pages']} != 0")
  if failures:
    print(f"\n[FAIL] 40L HF BF16 gate failed: {'; '.join(failures)}", flush=True)
    raise SystemExit(1)
  print("\n[PASS] 40L HF BF16 gate passed.", flush=True)


if __name__ == "__main__":
  main()
