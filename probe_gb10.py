"""M0 live zero-large-download HTTP Range probe against Qwen/Qwen4-35B-A3B on DGX Spark GB10."""

from __future__ import annotations

import time
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

from bf16x_qwen4 import (
  cuda_bf16x_hc_down_inj,
  cuda_bf16x_hc_up_mix,
  cuda_dense_bf16x_gemm,
  pack_bf16_to_bf16x,
)
from checkpoint import QWEN4_35B_A3B, Shard, fetch_json
from cuda_kernels_qwen4 import (
  cuda_bf16_ple_decode,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_ple_decode,
  cuda_nvfp4_moe_gate_up_silu,
  cuda_nvfp4_ple_decode,
  cuda_nvfp4_sep_gemv,
)
from ple_nvme import decode_ple_rows_f64, fetch_ple_meta_and_rows_hf
from quant_sm121 import (
  dequant_mxfp8,
  dequant_nvfp4,
  quantize_mxfp8_cuda,
  quantize_nvfp4_cuda,
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
  u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
  return (u16 << 16).view(np.float32).reshape(shape).copy()


def _bench_jit(fn, warmup: int = 5, iters: int = 100) -> float:
  for _ in range(warmup):
    fn()
  Device["CUDA"].synchronize()
  t0 = time.perf_counter()
  for _ in range(iters):
    fn()
  Device["CUDA"].synchronize()
  return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
  rng = np.random.default_rng(2026)
  idx = fetch_json("model.safetensors.index.json", checkpoint=QWEN4_35B_A3B)["weight_map"]
  shard_cache: dict[str, Shard] = {}

  def get_shard(tname: str) -> Shard:
    sh = idx[tname]
    if sh not in shard_cache:
      shard_cache[sh] = Shard(sh, checkpoint=QWEN4_35B_A3B)
    return shard_cache[sh]

  print("=== 1. Real Layer 0 Routed Expert 0 (NVFP4 quant_cos, GPU vs FP64, & top-8 MoE timing) ===", flush=True)
  gu_name = "model.language_model.layers.0.mlp.experts.gate_up_proj"
  dn_name = "model.language_model.layers.0.mlp.experts.down_proj"
  # Fetch expert 0 only: gate_up_proj[0] = [1024, 2048] BF16 (4 MB), down_proj[0] = [2048, 512] BF16 (2 MB)
  gu0_raw = get_shard(gu_name).tensor_slice(gu_name, 0, 1024 * 2048 * 2)
  dn0_raw = get_shard(dn_name).tensor_slice(dn_name, 0, 2048 * 512 * 2)
  gu0 = _bf16_bytes_to_f32(gu0_raw, (1024, 2048))
  g0, u0 = gu0[:512], gu0[512:]
  d0 = _bf16_bytes_to_f32(dn0_raw, (2048, 512))

  wg_t, sg_t, s2g_t = quantize_nvfp4_cuda(Tensor(g0, device="CUDA").realize())
  wu_t, su_t, s2u_t = quantize_nvfp4_cuda(Tensor(u0, device="CUDA").realize())
  wd_t, sd_t, s2d_t = quantize_nvfp4_cuda(Tensor(d0, device="CUDA").realize())
  Tensor.realize(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, wd_t, sd_t, s2d_t)

  for lbl, orig, wt, st, s2t in (
    ("L0.E0.gate", g0, wg_t, sg_t, s2g_t),
    ("L0.E0.up  ", u0, wu_t, su_t, s2u_t),
    ("L0.E0.down", d0, wd_t, sd_t, s2d_t),
  ):
    dq = dequant_nvfp4(wt.numpy(), st.numpy(), float(s2t.numpy()[0]))
    cos = _cos_sim(orig, dq)
    x_test = (rng.standard_normal((1, orig.shape[1])) * 0.2).astype(np.float32)
    y_gpu = cuda_nvfp4_sep_gemv(wt, st, s2t, Tensor(x_test, device="CUDA").realize()).realize().numpy()[0]
    y_ref = dq @ x_test[0].astype(np.float64)
    rel = float(np.max(np.abs(y_gpu - y_ref)) / (np.max(np.abs(y_ref)) + 1e-12))
    print(f"  {lbl} {tuple(orig.shape)} | NVFP4 quant_cos={cos:.6f} | GPU vs FP64 max_rel_err={rel:.3e}", flush=True)

  # Benchmark 1-layer top-8 NVFP4 MoE B=1 decode using real quantized weights tiled to 8 experts
  wg8 = Tensor(np.tile(wg_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  sg8 = Tensor(np.tile(sg_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  s2g8 = Tensor(np.tile(s2g_t.numpy(), 8), device="CUDA").realize()
  wu8 = Tensor(np.tile(wu_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  su8 = Tensor(np.tile(su_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  s2u8 = Tensor(np.tile(s2u_t.numpy(), 8), device="CUDA").realize()
  wd8 = Tensor(np.tile(wd_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  sd8 = Tensor(np.tile(sd_t.numpy()[None], (8, 1, 1)), device="CUDA").realize()
  s2d8 = Tensor(np.tile(s2d_t.numpy(), 8), device="CUDA").realize()
  sel8 = Tensor(np.arange(8, dtype=np.int32).reshape(1, 8), device="CUDA").realize()
  x_d = Tensor((rng.standard_normal((1, 2048)) * 0.2).astype(np.float32), device="CUDA").realize()

  @TinyJit
  def run_moe_1l():
    mid = cuda_nvfp4_moe_gate_up_silu(wg8, sg8, s2g8, wu8, su8, s2u8, x_d, sel8, x_share=8)
    out = cuda_nvfp4_sep_gemv(wd8, sd8, s2d8, mid, sel=sel8, x_share=1)
    return out.realize()

  moe_1l_ms = _bench_jit(run_moe_1l)
  moe_bytes = 8 * (2 * 512 * 2048 + 2048 * 512) * 9 / 16
  print(f"  [TinyJit B=1] 1L Top-8 NVFP4 MoE: {moe_1l_ms:.4f} ms ({moe_bytes / (moe_1l_ms * 1e6):.1f} GB/s) -> 40L = {moe_1l_ms * 40:.2f} ms", flush=True)

  print("\n=== 2. Real Layer 0 GDN & Layer 3 QSA Dense Projections (MXFP8 quant_cos, GPU vs FP64, & timing) ===", flush=True)
  dense_targets = [
    ("L0.gdn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", (8192, 2048)),
    ("L0.gdn.in_proj_z  ", "model.language_model.layers.0.linear_attn.in_proj_z.weight", (4096, 2048)),
    ("L0.gdn.out_proj   ", "model.language_model.layers.0.linear_attn.out_proj.weight", (2048, 4096)),
    ("L3.qsa.q_proj     ", "model.language_model.layers.3.self_attn.q_proj.weight", (8192, 2048)),
    ("L3.qsa.k_proj     ", "model.language_model.layers.3.self_attn.k_proj.weight", (512, 2048)),
    ("L3.qsa.v_proj     ", "model.language_model.layers.3.self_attn.v_proj.weight", (512, 2048)),
    ("L3.qsa.o_proj     ", "model.language_model.layers.3.self_attn.o_proj.weight", (2048, 4096)),
    ("L3.qsa.idx_qk     ", "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", (640, 2048)),
  ]
  mx_tensors = {}
  for lbl, tname, shape in dense_targets:
    raw = get_shard(tname).tensor_bytes(tname)
    w_f32 = _bf16_bytes_to_f32(raw, shape)
    w8_t, s8_t = quantize_mxfp8_cuda(Tensor(w_f32, device="CUDA").realize())
    Tensor.realize(w8_t, s8_t)
    mx_tensors[lbl.strip()] = (w8_t, s8_t, shape)
    dq8 = dequant_mxfp8(w8_t.numpy(), s8_t.numpy())
    cos8 = _cos_sim(w_f32, dq8)
    x_test = (rng.standard_normal((1, shape[1])) * 0.2).astype(np.float32)
    y_gpu = cuda_mxfp8_dense_gemm(w8_t, s8_t, Tensor(x_test, device="CUDA").realize()).realize().numpy()[0]
    y_ref = dq8 @ x_test[0].astype(np.float64)
    rel = float(np.max(np.abs(y_gpu - y_ref)) / (np.max(np.abs(y_ref)) + 1e-12))
    print(f"  {lbl} {shape} | MXFP8 quant_cos={cos8:.6f} | GPU vs FP64 max_rel_err={rel:.3e}", flush=True)

  # Benchmark 1L GDN dense projections (fused qkv+z + out_proj) and 1L QSA dense projections
  gdn_in_w = mx_tensors["L0.gdn.in_proj_qkv"][0].cat(mx_tensors["L0.gdn.in_proj_z"][0], dim=0).contiguous().realize()
  gdn_in_s = mx_tensors["L0.gdn.in_proj_qkv"][1].cat(mx_tensors["L0.gdn.in_proj_z"][1], dim=0).contiguous().realize()
  gdn_out_w, gdn_out_s, _ = mx_tensors["L0.gdn.out_proj"]
  x_4096 = Tensor((rng.standard_normal((1, 4096)) * 0.2).astype(np.float32), device="CUDA").realize()

  @TinyJit
  def run_gdn_dense_1l():
    y1 = cuda_mxfp8_dense_gemm(gdn_in_w, gdn_in_s, x_d)
    y2 = cuda_mxfp8_dense_gemm(gdn_out_w, gdn_out_s, x_4096)
    Tensor.realize(y1, y2)
    return y2

  gdn_d_ms = _bench_jit(run_gdn_dense_1l)
  gdn_d_bytes = (12288 * 2048 + 2048 * 4096) * (33 / 32)
  print(f"  [TinyJit B=1] 1L GDN MXFP8 dense: {gdn_d_ms:.4f} ms ({gdn_d_bytes / (gdn_d_ms * 1e6):.1f} GB/s) -> 30L = {gdn_d_ms * 30:.2f} ms", flush=True)

  qsa_in_w = mx_tensors["L3.qsa.q_proj"][0].cat(
    mx_tensors["L3.qsa.k_proj"][0], mx_tensors["L3.qsa.v_proj"][0], mx_tensors["L3.qsa.idx_qk"][0], dim=0
  ).contiguous().realize()
  qsa_in_s = mx_tensors["L3.qsa.q_proj"][1].cat(
    mx_tensors["L3.qsa.k_proj"][1], mx_tensors["L3.qsa.v_proj"][1], mx_tensors["L3.qsa.idx_qk"][1], dim=0
  ).contiguous().realize()
  qsa_out_w, qsa_out_s, _ = mx_tensors["L3.qsa.o_proj"]

  @TinyJit
  def run_qsa_dense_1l():
    y1 = cuda_mxfp8_dense_gemm(qsa_in_w, qsa_in_s, x_d)
    y2 = cuda_mxfp8_dense_gemm(qsa_out_w, qsa_out_s, x_4096)
    Tensor.realize(y1, y2)
    return y2

  qsa_d_ms = _bench_jit(run_qsa_dense_1l)
  qsa_d_bytes = (9856 * 2048 + 2048 * 4096) * (33 / 32)
  print(f"  [TinyJit B=1] 1L QSA MXFP8 dense: {qsa_d_ms:.4f} ms ({qsa_d_bytes / (qsa_d_ms * 1e6):.1f} GB/s) -> 10L = {qsa_d_ms * 10:.2f} ms", flush=True)

  print("\n=== 3. Real Layer 0 Hyper-Connection (bf16x lossless parity & timing) ===", flush=True)
  hc_dn_k = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
  hc_up_k = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"
  hc_ij_k = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"
  hc_dn = _bf16_bytes_to_f32(get_shard(hc_dn_k).tensor_bytes(hc_dn_k), (256, 8192))
  hc_up = _bf16_bytes_to_f32(get_shard(hc_up_k).tensor_bytes(hc_up_k), (8192, 256))
  hc_ij = _bf16_bytes_to_f32(get_shard(hc_ij_k).tensor_bytes(hc_ij_k), (4, 8192))
  di_u16 = (np.vstack([hc_dn, hc_ij]).view(np.uint32) >> 16).astype(np.uint16)
  up_perm = hc_up.reshape(4, 2048, 256).transpose(1, 0, 2).reshape(8192, 256)
  up_u16 = (up_perm.view(np.uint32) >> 16).astype(np.uint16)
  di_pk = pack_bf16_to_bf16x(Tensor(di_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(), 260, 8192)
  up_pk = pack_bf16_to_bf16x(Tensor(up_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(), 8192, 256)
  xn_t = Tensor((rng.standard_normal((1, 8192)) * 0.25).astype(np.float32), device="CUDA").realize()

  @TinyJit
  def run_hc_1():
    mid, inj = cuda_bf16x_hc_down_inj(*di_pk[:4], xn_t, M=1, LR=256, HC=4, I=8192, has_inject=True)
    mx = cuda_bf16x_hc_up_mix(*up_pk[:4], mid, xn_t, M=1, D=2048, LR=256, hc_count=4)
    Tensor.realize(mx, inj)
    return mx

  hc_1_ms = _bench_jit(run_hc_1)
  print(f"  [TinyJit B=1] 1x bf16x HC (down+inj+up_mix): {hc_1_ms:.4f} ms -> 81x (40L*2 + final) = {hc_1_ms * 81:.2f} ms", flush=True)

  print("\n=== 4. Real Layer 1 PLE Embedding (16 hashed rows for [42, 73, 19] + 256 shard_0 rows: BF16 vs MXFP8 vs NVFP4) ===", flush=True)
  ple_meta, rids, raw_bf16_16 = fetch_ple_meta_and_rows_hf([42, 73, 19], checkpoint=QWEN4_35B_A3B)
  s0_k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
  raw_bf16_256 = np.frombuffer(get_shard(s0_k).tensor_slice(s0_k, 0, 256 * 128 * 2), dtype=np.uint8).reshape(256, 256)
  all_bf16 = np.vstack([raw_bf16_16, raw_bf16_256])
  ple_f32 = decode_ple_rows_f64(all_bf16, fmt="bf16").astype(np.float32)

  # Measure MXFP8 vs NVFP4 quality on REAL Qwen4 PLE rows
  p8_w, p8_s = quantize_mxfp8_cuda(Tensor(ple_f32, device="CUDA").realize())
  p4_w, p4_s, p4_s2 = quantize_nvfp4_cuda(Tensor(ple_f32, device="CUDA").realize())
  Tensor.realize(p8_w, p8_s, p4_w, p4_s, p4_s2)

  raw_p8 = np.concatenate([p8_w.numpy(), p8_s.numpy()], axis=-1)
  raw_p4 = np.concatenate([p4_w.numpy(), p4_s.numpy()], axis=-1)
  s2_val = float(p4_s2.numpy()[0])

  gpu_bf16 = cuda_bf16_ple_decode(Tensor(all_bf16, device="CUDA").realize(), row_dim=128).realize().numpy()
  gpu_mxfp8 = cuda_mxfp8_ple_decode(Tensor(raw_p8, device="CUDA").realize(), row_dim=128).realize().numpy()
  gpu_nvfp4 = cuda_nvfp4_ple_decode(Tensor(raw_p4, device="CUDA").realize(), p4_s2, row_dim=128).realize().numpy()

  cos_p8 = _cos_sim(ple_f32, gpu_mxfp8)
  cos_p4 = _cos_sim(ple_f32, gpu_nvfp4)
  err_bf16 = float(np.max(np.abs(gpu_bf16 - ple_f32)))
  err_p8 = float(np.max(np.abs(gpu_mxfp8 - decode_ple_rows_f64(raw_p8, fmt="mxfp8"))))
  err_p4 = float(np.max(np.abs(gpu_nvfp4 - decode_ple_rows_f64(raw_p4, fmt="nvfp4", scale2=s2_val))))
  print(f"  PLE total_rows={ple_meta['total_rows']:,} row_dim={ple_meta['row_dim']} | last_token rids[:4]={rids[-1, :4].tolist()}", flush=True)
  print(f"  PLE BF16  (256 B/row, 38.15 GiB): quant_cos=1.000000 | GPU vs FP64 max_abs={err_bf16:.3e}", flush=True)
  print(f"  PLE MXFP8 (132 B/row, 19.67 GiB): quant_cos={cos_p8:.6f} | GPU vs FP64 max_abs={err_p8:.3e}", flush=True)
  print(f"  PLE NVFP4 ( 72 B/row, 10.73 GiB): quant_cos={cos_p4:.6f} | GPU vs FP64 max_abs={err_p4:.3e}", flush=True)

  print("\n=== 5. LM Head [248320, 2048] bf16x lossless timing ===", flush=True)
  # Verify lossless parity on 4096 real rows via HTTP Range + benchmark full 248320x2048
  lm_k = "lm_head.weight"
  lm_slice = _bf16_bytes_to_f32(get_shard(lm_k).tensor_slice(lm_k, 0, 4096 * 2048 * 2), (4096, 2048))
  lm_u16 = (lm_slice.view(np.uint32) >> 16).astype(np.uint16)
  lm_pk_s = pack_bf16_to_bf16x(Tensor(lm_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(), 4096, 2048)
  y_lm = cuda_dense_bf16x_gemm(*lm_pk_s[:4], x_d, 1, 4096, 2048).realize().numpy()[0]
  y_lm_ref = lm_slice.astype(np.float64) @ x_d.numpy()[0].astype(np.float64)
  lm_rel = float(np.max(np.abs(y_lm - y_lm_ref)) / (np.max(np.abs(y_lm_ref)) + 1e-12))

  lm_full_bf16 = Tensor.zeros((248320, 2048), dtype=dtypes.bfloat16, device="CUDA").realize()
  lm_pk_full = pack_bf16_to_bf16x(lm_full_bf16, 248320, 2048)

  @TinyJit
  def run_lm_full():
    return cuda_dense_bf16x_gemm(*lm_pk_full[:4], x_d, 1, 248320, 2048).realize()

  lm_ms = _bench_jit(run_lm_full)
  lm_bytes = 248320 * 2048 * 1.5
  print(f"  LM Head real 4096-row bf16x vs FP64 max_rel_err={lm_rel:.3e}", flush=True)
  print(f"  [TinyJit B=1] Full LM Head [248320, 2048] bf16x: {lm_ms:.4f} ms ({lm_bytes / (lm_ms * 1e6):.1f} GB/s)", flush=True)

  proj_ms = moe_1l_ms * 40 + gdn_d_ms * 30 + qsa_d_ms * 10 + hc_1_ms * 81 + lm_ms + 3.5  # +~3.5ms for GDN rec/QSA/shared/router/norms
  print(f"\n=== Projected GB10 B=1 Pure Decode Budget (NO MTP) ===", flush=True)
  print(f"  40L NVFP4 MoE ({moe_1l_ms*40:.2f}) + 30L GDN MXFP8 ({gdn_d_ms*30:.2f}) + 10L QSA MXFP8 ({qsa_d_ms*10:.2f}) + 81x HC bf16x ({hc_1_ms*81:.2f}) + LM bf16x ({lm_ms:.2f}) + ~3.50 misc = {proj_ms:.2f} ms/tok (~{1000.0/proj_ms:.1f} tok/s)", flush=True)


if __name__ == "__main__":
  main()
