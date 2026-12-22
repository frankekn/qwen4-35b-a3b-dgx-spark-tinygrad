"""Blackwell sm_121a NVFP4 & MXFP8 quantizers and exact FP64 references for Qwen4-35B-A3B.

NVFP4 (block-16 E2M1 + E4M3FN scale + F32 global scale2):
  - weight_u8: [O, K//2] uint8 (low nibble = even col, high nibble = odd col)
  - scale_u8:  [O, K//16] uint8 (non-negative finite E4M3FN 0x00..0x7E)
  - scale2:    float32 scalar (global_amax / (6.0 * 448.0))

MXFP8 (block-32 E4M3FN + UE8M0 power-of-2 scale):
  - weight_u8: [O, K] uint8 (signed finite E4M3FN, never 0x7F/0xFF)
  - scale_u8:  [O, K//32] uint8 (UE8M0 code 0..254 => 2^(code - 127))
"""

from __future__ import annotations

import math

import numpy as np
from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import ceildiv
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops

from cuda_runtime import _as_contig, _compile_cuda_fp4

E2M1_LUT = np.array(
  [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
  dtype=np.float64,
)


def _build_e4m3fn_lut() -> np.ndarray:
  lut = np.empty(256, dtype=np.float64)
  for code in range(256):
    sign = -1.0 if (code & 0x80) else 1.0
    mag = code & 0x7F
    if mag == 0x7F:
      lut[code] = math.nan
    else:
      exp, mant = divmod(mag, 8)
      if exp == 0:
        lut[code] = sign * math.ldexp(mant, -9)
      else:
        lut[code] = sign * math.ldexp(8 + mant, exp - 10)
  return lut


def _build_ue8m0_lut() -> np.ndarray:
  lut = np.empty(256, dtype=np.float64)
  for code in range(255):
    lut[code] = math.ldexp(1.0, code - 127)
  lut[255] = math.nan
  return lut


E4M3FN_LUT = _build_e4m3fn_lut()
E4M3FN_POS_LUT = E4M3FN_LUT[:127]  # 0x00..0x7E (0.0 .. 448.0), strictly increasing
UE8M0_LUT = _build_ue8m0_lut()


def dequant_nvfp4(weight_u8: np.ndarray, scale_u8: np.ndarray, scale2_f32: float) -> np.ndarray:
  """Exact FP64 reference dequantization of Blackwell NVFP4."""
  if weight_u8.dtype != np.uint8 or scale_u8.dtype != np.uint8:
    raise ValueError("weight_u8 and scale_u8 must be uint8")
  k_half = weight_u8.shape[-1]
  k = k_half * 2
  if k % 16 != 0 or scale_u8.shape != (*weight_u8.shape[:-1], k // 16):
    raise ValueError(f"NVFP4 shape mismatch: weight={weight_u8.shape}, scale={scale_u8.shape}")
  if scale_u8.size and int(scale_u8.max()) >= 0x7F:
    raise ValueError(f"NVFP4 scale_u8 contains NaN/negative: max=0x{int(scale_u8.max()):02x}")
  lo = E2M1_LUT[weight_u8 & np.uint8(0x0F)]
  hi = E2M1_LUT[weight_u8 >> np.uint8(4)]
  vals = np.empty((*weight_u8.shape[:-1], k), dtype=np.float64)
  vals[..., 0::2] = lo
  vals[..., 1::2] = hi
  sc = E4M3FN_LUT[scale_u8] * float(scale2_f32)
  return (vals.reshape(*weight_u8.shape[:-1], k // 16, 16) * sc[..., None]).reshape(*weight_u8.shape[:-1], k)


def dequant_mxfp8(weight_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
  """Exact FP64 reference dequantization of OCP/Blackwell MXFP8."""
  if weight_u8.dtype != np.uint8 or scale_u8.dtype != np.uint8:
    raise ValueError("weight_u8 and scale_u8 must be uint8")
  k = weight_u8.shape[-1]
  if k % 32 != 0 or scale_u8.shape != (*weight_u8.shape[:-1], k // 32):
    raise ValueError(f"MXFP8 shape mismatch: weight={weight_u8.shape}, scale={scale_u8.shape}")
  if scale_u8.size and int(scale_u8.max()) == 255:
    raise ValueError("MXFP8 scale_u8 contains NaN (0xFF)")
  vals = E4M3FN_LUT[weight_u8]
  if np.isnan(vals).any():
    raise ValueError("MXFP8 E4M3FN weight contains NaN")
  sc = UE8M0_LUT[scale_u8]
  return (vals.reshape(*weight_u8.shape[:-1], k // 32, 32) * sc[..., None]).reshape(*weight_u8.shape[:-1], k)


def _quant_e4m3fn_pos_np(vals: np.ndarray) -> np.ndarray:
  """Round non-negative float values to nearest-even finite E4M3FN byte (0x00..0x7E)."""
  x = np.clip(vals.astype(np.float64), 0.0, 448.0)
  idx = np.clip(np.searchsorted(E4M3FN_POS_LUT, x, side="left"), 0, 126)
  prev_idx = np.clip(idx - 1, 0, 126)
  d_hi = np.abs(E4M3FN_POS_LUT[idx] - x)
  d_lo = np.abs(x - E4M3FN_POS_LUT[prev_idx])
  tie = d_hi == d_lo
  choose_lo = (d_lo < d_hi) | (tie & ((prev_idx & 1) == 0))
  return np.where(choose_lo, prev_idx, idx).astype(np.uint8)


def _quant_e4m3fn_signed_np(vals: np.ndarray) -> np.ndarray:
  """Round signed float values to nearest-even finite E4M3FN byte (mag 0x00..0x7E)."""
  sign = (vals < 0.0).astype(np.uint8) << np.uint8(7)
  mag = _quant_e4m3fn_pos_np(np.abs(vals))
  return (sign | mag).astype(np.uint8)


def _quant_e2m1_np(vals: np.ndarray) -> np.ndarray:
  """Round float values to nearest-even E2M1 4-bit code (sign in bit 3)."""
  sign = (vals < 0.0).astype(np.uint8) << np.uint8(3)
  ax = np.abs(vals.astype(np.float64))
  code = np.zeros(ax.shape, dtype=np.uint8)
  code = np.where(ax > 0.25, np.uint8(1), code)
  code = np.where(ax >= 0.75, np.uint8(2), code)
  code = np.where(ax > 1.25, np.uint8(3), code)
  code = np.where(ax >= 1.75, np.uint8(4), code)
  code = np.where(ax > 2.50, np.uint8(5), code)
  code = np.where(ax >= 3.50, np.uint8(6), code)
  code = np.where(ax > 5.00, np.uint8(7), code)
  return (sign | code).astype(np.uint8)


def quantize_nvfp4_np(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  """Exact CPU NumPy NVFP4 quantizer (reference for unit tests)."""
  if w_f32.ndim != 2 or w_f32.shape[1] % 16 != 0:
    raise ValueError(f"Expected 2D [O, K] with K%16==0, got {w_f32.shape}")
  O, K = w_f32.shape
  w = np.ascontiguousarray(w_f32, dtype=np.float32)
  global_amax = float(np.max(np.abs(w))) if w.size else 0.0
  scale2 = float(np.float32(global_amax / (6.0 * 448.0))) if global_amax > 0.0 else 1.0

  blks = w.reshape(O, K // 16, 16)
  b_amax = np.max(np.abs(blks), axis=-1)
  s_raw = b_amax / (6.0 * scale2) if scale2 > 0.0 else np.zeros_like(b_amax)
  s_u8 = _quant_e4m3fn_pos_np(s_raw)
  eff_s = (E4M3FN_LUT[s_u8] * scale2).astype(np.float32)
  inv_s = np.where(eff_s > 0.0, 1.0 / np.where(eff_s > 0.0, eff_s, 1.0), 0.0).astype(np.float32)
  q_codes = _quant_e2m1_np(blks * inv_s[..., None])
  q_flat = q_codes.reshape(O, K)
  w_u8 = (q_flat[:, 0::2] | (q_flat[:, 1::2] << np.uint8(4))).astype(np.uint8)
  return w_u8, s_u8, scale2


def quantize_mxfp8_np(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Exact CPU NumPy MXFP8 quantizer (block-32 UE8M0 + finite E4M3FN)."""
  if w_f32.ndim != 2 or w_f32.shape[1] % 32 != 0:
    raise ValueError(f"Expected 2D [O, K] with K%32==0, got {w_f32.shape}")
  O, K = w_f32.shape
  w = np.ascontiguousarray(w_f32, dtype=np.float32)
  blks = w.reshape(O, K // 32, 32)
  b_amax = np.max(np.abs(blks), axis=-1).astype(np.float32)
  r = np.maximum(b_amax / np.float32(448.0), np.float32(math.ldexp(1.0, -127))).astype(np.float32)
  u = r.view(np.uint32)
  exp_b = (u >> np.uint32(23)) & np.uint32(0xFF)
  mant = u & np.uint32(0x7FFFFF)
  code_i = exp_b.astype(np.int32) + (mant != 0).astype(np.int32)
  s_u8 = np.where(b_amax == 0.0, 0, np.clip(code_i, 0, 254)).astype(np.uint8)
  inv_s = np.where(b_amax == 0.0, 0.0, np.ldexp(1.0, 127 - s_u8.astype(np.int32))).astype(np.float32)
  w_u8 = _quant_e4m3fn_signed_np(blks * inv_s[..., None]).reshape(O, K)
  return w_u8, s_u8


_QUANT_NVFP4_WEIGHT_SRC = r"""
#include <cuda_fp8.h>

__device__ __forceinline__ unsigned char f32_to_e4m3_pos(float x) {
  if (x <= 0.0f) return 0;
  if (x >= 448.0f) return 0x7Eu;
  __nv_fp8_e4m3 f = __nv_fp8_e4m3(x);
  unsigned char b = *reinterpret_cast<unsigned char*>(&f);
  if ((b & 0x7Fu) >= 0x7Fu) return 0x7Eu;
  return b & 0x7Fu;
}

__device__ __forceinline__ float e4m3_pos_to_f32(unsigned char b) {
  __nv_fp8_e4m3 f;
  *reinterpret_cast<unsigned char*>(&f) = b;
  return (float)f;
}

__device__ __forceinline__ unsigned char f32_to_e2m1(float v) {
  unsigned char s = (v < 0.0f) ? 8u : 0u;
  float ax = fabsf(v);
  unsigned char c = 0u;
  if (ax > 5.00f) c = 7u;
  else if (ax >= 3.50f) c = 6u;
  else if (ax > 2.50f) c = 5u;
  else if (ax >= 1.75f) c = 4u;
  else if (ax > 1.25f) c = 3u;
  else if (ax >= 0.75f) c = 2u;
  else if (ax > 0.25f) c = 1u;
  return (unsigned char)(s | c);
}

extern "C" __global__ void __launch_bounds__(256) quant_nvfp4_w_kernel(
    unsigned char* __restrict__ w_u8,
    unsigned char* __restrict__ s_u8,
    const float* __restrict__ w_f32,
    const float* __restrict__ scale2_ptr,
    const int* __restrict__ n_blocks_ptr) {
  int n_blocks = n_blocks_ptr[0];
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  float scale2 = scale2_ptr[0];
  const float* src = w_f32 + (size_t)b * 16;
  float vals[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; i++) {
    float v = src[i];
    vals[i] = v;
    float av = fabsf(v);
    if (av > amax) amax = av;
  }
  float s_raw = (scale2 > 0.0f) ? (amax / (6.0f * scale2)) : 0.0f;
  unsigned char sb = f32_to_e4m3_pos(s_raw);
  s_u8[b] = sb;
  float eff = e4m3_pos_to_f32(sb) * scale2;
  float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
  unsigned char* dst = w_u8 + (size_t)b * 8;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    unsigned char lo = f32_to_e2m1(vals[2 * i] * inv);
    unsigned char hi = f32_to_e2m1(vals[2 * i + 1] * inv);
    dst[i] = (unsigned char)(lo | (hi << 4));
  }
}
"""


_QUANT_MXFP8_WEIGHT_SRC = r"""
#include <cuda_fp8.h>

__device__ __forceinline__ unsigned char f32_to_e4m3_signed(float x) {
  if (x > 448.0f) x = 448.0f;
  if (x < -448.0f) x = -448.0f;
  __nv_fp8_e4m3 f = __nv_fp8_e4m3(x);
  unsigned char b = *reinterpret_cast<unsigned char*>(&f);
  if ((b & 0x7Fu) == 0x7Fu) b = (unsigned char)((b & 0x80u) | 0x7Eu);
  return b;
}

extern "C" __global__ void __launch_bounds__(256) quant_mxfp8_w_kernel(
    unsigned char* __restrict__ w_u8,
    unsigned char* __restrict__ s_u8,
    const float* __restrict__ w_f32,
    const int* __restrict__ n_blocks_ptr) {
  int n_blocks = n_blocks_ptr[0];
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const float* src = w_f32 + (size_t)b * 32;
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    float av = fabsf(src[i]);
    if (av > amax) amax = av;
  }
  unsigned char code = 0u;
  float inv_s = 0.0f;
  if (amax > 0.0f) {
    float r = amax * (1.0f / 448.0f);
    unsigned int u = __float_as_uint(r);
    int exp_b = (int)((u >> 23) & 0xFFu);
    int mant = (int)(u & 0x7FFFFFu);
    int c = exp_b + (mant != 0 ? 1 : 0);
    if (c < 0) c = 0;
    if (c > 254) c = 254;
    code = (unsigned char)c;
    inv_s = ldexpf(1.0f, 127 - c);
  }
  s_u8[b] = code;
  unsigned char* dst = w_u8 + (size_t)b * 32;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    dst[i] = f32_to_e4m3_signed(src[i] * inv_s);
  }
}
"""


_DEQUANT_MXFP8_WEIGHT_SRC = r"""
#include <cuda_fp8.h>

__device__ __forceinline__ float e4m3_signed_to_f32(unsigned char b) {
  __nv_fp8_e4m3 f;
  *reinterpret_cast<unsigned char*>(&f) = b;
  return (float)f;
}

extern "C" __global__ void __launch_bounds__(256) dequant_mxfp8_w_kernel(
    float* __restrict__ w_f32,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ s_u8,
    const int* __restrict__ n_blocks_ptr) {
  int n_blocks = n_blocks_ptr[0];
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  unsigned char sc_code = s_u8[b];
  float sc = (sc_code == 255u) ? __int_as_float(0x7fc00000) : ldexpf(1.0f, (int)sc_code - 127);
  const unsigned char* src = w_u8 + (size_t)b * 32;
  float* dst = w_f32 + (size_t)b * 32;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    dst[i] = e4m3_signed_to_f32(src[i]) * sc;
  }
}
"""


def quantize_nvfp4_cuda(w_f32: Tensor, scale2_override: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
  """Quantize a 2D [O, K] FP32/BF16 CUDA Tensor to NVFP4 (w_u8, s_u8, scale2_f32) on GB10."""
  assert w_f32.ndim == 2 and int(w_f32.shape[1]) % 16 == 0, f"bad shape {w_f32.shape}"
  O, K = int(w_f32.shape[0]), int(w_f32.shape[1])
  device = w_f32.device
  assert isinstance(device, str) and device.startswith("CUDA")
  w_c = _as_contig(w_f32, dtypes.float32)
  if scale2_override is not None:
    scale2 = _as_contig(scale2_override, dtypes.float32).reshape(1)
  else:
    amax = w_c.abs().max()
    scale2 = (amax > 0.0).where(amax / (6.0 * 448.0), Tensor(1.0, dtype=dtypes.float32, device=device)).reshape(1).contiguous()
  n_blocks = O * (K // 16)
  n_blocks_t = Tensor([n_blocks], dtype=dtypes.int32, device=device).contiguous()
  g0 = ceildiv(n_blocks, 256)
  name = "quant_nvfp4_w_kernel"
  lib = _compile_cuda_fp4(device, name, _QUANT_NVFP4_WEIGHT_SRC)

  w_u8_out = Tensor.empty((O, K // 2), dtype=dtypes.uint8, device=device)
  s_u8_out = Tensor.empty((O, K // 16), dtype=dtypes.uint8, device=device)
  est = Estimates(ops=O * K * 6, mem=O * K * 4 + O * (K // 2 + K // 16))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=_QUANT_NVFP4_WEIGHT_SRC), UOp(Ops.BINARY, arg=lib)))

  res = w_u8_out.custom_kernel(s_u8_out, w_c, scale2, n_blocks_t, fxn=fxn)
  return res[0], res[1], scale2


def quantize_mxfp8_cuda(w_f32: Tensor) -> tuple[Tensor, Tensor]:
  """Quantize a 2D [O, K] FP32/BF16 CUDA Tensor to MXFP8 (w_u8, s_u8) on GB10."""
  assert w_f32.ndim == 2 and int(w_f32.shape[1]) % 32 == 0, f"bad shape {w_f32.shape}"
  O, K = int(w_f32.shape[0]), int(w_f32.shape[1])
  device = w_f32.device
  assert isinstance(device, str) and device.startswith("CUDA")
  w_c = _as_contig(w_f32, dtypes.float32)
  n_blocks = O * (K // 32)
  n_blocks_t = Tensor([n_blocks], dtype=dtypes.int32, device=device).contiguous()
  g0 = ceildiv(n_blocks, 256)
  name = "quant_mxfp8_w_kernel"
  lib = _compile_cuda_fp4(device, name, _QUANT_MXFP8_WEIGHT_SRC)

  w_u8_out = Tensor.empty((O, K), dtype=dtypes.uint8, device=device)
  s_u8_out = Tensor.empty((O, K // 32), dtype=dtypes.uint8, device=device)
  est = Estimates(ops=O * K * 4, mem=O * K * 4 + O * (K + K // 32))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=_QUANT_MXFP8_WEIGHT_SRC), UOp(Ops.BINARY, arg=lib)))

  res = w_u8_out.custom_kernel(s_u8_out, w_c, n_blocks_t, fxn=fxn)
  return res[0], res[1]


def dequant_mxfp8_cuda(w_u8: Tensor, s_u8: Tensor) -> Tensor:
  """Dequantize a 2D [O, K] MXFP8 CUDA Tensor (w_u8, s_u8) to [O, K] float32 on GB10."""
  assert w_u8.ndim == 2 and int(w_u8.shape[1]) % 32 == 0, f"bad MXFP8 weight shape {w_u8.shape}"
  O, K = int(w_u8.shape[0]), int(w_u8.shape[1])
  assert tuple(int(d) for d in s_u8.shape) == (O, K // 32), f"bad MXFP8 scale shape {s_u8.shape} for weight {w_u8.shape}"
  device = w_u8.device
  assert isinstance(device, str) and device.startswith("CUDA")
  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(s_u8, dtypes.uint8)
  n_blocks = O * (K // 32)
  n_blocks_t = Tensor([n_blocks], dtype=dtypes.int32, device=device).contiguous()
  g0 = ceildiv(n_blocks, 256)
  name = "dequant_mxfp8_w_kernel"
  lib = _compile_cuda_fp4(device, name, _DEQUANT_MXFP8_WEIGHT_SRC)

  w_f32_out = Tensor.empty((O, K), dtype=dtypes.float32, device=device)
  est = Estimates(ops=O * K * 2, mem=O * (K + K // 32) + O * K * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=_DEQUANT_MXFP8_WEIGHT_SRC), UOp(Ops.BINARY, arg=lib)))

  return w_f32_out.custom_kernel(w_c, s_c, n_blocks_t, fxn=fxn)[0]


def get_quant_kernel_sources() -> dict[str, str]:
  return {
    "quant_nvfp4_w_kernel": _QUANT_NVFP4_WEIGHT_SRC,
    "quant_mxfp8_w_kernel": _QUANT_MXFP8_WEIGHT_SRC,
    "dequant_mxfp8_w_kernel": _DEQUANT_MXFP8_WEIGHT_SRC,
  }
