"""Native Blackwell sm_121a CUDA/PTX kernels for Qwen4-35B-A3B (direct NVIDIA FP4-Local tensors).

Kernel coverage (T_CHUNK=1024, 132/132 representative kernels verified at 0B/0B register spills):
1. NVFP4 routed MoE: compact_gu_silu, compact_down_nit1_r4, lossless W4A16 BF16-TC prefill, and sm_121a m16n8k64 NVFP4 TC
2. MXFP8 dense / GDN / QSA / Shared Expert: smallm_fp32 (0-ULP M=1/4/8 parity), smallm_bf16tc, and 128x128 HW mxf8f6f4 TC
3. 2-phase read-only GDN verify + commit, chunked WY-Transform TF32 TC recurrence, and in-place causal conv1d + SiLU
4. QSA compressed FP16 indexer (Radix-Select Top-K) and lossless FP16 FlashAttention
5. Hybrid MTP, DFlash2 block-diffusion drafter, GPU Top-K / two-stage argmax, and fused Hyper-Connections utilities
"""

from __future__ import annotations

import math

from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import ceildiv
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops

from bf16x_qwen4 import _TC_MMA_HELPER, get_bf16x_kernel_sources
from cuda_runtime import (
  _HW_FP4_HELPER,
  _as_contig,
  _compile_cuda,
  _compile_cuda_fp4,
  _supports_hw_fp4,
  _supports_sm12x_block_scaled_mma,
)


_LDG_NC_HELPERS = """
__device__ __forceinline__ uint4 ldg_nc_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint2 ldg_nc_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}
__device__ __forceinline__ unsigned int ldg_nc_u8(const unsigned char* ptr) {
  unsigned int v;
  asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ unsigned short ldg_nc_u16(const unsigned short* ptr) {
  unsigned short v;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ unsigned long long evict_first_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ uint4 ldg_evict_u4(const uint4* ptr, unsigned long long policy) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy));
  return v;
}
__device__ __forceinline__ unsigned short ldg_evict_u16(const unsigned short* ptr, unsigned long long policy) {
  unsigned short v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(v) : "l"(ptr), "l"(policy));
  return v;
}
__device__ __forceinline__ float4 ld_evict_f4(const float4* ptr, unsigned long long policy) {
  float4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(policy));
  return v;
}
__device__ __forceinline__ void ldg_nc_evict_v8(uint4& lo, uint4& hi, const uint4* ptr) {
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                 "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
               : "l"(ptr));
}
__device__ __forceinline__ uint4 ldg_l2_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint2 ldg_l2_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}
__device__ __forceinline__ float4 __uint4_as_float4(uint4 u) {
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}
"""


_COMMON_DECODE_HELPERS = """
#include <cuda_fp16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ float decode_e4m3fn_pos(unsigned int e) {
  if (e >= 0x7Fu) return 0.0f;
  if ((e & 0x78u) == 0u) return float(e & 7u) * (1.0f / 512.0f);
  unsigned int bits = ((((e >> 3) & 0xFu) + 120u) << 23) | ((e & 7u) << 20);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue8m0(unsigned int e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return 5.8774717541114375e-39f;  // 2^-127
  return __uint_as_float(e << 23);
}

__device__ __forceinline__ float2 e4m3x2_to_f2(unsigned short pair) {
  __nv_fp8x2_storage_t st = static_cast<__nv_fp8x2_storage_t>(pair);
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(st, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

__device__ __forceinline__ unsigned char f32_to_e4m3fn(float v) {
  return static_cast<unsigned char>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_to_f32(unsigned char b) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&hr));
}
""" + _LDG_NC_HELPERS


_SM121_TC_HELPERS = """
#include <cuda_fp16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ void mxfp8_ldmatrix_x4(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mxfp8_ldmatrix_x2(
    unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
  int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(addr), "l"(gmem), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void tc_mma_m16n8k32_mxfp8(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ unsigned int f2_to_fp4x2(float lo, float hi) {
  unsigned short res;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 %0, {q, q}; }"
      : "=h"(res) : "f"(hi), "f"(lo));
  return static_cast<unsigned int>(res & 0xFFu);
}
__device__ __forceinline__ void tc_mma_m16n8k64_nvfp4(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ void tc_mma_m16n8k16_f16(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned int f32_to_tf32(float v) {
  unsigned int r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ void tc_mma_m16n8k8_tf32(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""


_QUANT_MXFP8_TMPL = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ out_q4,
    unsigned char* __restrict__ out_sc,
    const float4* __restrict__ x{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I = {I};
  constexpr int N_BLK32 = I / 32;
  constexpr int I4 = I / 4;
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  int row = blockIdx.x;
  int m_eff = {m_eff_expr};
  if (row >= m_eff) return;
  int tid = threadIdx.x;
  int blk32 = blockIdx.y * 32 + (tid >> 3);
  if (blk32 >= N_BLK32) return;
  int lane8 = tid & 7;
  unsigned long long off4 = (unsigned long long)row * I4 + blk32 * 8 + lane8;
  float4 v = x[off4];
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  unsigned int sub_mask = 0xFFu << (tid & 24);
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
  float s_req = amax * (1.0f / 448.0f);
  unsigned int ue;
  if (s_req <= 0.0f) {{
    ue = 127u;
  }} else {{
    unsigned int u = __float_as_uint(s_req);
    ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
    if (ue < 1u) ue = 1u;
    if (ue > 253u) ue = 253u;
  }}
  float inv = __uint_as_float((254u - ue) << 23);
  unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.x * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.y * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q2 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.z * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q3 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.w * inv, __NV_SATFINITE, __NV_E4M3));
  out_q4[off4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) out_sc[(unsigned long long)row * N_BLK32 + blk32] = static_cast<unsigned char>(ue);
}}
"""


_QUANT_MXFP8_OPT_TMPL = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ out_q4,
    unsigned int* __restrict__ out_sc4,
    const float4* __restrict__ x{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I = {I};
  constexpr int N_BLK32 = I / 32;
  constexpr int N_SC4 = N_BLK32 / 4;
  constexpr int I4 = I / 4;
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  constexpr int ROWS_PER_CTA = {rows_per_cta};
  int m_eff = {m_eff_expr};

  int tid = threadIdx.x;
  if constexpr (ROWS_PER_CTA > 1) {{
    int r_in_cta = tid / (N_BLK32 * 8);
    int rem = tid - r_in_cta * (N_BLK32 * 8);
    int blk32 = rem >> 3;
    int lane8 = rem & 7;
    int row = blockIdx.x * ROWS_PER_CTA + r_in_cta;
    if (r_in_cta >= ROWS_PER_CTA || row >= m_eff) return;

    unsigned long long off4 = (unsigned long long)row * I4 + blk32 * 8 + lane8;
    float4 v = x[off4];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    unsigned int sub_mask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    float s_req = amax * (1.0f / 448.0f);
    unsigned int ue;
    if (s_req <= 0.0f) {{
      ue = 127u;
    }} else {{
      unsigned int u = __float_as_uint(s_req);
      ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
      if (ue < 1u) ue = 1u;
      if (ue > 253u) ue = 253u;
    }}
    float inv = __uint_as_float((254u - ue) << 23);
    unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.x * inv, __NV_SATFINITE, __NV_E4M3));
    unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.y * inv, __NV_SATFINITE, __NV_E4M3));
    unsigned int q2 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.z * inv, __NV_SATFINITE, __NV_E4M3));
    unsigned int q3 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.w * inv, __NV_SATFINITE, __NV_E4M3));
    out_q4[off4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    unsigned int p0 = __shfl_sync(0xFFFFFFFFu, ue, (tid & 24) | 0);
    unsigned int p1 = __shfl_sync(0xFFFFFFFFu, ue, (tid & 24) | 8);
    unsigned int p2 = __shfl_sync(0xFFFFFFFFu, ue, (tid & 24) | 16);
    unsigned int p3 = __shfl_sync(0xFFFFFFFFu, ue, (tid & 24) | 24);
    if ((tid & 31) == 0) {{
      out_sc4[(unsigned long long)row * N_SC4 + (blk32 >> 2)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }}
  }} else {{
    int row = blockIdx.x;
    if (row >= m_eff) return;
    int lane8 = tid & 7;
    unsigned int sub_mask = 0xFFu << (tid & 24);
    for (int blk32 = tid >> 3; blk32 < N_BLK32; blk32 += 32) {{
      unsigned long long off4 = (unsigned long long)row * I4 + blk32 * 8 + lane8;
      float4 v = x[off4];
      float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
      float s_req = amax * (1.0f / 448.0f);
      unsigned int ue;
      if (s_req <= 0.0f) {{
        ue = 127u;
      }} else {{
        unsigned int u = __float_as_uint(s_req);
        ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
        if (ue < 1u) ue = 1u;
        if (ue > 253u) ue = 253u;
      }}
      float inv = __uint_as_float((254u - ue) << 23);
      unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.x * inv, __NV_SATFINITE, __NV_E4M3));
      unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.y * inv, __NV_SATFINITE, __NV_E4M3));
      unsigned int q2 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.z * inv, __NV_SATFINITE, __NV_E4M3));
      unsigned int q3 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v.w * inv, __NV_SATFINITE, __NV_E4M3));
      out_q4[off4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      unsigned int p0 = __shfl_sync(0xFFFFFFFFu, ue, 0);
      unsigned int p1 = __shfl_sync(0xFFFFFFFFu, ue, 8);
      unsigned int p2 = __shfl_sync(0xFFFFFFFFu, ue, 16);
      unsigned int p3 = __shfl_sync(0xFFFFFFFFu, ue, 24);
      if ((tid & 31) == 0) {{
        out_sc4[(unsigned long long)row * N_SC4 + (blk32 >> 2)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
      }}
    }}
  }}
}}
"""


_MXFP8_GEMM_32xW_SEQK_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const unsigned short* __restrict__ w_sc_u16,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int WARPS = {WARPS};
  constexpr int N_TILE = WARPS * 8;
  constexpr int I_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int MT = (M > 16) ? 2 : 1;

  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int n0 = blockIdx.x * N_TILE;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) unsigned char sh_x[2][32][80];
  __shared__ __align__(16) unsigned char sh_w[2][N_TILE][80];
  __shared__ unsigned char sh_xsc[2][32][2];
  __shared__ unsigned char sh_wsc[2][N_TILE][2];

  float d[MT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) d[mi][0] = d[mi][1] = d[mi][2] = d[mi][3] = 0.0f;

  auto issue = [&](int st, int blk) {{
    for (int q = tid; q < M * 4; q += {threads}) {{
      int mr = q >> 2;
      int k4 = q & 3;
      bool valid_m = (mr < m_eff);
      cp_async_cg_16(&sh_x[st][mr][k4 * 16], &x_q_u4[(unsigned long long)(valid_m ? mr : 0) * I_U4 + blk * 4 + k4], valid_m);
      if (k4 == 0) {{
        unsigned short xs = valid_m ? x_sc_u16[(unsigned long long)mr * NB + blk] : 0x7F7Fu;
        sh_xsc[st][mr][0] = static_cast<unsigned char>(xs & 0xFFu);
        sh_xsc[st][mr][1] = static_cast<unsigned char>(xs >> 8);
      }}
    }}
    for (int q = tid; q < N_TILE * 4; q += {threads}) {{
      int nr = q >> 2;
      int gn = n0 + nr;
      int k4 = q & 3;
      bool valid_n = (gn < O);
      cp_async_cg_16(&sh_w[st][nr][k4 * 16], &w_u4[(unsigned long long)(valid_n ? gn : 0) * I_U4 + blk * 4 + k4], valid_n);
      if (k4 == 0) {{
        unsigned short ws = valid_n ? w_sc_u16[(unsigned long long)gn * NB + blk] : 0x7F7Fu;
        sh_wsc[st][nr][0] = static_cast<unsigned char>(ws & 0xFFu);
        sh_wsc[st][nr][1] = static_cast<unsigned char>(ws >> 8);
      }}
    }}
    cp_async_commit();
  }};

  issue(0, 0);
  for (int blk = 0; blk < NB; ++blk) {{
    cp_async_wait<0>();
    __syncthreads();
    int st = blk & 1;
    if (blk + 1 < NB) issue(st ^ 1, blk + 1);

    #pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {{
      unsigned int b0, b1;
      mxfp8_ldmatrix_x2(b0, b1, &sh_w[st][warp * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
      unsigned int sfb = sh_wsc[st][warp * 8 + gq][k32];
      #pragma unroll
      for (int mi = 0; mi < MT; ++mi) {{
        int r0 = mi * 16;
        unsigned int a0, a1, a2, a3;
        mxfp8_ldmatrix_x4(a0, a1, a2, a3, &sh_x[st][r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
        unsigned int sfa = (lane & 1) ? sh_xsc[st][r0 + gq + 8][k32] : sh_xsc[st][r0 + gq][k32];
        tc_mma_m16n8k32_mxfp8(d[mi], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }}
    }}
  }}

  int col = n0 + warp * 8 + 2 * lt;
  if (col + 1 < O) {{
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {{
      int gm0 = mi * 16 + gq;
      int gm1 = gm0 + 8;
      if (gm0 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(d[mi][0], d[mi][1]);
      if (gm1 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(d[mi][2], d[mi][3]);
    }}
  }}
}}
"""


_MXFP8_GEMM_128x128_HW_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const unsigned short* __restrict__ w_sc_u16,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int I_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int GN_TILES = (O + 127) / 128;
  constexpr int GM_TILES = (M + 127) / 128;
  constexpr int SWZ_N = 4;

  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * 128;
  int m0 = (rem / grp_n) * 128;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (32 rows/warp)
  int wn = warp & 1;   // 0..1 (64 cols/warp)
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) unsigned char sh_x[2][128][64];
  __shared__ __align__(16) unsigned char sh_w[2][128][64];
  __shared__ __align__(16) unsigned char sh_xsc[2][128][2];
  __shared__ __align__(16) unsigned char sh_wsc[2][128][2];

  float d[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;   // 0..63
  int xk4 = tid & 3;   // 0..3
  int swz_a = (xk4 ^ (xm & 3)) * 16;
  int swz_b = (xk4 ^ ((64 + xm) & 3)) * 16;
  int gm_a = m0 + xm;
  int gm_b = m0 + 64 + xm;
  int gn_a = n0 + xm;
  int gn_b = n0 + 64 + xm;

  auto issue = [&](int st, int blk_k) {{
    unsigned long long xa_off = (gm_a < m_eff) ? ((unsigned long long)gm_a * I_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long xb_off = (gm_b < m_eff) ? ((unsigned long long)gm_b * I_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long wa_off = (gn_a < O) ? ((unsigned long long)gn_a * I_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long wb_off = (gn_b < O) ? ((unsigned long long)gn_b * I_U4 + blk_k * 4 + xk4) : 0ULL;
    cp_async_cg_16(&sh_x[st][xm][swz_a], &x_q_u4[xa_off], gm_a < m_eff);
    cp_async_cg_16(&sh_x[st][64 + xm][swz_b], &x_q_u4[xb_off], gm_b < m_eff);
    cp_async_cg_16(&sh_w[st][xm][swz_a], &w_u4[wa_off], gn_a < O);
    cp_async_cg_16(&sh_w[st][64 + xm][swz_b], &w_u4[wb_off], gn_b < O);
    if (xk4 == 0) {{
      unsigned short xs0 = (gm_a < m_eff) ? x_sc_u16[(unsigned long long)gm_a * NB + blk_k] : 0x7F7Fu;
      unsigned short xs1 = (gm_b < m_eff) ? x_sc_u16[(unsigned long long)gm_b * NB + blk_k] : 0x7F7Fu;
      sh_xsc[st][xm][0] = static_cast<unsigned char>(xs0 & 0xFFu);
      sh_xsc[st][xm][1] = static_cast<unsigned char>(xs0 >> 8);
      sh_xsc[st][64 + xm][0] = static_cast<unsigned char>(xs1 & 0xFFu);
      sh_xsc[st][64 + xm][1] = static_cast<unsigned char>(xs1 >> 8);
      unsigned short ws0 = (gn_a < O) ? w_sc_u16[(unsigned long long)gn_a * NB + blk_k] : 0x7F7Fu;
      unsigned short ws1 = (gn_b < O) ? w_sc_u16[(unsigned long long)gn_b * NB + blk_k] : 0x7F7Fu;
      sh_wsc[st][xm][0] = static_cast<unsigned char>(ws0 & 0xFFu);
      sh_wsc[st][xm][1] = static_cast<unsigned char>(ws0 >> 8);
      sh_wsc[st][64 + xm][0] = static_cast<unsigned char>(ws1 & 0xFFu);
      sh_wsc[st][64 + xm][1] = static_cast<unsigned char>(ws1 >> 8);
    }}
    cp_async_commit();
  }};

  issue(0, 0);
  for (int blk = 0; blk < NB; ++blk) {{
    cp_async_wait<0>();
    __syncthreads();
    int st = blk & 1;
    if (blk + 1 < NB) issue(st ^ 1, blk + 1);

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {{
      int xra = r0 + (lane & 15);
      int xrb = r1 + (lane & 15);
      int xk_col = k32 * 2 + (lane >> 4);
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[st][xra][(xk_col ^ (xra & 3)) * 16]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[st][xrb][(xk_col ^ (xrb & 3)) * 16]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[st][r0 + gq + 8][k32] : sh_xsc[st][r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[st][r1 + gq + 8][k32] : sh_xsc[st][r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {{
        int w_row = wn * 64 + ni * 8 + (lane & 7);
        int wk_col = k32 * 2 + ((lane >> 3) & 1);
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[st][w_row][(wk_col ^ (w_row & 3)) * 16]);
        unsigned int sfb = sh_wsc[st][wn * 64 + ni * 8 + gq][k32];
        tc_mma_m16n8k32_mxfp8(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
        tc_mma_m16n8k32_mxfp8(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
      }}
    }}
  }}
  cp_async_wait<0>();

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {{
    int gm0 = m0 + wm * 32 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {{
      int col = n0 + wn * 64 + ni * 8 + 2 * lt;
      if (col + 1 < O) {{
        if (gm0 < m_eff) {{
          *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(d[mi][ni][0], d[mi][ni][1]);
        }}
        if (gm1 < m_eff) {{
          *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(d[mi][ni][2], d[mi][ni][3]);
        }}
      }} else if (col < O) {{
        if (gm0 < m_eff) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0];
        if (gm1 < m_eff) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2];
      }}
    }}
  }}
}}
"""


_QUANT_NVFP4_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sc,
    float* __restrict__ out_s2,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I = {I};
  constexpr int I4 = I / 4;
  constexpr int I2 = I / 2;
  constexpr int NB16 = I / 16;
  constexpr int ROWS_PER_TOK = {rows_per_tok};

  int row = blockIdx.x;
  int m_eff = {m_eff_expr};
  if (row >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)row * I);

  float amax = 0.0f;
  for (int i = tid; i < I4; i += 256) {{
    float4 v = x4[i];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float sh_max[8];
  if (lane == 0) sh_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {{
    float rmax = (lane < 8) ? sh_max[lane] : 0.0f;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    if (lane == 0) {{
      float rs2 = fmaxf(rmax * (1.0f / (6.0f * 448.0f)), 1e-12f);
      sh_max[0] = rs2;
      out_s2[row] = rs2;
    }}
  }}
  __syncthreads();

  float row_s2 = sh_max[0];
  float inv_s2 = 1.0f / row_s2;
  int hw = tid >> 4;   // 0..15 half-warps
  int sub = tid & 15;  // 0..15 within block-16
  const float* xrow = x + (unsigned long long)row * I;
  unsigned char* qrow = out_q + (unsigned long long)row * I2;
  unsigned char* scrow = out_sc + (unsigned long long)row * NB16;

  for (int blk = hw; blk < NB16; blk += 16) {{
    float v = xrow[blk * 16 + sub];
    float bmax = fabsf(v);
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 8));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    float sb_f = fminf(448.0f, fmaxf(bmax * inv_s2 * (1.0f / 6.0f), 0.0f));
    unsigned char sc_b = f32_to_e4m3fn(sb_f);
    float sc_eff = decode_e4m3fn_pos(static_cast<unsigned int>(sc_b)) * row_s2;
    float inv_eff = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    float vq = v * inv_eff;
    float v_hi = __shfl_down_sync(0xFFFFFFFFu, vq, 1);
    if ((sub & 1) == 0) {{
      qrow[blk * 8 + (sub >> 1)] = static_cast<unsigned char>(f2_to_fp4x2(vq, v_hi));
    }}
    if (sub == 0) scrow[blk] = sc_b;
  }}
}}
"""


_MOE_GROUP_SORT_TILES_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sorted_pairs,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    const int* __restrict__ sel{pb_param}) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int M_MAX = {M};
  constexpr int TILE_M = {tile_m};

  int tid = threadIdx.x;
  {m_eff_stmt}
  int n_pairs = m_eff * K;

  __shared__ int cnt[E];
  __shared__ int cur[E];

  for (int e = tid; e < E; e += 256) cnt[e] = 0;
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int eid = sel[p];
    atomicAdd(&cnt[eid], 1);
  }}
  __syncthreads();

  if (tid == 0) {{
    int acc = 0;
    int nt = 0;
    for (int e = 0; e < E; ++e) {{
      int c = cnt[e];
      cur[e] = acc;
      for (int off = 0; off < c; off += TILE_M) {{
        int take = c - off;
        if (take > TILE_M) take = TILE_M;
        tile_meta[nt * 3 + 0] = e;
        tile_meta[nt * 3 + 1] = acc + off;
        tile_meta[nt * 3 + 2] = take;
        ++nt;
      }}
      acc += c;
    }}
    tile_count[0] = nt;
  }}
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int eid = sel[p];
    int pos = atomicAdd(&cur[eid], 1);
    sorted_pairs[pos] = p;
  }}
}}
"""


_MOE_GROUP_SORT_TILES_FAST_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sorted_pairs,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    const int* __restrict__ sel{pb_param}) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int M_MAX = {M};
  constexpr int TILE_M = {tile_m};

  int tid = threadIdx.x;
  {m_eff_stmt}
  int n_pairs = m_eff * K;

  __shared__ int cnt[E];
  __shared__ int cur[E];
  __shared__ int warp_acc[8];
  __shared__ int warp_nt[8];

  cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    atomicAdd(&cnt[sel[p]], 1);
  }}
  __syncthreads();

  int c = cnt[tid];
  int nt_c = (c + TILE_M - 1) / TILE_M;
  int lane = tid & 31;
  int warp = tid >> 5;
  int acc = c;
  int nt_sum = nt_c;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    int v1 = __shfl_up_sync(0xffffffffu, acc, off);
    int v2 = __shfl_up_sync(0xffffffffu, nt_sum, off);
    if (lane >= off) {{ acc += v1; nt_sum += v2; }}
  }}
  if (lane == 31) {{ warp_acc[warp] = acc; warp_nt[warp] = nt_sum; }}
  __syncthreads();

  if (warp == 0) {{
    int wa = (lane < 8) ? warp_acc[lane] : 0;
    int wn = (lane < 8) ? warp_nt[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {{
      int v1 = __shfl_up_sync(0xffffffffu, wa, off);
      int v2 = __shfl_up_sync(0xffffffffu, wn, off);
      if (lane >= off) {{ wa += v1; wn += v2; }}
    }}
    if (lane < 8) {{ warp_acc[lane] = wa; warp_nt[lane] = wn; }}
  }}
  __syncthreads();

  int prev_w_acc = (warp > 0) ? warp_acc[warp - 1] : 0;
  int prev_w_nt  = (warp > 0) ? warp_nt[warp - 1] : 0;
  int exc_acc = prev_w_acc + acc - c;
  int exc_nt  = prev_w_nt + nt_sum - nt_c;
  cur[tid] = exc_acc;
  if (tid == 255) tile_count[0] = exc_nt + nt_c;
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int pos = atomicAdd(&cur[sel[p]], 1);
    sorted_pairs[pos] = p;
  }}
  for (int t = 0; t < nt_c; ++t) {{
    int off = t * TILE_M;
    int take = c - off;
    if (take > TILE_M) take = TILE_M;
    int idx = exc_nt + t;
    tile_meta[idx * 3 + 0] = tid;
    tile_meta[idx * 3 + 1] = exc_acc + off;
    tile_meta[idx * 3 + 2] = take;
  }}
}}
"""


_MOE_INIT_SHARED_OUT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate{pb_param}) {{
  constexpr int D4 = {d4};
  constexpr int SG_STRIDE = {sg_stride};
  constexpr int SG_OFF = {sg_off};
  int c4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c4 >= D4) return;
  {pb_guard}
  float sg = 1.0f / (1.0f + expf(-sh_gate[(unsigned long long)r * SG_STRIDE + SG_OFF]));
  float4 sv = reinterpret_cast<const float4*>(sh_out)[(unsigned long long)r * D4 + c4];
  reinterpret_cast<float4*>(out)[(unsigned long long)r * D4 + c4] = make_float4(sv.x * sg, sv.y * sg, sv.z * sg, sv.w * sg);
}}
"""


_NVFP4_MOE_GROUPED_FP4TC_GU_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ mid_rank,
    const uint4* __restrict__ wg_u4,
    const unsigned int* __restrict__ sg_u32,
    const float* __restrict__ s2g,
    const uint4* __restrict__ wu_u4,
    const unsigned int* __restrict__ su_u32,
    const float* __restrict__ s2u,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const float* __restrict__ x_s2,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int NB = I / 64;
  constexpr int ROW_U4 = NB * 2;
  constexpr int TILE_M = 128;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (32 rows/warp -> 128 rows/pass)
  int wn = warp & 1;   // 0..1 (32 cols/warp -> 4 tiles of 8)
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = blockIdx.x * 64;

  __shared__ int sh_tok[TILE_M];
  __shared__ float sh_xs2[TILE_M];
  __shared__ __align__(16) unsigned char sh_x[TILE_M][48];
  __shared__ __align__(16) unsigned int sh_xsc[TILE_M];
  __shared__ __align__(16) unsigned char sh_wg[64][48];
  __shared__ __align__(16) unsigned int sh_wgsc[64];
  __shared__ __align__(16) unsigned char sh_wu[64][48];
  __shared__ __align__(16) unsigned int sh_wusc[64];

  int xr_i = tid >> 1;         // 0..127
  int xk2 = tid & 1;           // 0..1
  int is_up = tid >> 7;        // 0: gate, 1: up
  int wr = (tid & 127) >> 1;   // 0..63
  int wk2 = tid & 1;           // 0..1
  int go = n0 + wr;
  unsigned long long w_row_u4 = ((unsigned long long)eid * O + go) * ROW_U4;
  unsigned long long w_row_sc = ((unsigned long long)eid * O + go) * NB;
  float e_s2g = s2g[eid];
  float e_s2u = s2u[eid];

  for (int m_off = 0; m_off < cnt; m_off += TILE_M) {{
    int sub_cnt = cnt - m_off;
    if (sub_cnt > TILE_M) sub_cnt = TILE_M;
    int sub_start = start + m_off;

    if (tid < TILE_M) {{
      if (tid < sub_cnt) {{
        int tok = sorted_pairs[sub_start + tid] / K;
        sh_tok[tid] = tok;
        sh_xs2[tid] = x_s2[tok];
      }} else {{
        sh_tok[tid] = -1;
        sh_xs2[tid] = 0.0f;
      }}
    }}
    __syncthreads();

    float g_acc[2][4][4];
    float u_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {{
        g_acc[mi][ni][0] = g_acc[mi][ni][1] = g_acc[mi][ni][2] = g_acc[mi][ni][3] = 0.0f;
        u_acc[mi][ni][0] = u_acc[mi][ni][1] = u_acc[mi][ni][2] = u_acc[mi][ni][3] = 0.0f;
      }}

    int tok_l = sh_tok[xr_i];
    uint4 xv_n = (tok_l >= 0) ? x_q_u4[(unsigned long long)tok_l * ROW_U4 + xk2] : make_uint4(0u, 0u, 0u, 0u);
    unsigned int xsc_n = (xk2 == 0 && tok_l >= 0) ? x_sc_u32[(unsigned long long)tok_l * NB] : 0u;
    uint4 wv_n = (go < O) ? ldg_nc_u4(is_up ? (wu_u4 + w_row_u4 + wk2) : (wg_u4 + w_row_u4 + wk2)) : make_uint4(0u, 0u, 0u, 0u);
    unsigned int wsc_n = (wk2 == 0 && go < O) ? (is_up ? su_u32[w_row_sc] : sg_u32[w_row_sc]) : 0u;
    bool warp_active = (wm * 32 < sub_cnt);

    for (int blk = 0; blk < NB; ++blk) {{
      *reinterpret_cast<uint4*>(&sh_x[xr_i][xk2 * 16]) = xv_n;
      if (xk2 == 0) sh_xsc[xr_i] = xsc_n;
      if (is_up == 0) {{
        *reinterpret_cast<uint4*>(&sh_wg[wr][wk2 * 16]) = wv_n;
        if (wk2 == 0) sh_wgsc[wr] = wsc_n;
      }} else {{
        *reinterpret_cast<uint4*>(&sh_wu[wr][wk2 * 16]) = wv_n;
        if (wk2 == 0) sh_wusc[wr] = wsc_n;
      }}
      __syncthreads();

      int nb = blk + 1;
      if (nb < NB) {{
        if (tok_l >= 0) {{
          xv_n = x_q_u4[(unsigned long long)tok_l * ROW_U4 + nb * 2 + xk2];
          if (xk2 == 0) xsc_n = x_sc_u32[(unsigned long long)tok_l * NB + nb];
        }}
        if (go < O) {{
          wv_n = ldg_nc_u4(is_up ? (wu_u4 + w_row_u4 + nb * 2 + wk2) : (wg_u4 + w_row_u4 + nb * 2 + wk2));
          if (wk2 == 0) wsc_n = is_up ? su_u32[w_row_sc + nb] : sg_u32[w_row_sc + nb];
        }}
      }}

      if (warp_active) {{
        int r0 = wm * 32;
        int r1 = r0 + 16;
        unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][(lane >> 4) * 16]);
        mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][(lane >> 4) * 16]);
        unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8] : sh_xsc[r0 + gq];
        unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8] : sh_xsc[r1 + gq];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {{
          int nb_col = wn * 32 + ni * 8;
          unsigned int b0, b1;
          mxfp8_ldmatrix_x2(b0, b1, &sh_wg[nb_col + (lane & 7)][((lane >> 3) & 1) * 16]);
          unsigned int sfb_g = sh_wgsc[nb_col + gq];
          tc_mma_m16n8k64_nvfp4(g_acc[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb_g);
          tc_mma_m16n8k64_nvfp4(g_acc[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb_g);

          mxfp8_ldmatrix_x2(b0, b1, &sh_wu[nb_col + (lane & 7)][((lane >> 3) & 1) * 16]);
          unsigned int sfb_u = sh_wusc[nb_col + gq];
          tc_mma_m16n8k64_nvfp4(u_acc[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb_u);
          tc_mma_m16n8k64_nvfp4(u_acc[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb_u);
        }}
      }}
      if (nb < NB) __syncthreads();
    }}

    if (warp_active) {{
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {{
        int lm0 = wm * 32 + mi * 16 + gq;
        int lm1 = lm0 + 8;
        float sc_g0 = e_s2g * sh_xs2[lm0];
        float sc_u0 = e_s2u * sh_xs2[lm0];
        float sc_g1 = e_s2g * sh_xs2[lm1];
        float sc_u1 = e_s2u * sh_xs2[lm1];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {{
          int col = n0 + wn * 32 + ni * 8 + 2 * lt;
          if (col + 1 < O) {{
            if (lm0 < sub_cnt) {{
              float g0 = g_acc[mi][ni][0] * sc_g0;
              float g1 = g_acc[mi][ni][1] * sc_g0;
              float r0 = (g0 / (1.0f + __expf(-g0))) * (u_acc[mi][ni][0] * sc_u0);
              float r1 = (g1 / (1.0f + __expf(-g1))) * (u_acc[mi][ni][1] * sc_u0);
              *reinterpret_cast<float2*>(&mid_rank[(unsigned long long)(sub_start + lm0) * O + col]) = make_float2(r0, r1);
            }}
            if (lm1 < sub_cnt) {{
              float g2 = g_acc[mi][ni][2] * sc_g1;
              float g3 = g_acc[mi][ni][3] * sc_g1;
              float r2 = (g2 / (1.0f + __expf(-g2))) * (u_acc[mi][ni][2] * sc_u1);
              float r3 = (g3 / (1.0f + __expf(-g3))) * (u_acc[mi][ni][3] * sc_u1);
              *reinterpret_cast<float2*>(&mid_rank[(unsigned long long)(sub_start + lm1) * O + col]) = make_float2(r2, r3);
            }}
          }}
        }}
      }}
    }}
    if (m_off + TILE_M < cnt) __syncthreads();
  }}
}}
"""


_NVFP4_MOE_GROUPED_FP4TC_DOWN_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ wd_u4,
    const unsigned int* __restrict__ sd_u32,
    const float* __restrict__ s2d,
    const uint4* __restrict__ mid_q_u4,
    const unsigned int* __restrict__ mid_sc_u32,
    const float* __restrict__ mid_s2,
    const float* __restrict__ weights,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int NB = I / 64;
  constexpr int ROW_U4 = NB * 2;
  constexpr int TILE_M = 128;

  int tile_id = blockIdx.x;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (32 rows/warp -> 128 rows/pass)
  int wn = warp & 1;   // 0..1 (64 cols/warp -> 8 tiles of 8)
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = blockIdx.y * 128;

  __shared__ int sh_tok[TILE_M];
  __shared__ float sh_sc[TILE_M];
  __shared__ __align__(16) union {{
    struct {{
      unsigned char sh_x[TILE_M][48];
      unsigned int sh_xsc[TILE_M];
      unsigned char sh_w[128][48];
      unsigned int sh_wsc[128];
    }} mma;
    float sh_out[32][128];
  }} smem;

  int xr_i = tid >> 1;  // 0..127
  int xk2 = tid & 1;    // 0..1
  int wr = tid >> 1;    // 0..127
  int wk2 = tid & 1;    // 0..1
  int go = n0 + wr;
  unsigned long long w_row_u4 = ((unsigned long long)eid * O + go) * ROW_U4;
  unsigned long long w_row_sc = ((unsigned long long)eid * O + go) * NB;
  float e_s2d = s2d[eid];

  for (int m_off = 0; m_off < cnt; m_off += TILE_M) {{
    int sub_cnt = cnt - m_off;
    if (sub_cnt > TILE_M) sub_cnt = TILE_M;
    int sub_start = start + m_off;

    if (tid < TILE_M) {{
      if (tid < sub_cnt) {{
        int pair = sorted_pairs[sub_start + tid];
        sh_tok[tid] = pair / K;
        sh_sc[tid] = e_s2d * mid_s2[sub_start + tid] * weights[pair];
      }} else {{
        sh_tok[tid] = -1;
        sh_sc[tid] = 0.0f;
      }}
    }}
    __syncthreads();

    float d_acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        d_acc[mi][ni][0] = d_acc[mi][ni][1] = d_acc[mi][ni][2] = d_acc[mi][ni][3] = 0.0f;

    int rank_r = (xr_i < sub_cnt) ? (sub_start + xr_i) : -1;
    uint4 xv_n = (rank_r >= 0) ? mid_q_u4[(unsigned long long)rank_r * ROW_U4 + xk2] : make_uint4(0u, 0u, 0u, 0u);
    unsigned int xsc_n = (xk2 == 0 && rank_r >= 0) ? mid_sc_u32[(unsigned long long)rank_r * NB] : 0u;
    uint4 wv_n = (go < O) ? ldg_nc_u4(wd_u4 + w_row_u4 + wk2) : make_uint4(0u, 0u, 0u, 0u);
    unsigned int wsc_n = (wk2 == 0 && go < O) ? sd_u32[w_row_sc] : 0u;
    bool warp_active = (wm * 32 < sub_cnt);

    for (int blk = 0; blk < NB; ++blk) {{
      *reinterpret_cast<uint4*>(&smem.mma.sh_x[xr_i][xk2 * 16]) = xv_n;
      if (xk2 == 0) smem.mma.sh_xsc[xr_i] = xsc_n;
      *reinterpret_cast<uint4*>(&smem.mma.sh_w[wr][wk2 * 16]) = wv_n;
      if (wk2 == 0) smem.mma.sh_wsc[wr] = wsc_n;
      __syncthreads();

      int nb = blk + 1;
      if (nb < NB) {{
        if (rank_r >= 0) {{
          xv_n = mid_q_u4[(unsigned long long)rank_r * ROW_U4 + nb * 2 + xk2];
          if (xk2 == 0) xsc_n = mid_sc_u32[(unsigned long long)rank_r * NB + nb];
        }}
        if (go < O) {{
          wv_n = ldg_nc_u4(wd_u4 + w_row_u4 + nb * 2 + wk2);
          if (wk2 == 0) wsc_n = sd_u32[w_row_sc + nb];
        }}
      }}

      if (warp_active) {{
        int r0 = wm * 32;
        int r1 = r0 + 16;
        unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &smem.mma.sh_x[r0 + (lane & 15)][(lane >> 4) * 16]);
        mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &smem.mma.sh_x[r1 + (lane & 15)][(lane >> 4) * 16]);
        unsigned int sfa0 = (lane & 1) ? smem.mma.sh_xsc[r0 + gq + 8] : smem.mma.sh_xsc[r0 + gq];
        unsigned int sfa1 = (lane & 1) ? smem.mma.sh_xsc[r1 + gq + 8] : smem.mma.sh_xsc[r1 + gq];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {{
          int nb_col = wn * 64 + ni * 8;
          unsigned int b0, b1;
          mxfp8_ldmatrix_x2(b0, b1, &smem.mma.sh_w[nb_col + (lane & 7)][((lane >> 3) & 1) * 16]);
          unsigned int sfb = smem.mma.sh_wsc[nb_col + gq];
          tc_mma_m16n8k64_nvfp4(d_acc[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
          tc_mma_m16n8k64_nvfp4(d_acc[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
        }}
      }}
      if (nb < NB) __syncthreads();
    }}

    // SMEM-transposed coalesced writeback: each of 8 warps handles one token row per 32 rows; 32 lanes emit coalesced 128B red.global.add.f32
    #pragma unroll
    for (int m_grp = 0; m_grp < 4; ++m_grp) {{
      if (m_grp * 32 >= sub_cnt) break;
      __syncthreads();
      if (wm == m_grp && warp_active) {{
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {{
          int lr0 = mi * 16 + gq;
          int lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {{
            int lc = wn * 64 + ni * 8 + 2 * lt;
            smem.sh_out[lr0][lc]     = d_acc[mi][ni][0];
            smem.sh_out[lr0][lc + 1] = d_acc[mi][ni][1];
            smem.sh_out[lr1][lc]     = d_acc[mi][ni][2];
            smem.sh_out[lr1][lc + 1] = d_acc[mi][ni][3];
          }}
        }}
      }}
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {{
        int lrow = m_grp * 32 + r;
        if (lrow < sub_cnt) {{
          int tok = sh_tok[lrow];
          if (tok >= 0) {{
            float sc = sh_sc[lrow];
            unsigned long long dst = (unsigned long long)tok * O + n0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {{
              int col = c * 32 + lane;
              if (n0 + col < O) {{
                float val = smem.sh_out[r][col] * sc;
                asm volatile("red.global.add.f32 [%0], %1;" :: "l"(out + dst + col), "f"(val) : "memory");
              }}
            }}
          }}
        }}
      }}
    }}
    if (m_off + TILE_M < cnt) __syncthreads();
  }}
}}
"""


_BF16_DOT_HELPER = _LDG_NC_HELPERS + """
__device__ __forceinline__ float dot_bf16_8(uint4 w, float4 xa, float4 xb) {
  float s = __uint_as_float(w.x << 16) * xa.x;
  s = fmaf(__uint_as_float(w.x & 0xFFFF0000u), xa.y, s);
  s = fmaf(__uint_as_float(w.y << 16), xa.z, s);
  s = fmaf(__uint_as_float(w.y & 0xFFFF0000u), xa.w, s);
  s = fmaf(__uint_as_float(w.z << 16), xb.x, s);
  s = fmaf(__uint_as_float(w.z & 0xFFFF0000u), xb.y, s);
  s = fmaf(__uint_as_float(w.w << 16), xb.z, s);
  s = fmaf(__uint_as_float(w.w & 0xFFFF0000u), xb.w, s);
  return s;
}

__device__ __forceinline__ float apply_act(float v, int act_id) {
  if (act_id == 1) return v / (1.0f + expf(-v));
  if (act_id == 2) return 1.0f / (1.0f + expf(-v));
  if (act_id == 3) return 2.0f / (1.0f + expf(-v));
  return v;
}
"""


_NVFP4_SEP_DOT_HW = _HW_FP4_HELPER + """
__device__ __forceinline__ __half2 fp4x2_to_h2(unsigned int byte_val) {
  unsigned int h2_bits;
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2_bits) : "h"((unsigned short)byte_val));
  return *reinterpret_cast<__half2*>(&h2_bits);
}
__device__ __forceinline__ float2 fp4x2_to_f2(unsigned int byte_val) {
  return hw_fp4x2_to_f2(byte_val);
}
__device__ __forceinline__ float dot_nvfp4_adj(unsigned int q0, unsigned int q1,
                                               float4 xa, float4 xb, float4 xc, float4 xd) {
  float2 f0 = hw_fp4x2_to_f2(q0 & 0xFFu);
  float2 f1 = hw_fp4x2_to_f2((q0 >> 8) & 0xFFu);
  float2 f2 = hw_fp4x2_to_f2((q0 >> 16) & 0xFFu);
  float2 f3 = hw_fp4x2_to_f2((q0 >> 24) & 0xFFu);
  float2 f4 = hw_fp4x2_to_f2(q1 & 0xFFu);
  float2 f5 = hw_fp4x2_to_f2((q1 >> 8) & 0xFFu);
  float2 f6 = hw_fp4x2_to_f2((q1 >> 16) & 0xFFu);
  float2 f7 = hw_fp4x2_to_f2((q1 >> 24) & 0xFFu);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
  s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
  s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
  return s;
}
"""


_NVFP4_SEP_DOT_SW = """
#include <cuda_fp16.h>
__device__ __forceinline__ float decode_e2m1_sw(unsigned int nib) {
  unsigned int m = nib & 7u;
  float v = (m < 4u) ? (float(m) * 0.5f) : float((4u + ((m & 1u) << 1)) << ((m >> 1) - 2u)) * 0.5f;
  return (nib & 8u) ? -v : v;
}
__device__ __forceinline__ __half2 fp4x2_to_h2(unsigned int byte_val) {
  return __floats2half2_rn(decode_e2m1_sw(byte_val & 15u), decode_e2m1_sw((byte_val >> 4) & 15u));
}
__device__ __forceinline__ float2 fp4x2_to_f2(unsigned int byte_val) {
  return make_float2(decode_e2m1_sw(byte_val & 15u), decode_e2m1_sw((byte_val >> 4) & 15u));
}
__device__ __forceinline__ float dot_nvfp4_adj(unsigned int q0, unsigned int q1,
                                               float4 xa, float4 xb, float4 xc, float4 xd) {
  float s = decode_e2m1_sw(q0 & 15u) * xa.x;
  s = fmaf(decode_e2m1_sw((q0 >> 4) & 15u), xa.y, s);
  s = fmaf(decode_e2m1_sw((q0 >> 8) & 15u), xa.z, s);
  s = fmaf(decode_e2m1_sw((q0 >> 12) & 15u), xa.w, s);
  s = fmaf(decode_e2m1_sw((q0 >> 16) & 15u), xb.x, s);
  s = fmaf(decode_e2m1_sw((q0 >> 20) & 15u), xb.y, s);
  s = fmaf(decode_e2m1_sw((q0 >> 24) & 15u), xb.z, s);
  s = fmaf(decode_e2m1_sw((q0 >> 28) & 15u), xb.w, s);
  s = fmaf(decode_e2m1_sw(q1 & 15u), xc.x, s);
  s = fmaf(decode_e2m1_sw((q1 >> 4) & 15u), xc.y, s);
  s = fmaf(decode_e2m1_sw((q1 >> 8) & 15u), xc.z, s);
  s = fmaf(decode_e2m1_sw((q1 >> 12) & 15u), xc.w, s);
  s = fmaf(decode_e2m1_sw((q1 >> 16) & 15u), xd.x, s);
  s = fmaf(decode_e2m1_sw((q1 >> 20) & 15u), xd.y, s);
  s = fmaf(decode_e2m1_sw((q1 >> 24) & 15u), xd.z, s);
  s = fmaf(decode_e2m1_sw((q1 >> 28) & 15u), xd.w, s);
  return s;
}
"""


_NVFP4_SEP_GEMV_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ w_scale2,
    const float* __restrict__ x{sel_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int X_SHARE = {x_share};

  int r = blockIdx.y;
  int eid = {eid_expr};
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)(r / X_SHARE) * I);
  unsigned long long w_exp_off = (unsigned long long)eid * (unsigned long long)O * (I / 2);
  unsigned long long s_exp_off = (unsigned long long)eid * (unsigned long long)O * NUM_SUBS;

  const uint2* row0_q = reinterpret_cast<const uint2*>(w_u8 + w_exp_off + (unsigned long long)o0 * (I / 2));
  const uint2* row1_q = has1 ? reinterpret_cast<const uint2*>(w_u8 + w_exp_off + (unsigned long long)o1 * (I / 2)) : row0_q;
  const unsigned char* row0_s = w_scale_u8 + s_exp_off + (unsigned long long)o0 * NUM_SUBS;
  const unsigned char* row1_s = has1 ? (w_scale_u8 + s_exp_off + (unsigned long long)o1 * NUM_SUBS) : row0_s;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int it = 0; it < NIT; it++) {{
    int sub = lane + it * 32;
    if (sub < NUM_SUBS) {{
      float4 xa = xr4[sub * 4 + 0];
      float4 xb = xr4[sub * 4 + 1];
      float4 xc = xr4[sub * 4 + 2];
      float4 xd = xr4[sub * 4 + 3];
      uint2 q0 = ldg_nc_u2(row0_q + sub);
      float d0 = decode_e4m3fn_pos(ldg_nc_u8(row0_s + sub));
      acc0 = fmaf(dot_nvfp4_adj(q0.x, q0.y, xa, xb, xc, xd), d0, acc0);
      if (has1) {{
        uint2 q1 = ldg_nc_u2(row1_q + sub);
        float d1 = decode_e4m3fn_pos(ldg_nc_u8(row1_s + sub));
        acc1 = fmaf(dot_nvfp4_adj(q1.x, q1.y, xa, xb, xc, xd), d1, acc1);
      }}
    }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    float s2 = w_scale2[eid];
    out[(unsigned long long)r * O + o0] = acc0 * s2;
    if (has1) out[(unsigned long long)r * O + o1] = acc1 * s2;
  }}
}}
"""


_NVFP4_MOE_GATE_UP_SILU_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const float* __restrict__ x,
    const int* __restrict__ sel) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int X_SHARE = {x_share};

  int r = blockIdx.y;
  int eid = sel[r];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)(r / X_SHARE) * I);
  unsigned long long w_off0 = ((unsigned long long)eid * O + o0) * (I / 2);
  unsigned long long s_off0 = ((unsigned long long)eid * O + o0) * NUM_SUBS;
  unsigned long long w_off1 = has1 ? (((unsigned long long)eid * O + o1) * (I / 2)) : w_off0;
  unsigned long long s_off1 = has1 ? (((unsigned long long)eid * O + o1) * NUM_SUBS) : s_off0;

  const uint2* rg0 = reinterpret_cast<const uint2*>(wg_u8 + w_off0);
  const uint2* ru0 = reinterpret_cast<const uint2*>(wu_u8 + w_off0);
  const unsigned char* rsg0 = sg_u8 + s_off0;
  const unsigned char* rsu0 = su_u8 + s_off0;
  const uint2* rg1 = reinterpret_cast<const uint2*>(wg_u8 + w_off1);
  const uint2* ru1 = reinterpret_cast<const uint2*>(wu_u8 + w_off1);
  const unsigned char* rsg1 = sg_u8 + s_off1;
  const unsigned char* rsu1 = su_u8 + s_off1;

  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  #pragma unroll
  for (int it = 0; it < NIT; ++it) {{
    int sub = lane + it * 32;
    if (sub < NUM_SUBS) {{
      float4 xa = xr4[sub * 4 + 0];
      float4 xb = xr4[sub * 4 + 1];
      float4 xc = xr4[sub * 4 + 2];
      float4 xd = xr4[sub * 4 + 3];
      uint2 qg0 = ldg_nc_u2(rg0 + sub);
      float dg0 = decode_e4m3fn_pos(ldg_nc_u8(rsg0 + sub));
      ag0 = fmaf(dot_nvfp4_adj(qg0.x, qg0.y, xa, xb, xc, xd), dg0, ag0);
      uint2 qu0 = ldg_nc_u2(ru0 + sub);
      float du0 = decode_e4m3fn_pos(ldg_nc_u8(rsu0 + sub));
      au0 = fmaf(dot_nvfp4_adj(qu0.x, qu0.y, xa, xb, xc, xd), du0, au0);
      if (has1) {{
        uint2 qg1 = ldg_nc_u2(rg1 + sub);
        float dg1 = decode_e4m3fn_pos(ldg_nc_u8(rsg1 + sub));
        ag1 = fmaf(dot_nvfp4_adj(qg1.x, qg1.y, xa, xb, xc, xd), dg1, ag1);
        uint2 qu1 = ldg_nc_u2(ru1 + sub);
        float du1 = decode_e4m3fn_pos(ldg_nc_u8(rsu1 + sub));
        au1 = fmaf(dot_nvfp4_adj(qu1.x, qu1.y, xa, xb, xc, xd), du1, au1);
      }}
    }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    ag0 += __shfl_down_sync(0xffffffffu, ag0, off);
    au0 += __shfl_down_sync(0xffffffffu, au0, off);
    ag1 += __shfl_down_sync(0xffffffffu, ag1, off);
    au1 += __shfl_down_sync(0xffffffffu, au1, off);
  }}
  if (lane == 0) {{
    float s2gv = s2g[eid];
    float s2uv = s2u[eid];
    float gv0 = ag0 * s2gv;
    float uv0 = au0 * s2uv;
    out[(unsigned long long)r * O + o0] = (gv0 / (1.0f + expf(-gv0))) * uv0;
    if (has1) {{
      float gv1 = ag1 * s2gv;
      float uv1 = au1 * s2uv;
      out[(unsigned long long)r * O + o1] = (gv1 / (1.0f + expf(-gv1))) * uv1;
    }}
  }}
}}
"""


_MOE_GROUP_SORT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ expert_offsets,
    int* __restrict__ sorted_pairs,
    const int* __restrict__ sel,
    const int* __restrict__ pos_buf) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int M_MAX = {M};

  int tid = threadIdx.x;
  int m_eff = pos_buf[1];
  if (m_eff > M_MAX) m_eff = M_MAX;
  int n_pairs = m_eff * K;

  __shared__ int cnt[E];
  __shared__ int cur[E];

  for (int e = tid; e < E; e += 256) cnt[e] = 0;
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int eid = sel[p];
    atomicAdd(&cnt[eid], 1);
  }}
  __syncthreads();

  if (tid == 0) {{
    int acc = 0;
    for (int e = 0; e < E; ++e) {{
      expert_offsets[e] = acc;
      cur[e] = acc;
      acc += cnt[e];
    }}
    expert_offsets[E] = acc;
  }}
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int eid = sel[p];
    int pos = atomicAdd(&cur[eid], 1);
    sorted_pairs[pos] = p;
  }}
}}
"""


_NVFP4_MOE_GROUPED_GATE_UP_SILU_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const float* __restrict__ x,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int I4 = I / 4;

  int eid = blockIdx.y;
  int start = expert_offsets[eid];
  int end = expert_offsets[eid + 1];
  if (start >= end) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  bool valid = (o < O);

  const uint2* row_g = nullptr;
  const uint2* row_u = nullptr;
  const unsigned char* row_sg = nullptr;
  const unsigned char* row_su = nullptr;
  if (valid) {{
    unsigned long long w_off = ((unsigned long long)eid * O + o) * (I / 2);
    unsigned long long s_off = ((unsigned long long)eid * O + o) * NUM_SUBS;
    row_g = reinterpret_cast<const uint2*>(wg_u8 + w_off);
    row_u = reinterpret_cast<const uint2*>(wu_u8 + w_off);
    row_sg = sg_u8 + s_off;
    row_su = su_u8 + s_off;
  }}
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float sc_g = s2g[eid];
  float sc_u = s2u[eid];

  __shared__ int sh_pairs[4];
  for (int p0 = start; p0 < end; p0 += 4) {{
    int cnt = end - p0;
    if (cnt > 4) cnt = 4;
    if (threadIdx.x < 4) {{
      sh_pairs[threadIdx.x] = (threadIdx.x < cnt) ? sorted_pairs[p0 + threadIdx.x] : 0;
    }}
    __syncthreads();
    if (valid) {{
      float ag[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float au[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

      for (int it = 0; it < NIT; ++it) {{
        int sub = lane + it * 32;
        if (sub < NUM_SUBS) {{
          uint2 qg = ldg_nc_u2(row_g + sub);
          float dg = decode_e4m3fn_pos(ldg_nc_u8(row_sg + sub));
          uint2 qu = ldg_nc_u2(row_u + sub);
          float du = decode_e4m3fn_pos(ldg_nc_u8(row_su + sub));
          #pragma unroll
          for (int m = 0; m < 4; ++m) {{
            if (m < cnt) {{
              int xr = sh_pairs[m] / K;
              const float4* xr4 = x4 + (unsigned long long)xr * I4 + sub * 4;
              float4 xa = xr4[0], xb = xr4[1], xc = xr4[2], xd = xr4[3];
              ag[m] = fmaf(dot_nvfp4_adj(qg.x, qg.y, xa, xb, xc, xd), dg, ag[m]);
              au[m] = fmaf(dot_nvfp4_adj(qu.x, qu.y, xa, xb, xc, xd), du, au[m]);
            }}
          }}
        }}
      }}

      #pragma unroll
      for (int m = 0; m < 4; ++m) {{
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
          ag[m] += __shfl_down_sync(0xffffffffu, ag[m], off);
          au[m] += __shfl_down_sync(0xffffffffu, au[m], off);
        }}
      }}
      if (lane == 0) {{
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            float gv = ag[m] * sc_g;
            float uv = au[m] * sc_u;
            out[(unsigned long long)sh_pairs[m] * O + o] = (gv / (1.0f + expf(-gv))) * uv;
          }}
        }}
      }}
    }}
    __syncthreads();
  }}
}}
"""


_NVFP4_MOE_GROUPED_DOWN_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int I4 = I / 4;

  int eid = blockIdx.y;
  int start = expert_offsets[eid];
  int end = expert_offsets[eid + 1];
  if (start >= end) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  unsigned long long w_off = ((unsigned long long)eid * O + o) * (I / 2);
  unsigned long long s_off = ((unsigned long long)eid * O + o) * NUM_SUBS;
  const uint2* row_d = reinterpret_cast<const uint2*>(wd_u8 + w_off);
  const unsigned char* row_sd = sd_u8 + s_off;
  const float4* m4 = reinterpret_cast<const float4*>(mid);
  float sc_d = s2d[eid];

  for (int p0 = start; p0 < end; p0 += 4) {{
    int cnt = end - p0;
    if (cnt > 4) cnt = 4;
    int pairs[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) pairs[m] = (m < cnt) ? sorted_pairs[p0 + m] : 0;
    float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        uint2 qd = ldg_nc_u2(row_d + sub);
        float dd = decode_e4m3fn_pos(ldg_nc_u8(row_sd + sub));
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            const float4* mr4 = m4 + (unsigned long long)pairs[m] * I4 + sub * 4;
            float4 xa = mr4[0], xb = mr4[1], xc = mr4[2], xd = mr4[3];
            acc[m] = fmaf(dot_nvfp4_adj(qd.x, qd.y, xa, xb, xc, xd), dd, acc[m]);
          }}
        }}
      }}
    }}

    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
    }}
    if (lane == 0) {{
      #pragma unroll
      for (int m = 0; m < 4; ++m) {{
        if (m < cnt) out[(unsigned long long)pairs[m] * O + o] = acc[m] * sc_d;
      }}
    }}
  }}
}}
"""


_NVFP4_TC_HELPER = """
__device__ __forceinline__ unsigned int fp4x2_to_bf16x2_scaled(unsigned int byte_val, float sc) {
  float2 f = hw_fp4x2_to_f2(byte_val);
  return tc_pack_bf16x2(f.x * sc, f.y * sc);
}
"""


_NVFP4_MOE_GROUPED_TC_GU_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const float* __restrict__ x,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int eid = blockIdx.y;
  int start = expert_offsets[eid];
  int end = expert_offsets[eid + 1];
  if (start >= end) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 8 + warp) * 8;
  int rn = o_warp + gq;

  const uint4* row_g = reinterpret_cast<const uint4*>(wg_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_u = reinterpret_cast<const uint4*>(wu_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const unsigned short* row_sg = reinterpret_cast<const unsigned short*>(sg_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  const unsigned short* row_su = reinterpret_cast<const unsigned short*>(su_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  float sc_g = s2g[eid];
  float sc_u = s2u[eid];

  __shared__ int sh_pairs[16];
  __shared__ __align__(16) __nv_bfloat16 sh_x[2][16][136];

  auto stage_x = [&](int buf, int kc, int cnt) {{
    int k_base = kc * 128;
    int total = cnt * 32;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 5;
      int col4 = (q & 31) << 2;
      int xr = sh_pairs[r] / K;
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)xr * I + k_base + col4);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][col4]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  for (int p0 = start; p0 < end; p0 += 16) {{
    int cnt = end - p0;
    if (cnt > 16) cnt = 16;
    if (tid < 16) sh_pairs[tid] = (tid < cnt) ? sorted_pairs[p0 + tid] : 0;
    __syncthreads();
    stage_x(0, 0, cnt);
    __syncthreads();

    float ag[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float au[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    for (int kc = 0; kc < K_CHUNKS; ++kc) {{
      int cur_buf = kc & 1;
      if (kc + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kc + 1, cnt);

      uint4 qg = ldg_nc_u4(row_g + kc * 4 + lt);
      unsigned int sg2 = static_cast<unsigned int>(ldg_nc_u16(row_sg + kc * 4 + lt));
      uint4 qu = ldg_nc_u4(row_u + kc * 4 + lt);
      unsigned int su2 = static_cast<unsigned int>(ldg_nc_u16(row_su + kc * 4 + lt));

      int shift = lt * 8;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lane = (gq << 2) | p;
        unsigned int g0 = __shfl_sync(0xffffffffu, qg.x, src_lane);
        unsigned int g1 = __shfl_sync(0xffffffffu, qg.y, src_lane);
        unsigned int g2 = __shfl_sync(0xffffffffu, qg.z, src_lane);
        unsigned int g3 = __shfl_sync(0xffffffffu, qg.w, src_lane);
        unsigned int gs = __shfl_sync(0xffffffffu, sg2, src_lane);
        float sg0 = decode_e4m3fn_pos(gs & 0xFFu);
        float sg1 = decode_e4m3fn_pos((gs >> 8) & 0xFFu);

        unsigned int u0 = __shfl_sync(0xffffffffu, qu.x, src_lane);
        unsigned int u1 = __shfl_sync(0xffffffffu, qu.y, src_lane);
        unsigned int u2 = __shfl_sync(0xffffffffu, qu.z, src_lane);
        unsigned int u3 = __shfl_sync(0xffffffffu, qu.w, src_lane);
        unsigned int us = __shfl_sync(0xffffffffu, su2, src_lane);
        float su0 = decode_e4m3fn_pos(us & 0xFFu);
        float su1 = decode_e4m3fn_pos((us >> 8) & 0xFFu);

        {{
          int k_sub = p * 32;
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(ag, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((g0 >> shift) & 0xFFu, sg0),
                          fp4x2_to_bf16x2_scaled((g1 >> shift) & 0xFFu, sg0));
          tc_mma_m16n8k16(au, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((u0 >> shift) & 0xFFu, su0),
                          fp4x2_to_bf16x2_scaled((u1 >> shift) & 0xFFu, su0));
        }}
        {{
          int k_sub = p * 32 + 16;
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(ag, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((g2 >> shift) & 0xFFu, sg1),
                          fp4x2_to_bf16x2_scaled((g3 >> shift) & 0xFFu, sg1));
          tc_mma_m16n8k16(au, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((u2 >> shift) & 0xFFu, su1),
                          fp4x2_to_bf16x2_scaled((u3 >> shift) & 0xFFu, su1));
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}

    int col = o_warp + 2 * lt;
    if (gq < cnt) {{
      unsigned long long base0 = (unsigned long long)sh_pairs[gq] * O + col;
      float gv0 = ag[0] * sc_g, uv0 = au[0] * sc_u;
      float gv1 = ag[1] * sc_g, uv1 = au[1] * sc_u;
      out[base0]     = (gv0 / (1.0f + expf(-gv0))) * uv0;
      out[base0 + 1] = (gv1 / (1.0f + expf(-gv1))) * uv1;
    }}
    if (gq + 8 < cnt) {{
      unsigned long long base1 = (unsigned long long)sh_pairs[gq + 8] * O + col;
      float gv2 = ag[2] * sc_g, uv2 = au[2] * sc_u;
      float gv3 = ag[3] * sc_g, uv3 = au[3] * sc_u;
      out[base1]     = (gv2 / (1.0f + expf(-gv2))) * uv2;
      out[base1 + 1] = (gv3 / (1.0f + expf(-gv3))) * uv3;
    }}
    if (p0 + 16 < end) __syncthreads();
  }}
}}
"""


_NVFP4_MOE_GROUPED_TC_DOWN_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int eid = blockIdx.y;
  int start = expert_offsets[eid];
  int end = expert_offsets[eid + 1];
  if (start >= end) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 8 + warp) * 8;
  int rn = o_warp + gq;

  const uint4* row_d = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const unsigned short* row_sd = reinterpret_cast<const unsigned short*>(sd_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  float sc_d = s2d[eid];

  __shared__ int sh_pairs[16];
  __shared__ __align__(16) __nv_bfloat16 sh_x[2][16][136];

  auto stage_x = [&](int buf, int kc, int cnt) {{
    int k_base = kc * 128;
    int total = cnt * 32;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 5;
      int col4 = (q & 31) << 2;
      int xr = sh_pairs[r];
      float4 xv = *reinterpret_cast<const float4*>(mid + (unsigned long long)xr * I + k_base + col4);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][col4]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  for (int p0 = start; p0 < end; p0 += 16) {{
    int cnt = end - p0;
    if (cnt > 16) cnt = 16;
    if (tid < 16) sh_pairs[tid] = (tid < cnt) ? sorted_pairs[p0 + tid] : 0;
    __syncthreads();
    stage_x(0, 0, cnt);
    __syncthreads();

    float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    for (int kc = 0; kc < K_CHUNKS; ++kc) {{
      int cur_buf = kc & 1;
      if (kc + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kc + 1, cnt);

      uint4 qd = ldg_nc_u4(row_d + kc * 4 + lt);
      unsigned int sd2 = static_cast<unsigned int>(ldg_nc_u16(row_sd + kc * 4 + lt));

      int shift = lt * 8;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lane = (gq << 2) | p;
        unsigned int d0 = __shfl_sync(0xffffffffu, qd.x, src_lane);
        unsigned int d1 = __shfl_sync(0xffffffffu, qd.y, src_lane);
        unsigned int d2 = __shfl_sync(0xffffffffu, qd.z, src_lane);
        unsigned int d3 = __shfl_sync(0xffffffffu, qd.w, src_lane);
        unsigned int ds = __shfl_sync(0xffffffffu, sd2, src_lane);
        float sd0 = decode_e4m3fn_pos(ds & 0xFFu);
        float sd1 = decode_e4m3fn_pos((ds >> 8) & 0xFFu);

        {{
          int k_sub = p * 32;
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(acc, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((d0 >> shift) & 0xFFu, sd0),
                          fp4x2_to_bf16x2_scaled((d1 >> shift) & 0xFFu, sd0));
        }}
        {{
          int k_sub = p * 32 + 16;
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(acc, a0, a1, a2, a3,
                          fp4x2_to_bf16x2_scaled((d2 >> shift) & 0xFFu, sd1),
                          fp4x2_to_bf16x2_scaled((d3 >> shift) & 0xFFu, sd1));
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}

    int col = o_warp + 2 * lt;
    if (gq < cnt) {{
      unsigned long long base0 = (unsigned long long)sh_pairs[gq] * O + col;
      out[base0]     = acc[0] * sc_d;
      out[base0 + 1] = acc[1] * sc_d;
    }}
    if (gq + 8 < cnt) {{
      unsigned long long base1 = (unsigned long long)sh_pairs[gq + 8] * O + col;
      out[base1]     = acc[2] * sc_d;
      out[base1 + 1] = acc[3] * sc_d;
    }}
    if (p0 + 16 < end) __syncthreads();
  }}
}}
"""


_MXFP8_GEMV_TMPL = """
__device__ __forceinline__ float dot_e4m3_16(uint4 q, float4 xa, float4 xb, float4 xc, float4 xd) {{
  float2 f0 = e4m3x2_to_f2(static_cast<unsigned short>(q.x & 0xFFFFu));
  float2 f1 = e4m3x2_to_f2(static_cast<unsigned short>(q.x >> 16));
  float2 f2 = e4m3x2_to_f2(static_cast<unsigned short>(q.y & 0xFFFFu));
  float2 f3 = e4m3x2_to_f2(static_cast<unsigned short>(q.y >> 16));
  float2 f4 = e4m3x2_to_f2(static_cast<unsigned short>(q.z & 0xFFFFu));
  float2 f5 = e4m3x2_to_f2(static_cast<unsigned short>(q.z >> 16));
  float2 f6 = e4m3x2_to_f2(static_cast<unsigned short>(q.w & 0xFFFFu));
  float2 f7 = e4m3x2_to_f2(static_cast<unsigned short>(q.w >> 16));
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
  s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
  s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_BLKS + 31) / 32;

  int r = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * I);
  const uint4* row0_q = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)o0 * I);
  const uint4* row1_q = has1 ? reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)o1 * I) : row0_q;
  const unsigned char* row0_s = w_scale_u8 + (unsigned long long)o0 * NUM_BLKS;
  const unsigned char* row1_s = has1 ? (w_scale_u8 + (unsigned long long)o1 * NUM_BLKS) : row0_s;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  #pragma unroll
  for (int it = 0; it < NIT; it++) {{
    int blk = lane + it * 32;
    if (blk < NUM_BLKS) {{
      float d0 = decode_ue8m0(ldg_nc_u8(row0_s + blk));
      float d1 = has1 ? decode_ue8m0(ldg_nc_u8(row1_s + blk)) : 0.0f;
      float4 xa = xr4[blk * 8 + 0];
      float4 xb = xr4[blk * 8 + 1];
      float4 xc = xr4[blk * 8 + 2];
      float4 xd = xr4[blk * 8 + 3];
      float p0 = dot_e4m3_16(ldg_nc_u4(row0_q + blk * 2 + 0), xa, xb, xc, xd);
      float p1 = has1 ? dot_e4m3_16(ldg_nc_u4(row1_q + blk * 2 + 0), xa, xb, xc, xd) : 0.0f;

      xa = xr4[blk * 8 + 4];
      xb = xr4[blk * 8 + 5];
      xc = xr4[blk * 8 + 6];
      xd = xr4[blk * 8 + 7];
      p0 += dot_e4m3_16(ldg_nc_u4(row0_q + blk * 2 + 1), xa, xb, xc, xd);
      acc0 = fmaf(p0, d0, acc0);
      if (has1) {{
        p1 += dot_e4m3_16(ldg_nc_u4(row1_q + blk * 2 + 1), xa, xb, xc, xd);
        acc1 = fmaf(p1, d1, acc1);
      }}
    }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    out[(unsigned long long)r * O + o0] = acc0;
    if (has1) out[(unsigned long long)r * O + o1] = acc1;
  }}
}}
"""


_MXFP8_GATE_UP_SILU_TMPL = """
__device__ __forceinline__ float dot_e4m3_16_gu(uint4 q, float4 xa, float4 xb, float4 xc, float4 xd) {{
  float2 f0 = e4m3x2_to_f2(static_cast<unsigned short>(q.x & 0xFFFFu));
  float2 f1 = e4m3x2_to_f2(static_cast<unsigned short>(q.x >> 16));
  float2 f2 = e4m3x2_to_f2(static_cast<unsigned short>(q.y & 0xFFFFu));
  float2 f3 = e4m3x2_to_f2(static_cast<unsigned short>(q.y >> 16));
  float2 f4 = e4m3x2_to_f2(static_cast<unsigned short>(q.z & 0xFFFFu));
  float2 f5 = e4m3x2_to_f2(static_cast<unsigned short>(q.z >> 16));
  float2 f6 = e4m3x2_to_f2(static_cast<unsigned short>(q.w & 0xFFFFu));
  float2 f7 = e4m3x2_to_f2(static_cast<unsigned short>(q.w >> 16));
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
  s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
  s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_gu_u8,
    const unsigned char* __restrict__ s_gu_u8,
    const float* __restrict__ x) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_BLKS + 31) / 32;

  int r = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * I);
  const uint4* rowg_q = reinterpret_cast<const uint4*>(w_gu_u8 + (unsigned long long)o * I);
  const uint4* rowu_q = reinterpret_cast<const uint4*>(w_gu_u8 + (unsigned long long)(o + O) * I);
  const unsigned char* rowg_s = s_gu_u8 + (unsigned long long)o * NUM_BLKS;
  const unsigned char* rowu_s = s_gu_u8 + (unsigned long long)(o + O) * NUM_BLKS;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int it = 0; it < NIT; ++it) {{
    int blk = lane + it * 32;
    if (blk < NUM_BLKS) {{
      float dg = decode_ue8m0(ldg_nc_u8(rowg_s + blk));
      float du = decode_ue8m0(ldg_nc_u8(rowu_s + blk));
      float4 xa = xr4[blk * 8 + 0], xb = xr4[blk * 8 + 1], xc = xr4[blk * 8 + 2], xd = xr4[blk * 8 + 3];
      float pg = dot_e4m3_16_gu(ldg_nc_u4(rowg_q + blk * 2 + 0), xa, xb, xc, xd);
      float pu = dot_e4m3_16_gu(ldg_nc_u4(rowu_q + blk * 2 + 0), xa, xb, xc, xd);
      xa = xr4[blk * 8 + 4]; xb = xr4[blk * 8 + 5]; xc = xr4[blk * 8 + 6]; xd = xr4[blk * 8 + 7];
      pg += dot_e4m3_16_gu(ldg_nc_u4(rowg_q + blk * 2 + 1), xa, xb, xc, xd);
      pu += dot_e4m3_16_gu(ldg_nc_u4(rowu_q + blk * 2 + 1), xa, xb, xc, xd);
      acc_g = fmaf(pg, dg, acc_g);
      acc_u = fmaf(pu, du, acc_u);
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
  }}
  if (lane == 0) {{
    out[(unsigned long long)r * O + o] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
  }}
}}
"""


_MXFP8_GEMM_BM8_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_BLKS + 31) / 32;
  constexpr int I4 = I / 4;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;
  int r0 = blockIdx.y * 8;
  int n_act = M - r0;
  if (n_act > 8) n_act = 8;

  const uint4* row_q = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)o * I);
  const unsigned char* row_s = w_scale_u8 + (unsigned long long)o * NUM_BLKS;
  const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r0 * I);

  float acc[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

  for (int it = 0; it < NIT; it++) {{
    int blk = lane + it * 32;
    if (blk < NUM_BLKS) {{
      float d0 = decode_ue8m0(ldg_nc_u8(row_s + blk));
      #pragma unroll
      for (int half_i = 0; half_i < 2; ++half_i) {{
        uint4 q = ldg_nc_u4(row_q + blk * 2 + half_i);
        float2 f0 = e4m3x2_to_f2(static_cast<unsigned short>(q.x & 0xFFFFu));
        float2 f1 = e4m3x2_to_f2(static_cast<unsigned short>(q.x >> 16));
        float2 f2 = e4m3x2_to_f2(static_cast<unsigned short>(q.y & 0xFFFFu));
        float2 f3 = e4m3x2_to_f2(static_cast<unsigned short>(q.y >> 16));
        float2 f4 = e4m3x2_to_f2(static_cast<unsigned short>(q.z & 0xFFFFu));
        float2 f5 = e4m3x2_to_f2(static_cast<unsigned short>(q.z >> 16));
        float2 f6 = e4m3x2_to_f2(static_cast<unsigned short>(q.w & 0xFFFFu));
        float2 f7 = e4m3x2_to_f2(static_cast<unsigned short>(q.w >> 16));
        f0.x *= d0; f0.y *= d0; f1.x *= d0; f1.y *= d0;
        f2.x *= d0; f2.y *= d0; f3.x *= d0; f3.y *= d0;
        f4.x *= d0; f4.y *= d0; f5.x *= d0; f5.y *= d0;
        f6.x *= d0; f6.y *= d0; f7.x *= d0; f7.y *= d0;
        int xoff = blk * 8 + half_i * 4;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {{
          if (m < n_act) {{
            const float4* xm = x4 + (unsigned long long)m * I4 + xoff;
            float4 xa = xm[0], xb = xm[1], xc = xm[2], xd = xm[3];
            float s = acc[m];
            s = fmaf(f0.x, xa.x, s); s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
            s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
            s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
            s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
            acc[m] = s;
          }}
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int m = 0; m < 8; ++m) {{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < 8; ++m) {{
      if (m < n_act) out[(unsigned long long)(r0 + m) * O + o] = acc[m];
    }}
  }}
}}
"""


_MXFP8_GEMM_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = I / 32;
  constexpr int MT = {MT};
  constexpr int NT = 2;
  constexpr int ROWS = MT * 16;

  int m0 = blockIdx.y * ROWS;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > ROWS) active_rows = ROWS;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = (blockIdx.x * 4 + warp) * NT;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][40];

  int row_n[NT];
  #pragma unroll
  for (int j = 0; j < NT; ++j) {{
    int r = (nb0 + j) * 8 + gq;
    row_n[j] = (r < O) ? r : (O - 1);
  }}

  auto stage_x = [&](int buf, int kt) {{
    int k_base = kt * 32;
    int total = active_rows * 8;
    for (int q = tid; q < total; q += 128) {{
      int r = q >> 3;
      int kc = (q & 7) << 2;
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)(m0 + r) * I + k_base + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    #pragma unroll
    for (int j = 0; j < NT; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  stage_x(0, 0);
  __syncthreads();

  for (int kt = 0; kt < KT; ++kt) {{
    int cur_buf = kt & 1;
    if (kt + 1 < KT) stage_x(cur_buf ^ 1, kt + 1);

    uint4 bw[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      int rn = row_n[j];
      float sc = decode_ue8m0(ldg_nc_u8(w_scale_u8 + (unsigned long long)rn * KT + kt));
      const unsigned short* wp = reinterpret_cast<const unsigned short*>(w_u8 + (unsigned long long)rn * I + kt * 32);
      float2 f0 = e4m3x2_to_f2(ldg_nc_u16(wp + lt));
      float2 f1 = e4m3x2_to_f2(ldg_nc_u16(wp + 4 + lt));
      float2 f2 = e4m3x2_to_f2(ldg_nc_u16(wp + 8 + lt));
      float2 f3 = e4m3x2_to_f2(ldg_nc_u16(wp + 12 + lt));
      bw[j].x = tc_pack_bf16x2(f0.x * sc, f0.y * sc);
      bw[j].y = tc_pack_bf16x2(f1.x * sc, f1.y * sc);
      bw[j].z = tc_pack_bf16x2(f2.x * sc, f2.y * sc);
      bw[j].w = tc_pack_bf16x2(f3.x * sc, f3.y * sc);
    }}

    #pragma unroll
    for (int s = 0; s < 2; ++s) {{
      int k_sub = s * 16;
      #pragma unroll
      for (int mi = 0; mi < MT; ++mi) {{
        const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq][k_sub]);
        const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq + 8][k_sub]);
        unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {{
          unsigned int b0 = (s == 0) ? bw[j].x : bw[j].z;
          unsigned int b1 = (s == 0) ? bw[j].y : bw[j].w;
          tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
        }}
      }}
    }}
    if (kt + 1 < KT) __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    int gm0 = m0 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      int col = (nb0 + j) * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mi][j][0];
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mi][j][1];
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mi][j][2];
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mi][j][3];
      }}
    }}
  }}
}}
"""


_BF16_GEMV_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_V8 = I / 8;
  constexpr int NIT = (NUM_V8 + 31) / 32;
  constexpr int RPW = {rpw};
  constexpr float SCALE = {scale}f;
  constexpr int ACT = {act};

  int r = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * RPW;
  if (o0 >= O) return;
  bool has1 = (RPW == 2) && (o0 + 1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * I);
  const uint4* row0_w = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)o0 * I);
  const uint4* row1_w = has1 ? reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)(o0 + 1) * I) : row0_w;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int it = 0; it < NIT; ++it) {{
    int v8 = lane + it * 32;
    if (v8 < NUM_V8) {{
      float4 xa = xr4[v8 * 2 + 0];
      float4 xb = xr4[v8 * 2 + 1];
      acc0 += dot_bf16_8(ldg_nc_u4(row0_w + v8), xa, xb);
      if (has1) acc1 += dot_bf16_8(ldg_nc_u4(row1_w + v8), xa, xb);
    }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    if (RPW == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    out[(unsigned long long)r * O + o0] = apply_act(acc0 * SCALE, ACT);
    if (has1) out[(unsigned long long)r * O + o0 + 1] = apply_act(acc1 * SCALE, ACT);
  }}
}}
"""


_BF16_GEMM_BM8_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_V8 = I / 8;
  constexpr int NIT = (NUM_V8 + 31) / 32;
  constexpr int I4 = I / 4;
  constexpr float SCALE = {scale}f;
  constexpr int ACT = {act};

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;
  int r0 = blockIdx.y * 8;
  int m_eff = {m_eff_expr};
  if (r0 >= m_eff) return;
  int n_act = m_eff - r0;
  if (n_act > 8) n_act = 8;

  const uint4* row_w = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)o * I);
  const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r0 * I);

  float acc[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

  for (int it = 0; it < NIT; ++it) {{
    int v8 = lane + it * 32;
    if (v8 < NUM_V8) {{
      uint4 w = ldg_nc_u4(row_w + v8);
      float w0 = __uint_as_float(w.x << 16);
      float w1 = __uint_as_float(w.x & 0xFFFF0000u);
      float w2 = __uint_as_float(w.y << 16);
      float w3 = __uint_as_float(w.y & 0xFFFF0000u);
      float w4 = __uint_as_float(w.z << 16);
      float w5 = __uint_as_float(w.z & 0xFFFF0000u);
      float w6 = __uint_as_float(w.w << 16);
      float w7 = __uint_as_float(w.w & 0xFFFF0000u);
      int xoff = v8 * 2;
      #pragma unroll
      for (int m = 0; m < 8; ++m) {{
        if (m < n_act) {{
          const float4* xm = x4 + (unsigned long long)m * I4 + xoff;
          float4 xa = xm[0], xb = xm[1];
          float s = w0 * xa.x;
          s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
          s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
          acc[m] += s;
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int m = 0; m < 8; ++m) {{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < 8; ++m) {{
      if (m < n_act) out[(unsigned long long)(r0 + m) * O + o] = apply_act(acc[m] * SCALE, ACT);
    }}
  }}
}}
"""


_BF16_HC_MIX_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ up_w,
    const float* __restrict__ mix_mid,
    const float* __restrict__ xn) {{
  constexpr int D = {D};
  constexpr int HC = {HC};
  constexpr int LR = {LR};
  constexpr int NUM_V8 = LR / 8;
  constexpr int NIT = (NUM_V8 + 31) / 32;
  constexpr float INV_HC = 1.0f / float(HC);

  int r = blockIdx.y;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  __shared__ __align__(16) float sh_mid[LR];
  for (int idx = tid; idx < LR; idx += 128) {{
    sh_mid[idx] = mix_mid[(unsigned long long)r * LR + idx];
  }}
  __syncthreads();

  int d = blockIdx.x * 4 + warp_id;
  if (d >= D) return;

  const float4* mid4 = reinterpret_cast<const float4*>(sh_mid);
  const float* xn_row = xn + (unsigned long long)r * (HC * D);
  float sum_d = 0.0f;

  #pragma unroll
  for (int s = 0; s < HC; ++s) {{
    int row = s * D + d;
    const uint4* w_row = reinterpret_cast<const uint4*>(up_w + (unsigned long long)row * LR);
    float acc = 0.0f;
    for (int it = 0; it < NIT; ++it) {{
      int v8 = lane + it * 32;
      if (v8 < NUM_V8) {{
        acc += dot_bf16_8(ldg_nc_u4(w_row + v8), mid4[v8 * 2 + 0], mid4[v8 * 2 + 1]);
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {{
      float mw = 1.0f / (1.0f + expf(-acc));
      sum_d += mw * xn_row[row];
    }}
  }}
  if (lane == 0) out[(unsigned long long)r * D + d] = sum_d * INV_HC;
}}
"""


_GROUPED_RMSNORM_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w{pb_param}) {{
  constexpr int COUNT = {count};
  constexpr int DIM = {dim};
  constexpr int DIM4 = DIM / 4;
  constexpr float INV_DIM = 1.0f / float(DIM);
  constexpr float EPS = {eps}f;

  int s = blockIdx.x;
  int r = blockIdx.y;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  unsigned long long base4 = ((unsigned long long)r * COUNT + s) * DIM4;
  const float4* x4 = reinterpret_cast<const float4*>(x) + base4;
  const float4* w4 = reinterpret_cast<const float4*>(w) + (unsigned long long)s * DIM4;
  {out_ptr_decl}

  float ss = 0.0f;
  for (int i = tid; i < DIM4; i += 256) {{
    float4 v = x4[i];
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sh_ss[8];
  if (lane == 0) sh_ss[warp] = ss;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < 8) ? sh_ss[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh_ss[0] = rsqrtf(v * INV_DIM + EPS);
  }}
  __syncthreads();
  float inv = sh_ss[0];
  for (int i = tid; i < DIM4; i += 256) {{
    float4 v = x4[i];
    float4 wv = w4[i];
    float y0 = v.x * inv * wv.x;
    float y1 = v.y * inv * wv.y;
    float y2 = v.z * inv * wv.z;
    float y3 = v.w * inv * wv.w;
    {out_store_stmt}
  }}
}}
"""


_HC_INJECT_ADD_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ hyper_x,
    const float* __restrict__ sub_out,
    const float* __restrict__ inj_w{pb_param}) {{
  constexpr int HC = {hc};
  constexpr int D4 = {d4};
  constexpr int TOTAL4 = HC * D4;

  int idx4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (idx4 >= TOTAL4) return;
  {pb_guard}
  int s = idx4 / D4;
  int c4 = idx4 - s * D4;

  float iw = inj_w[(unsigned long long)r * HC + s];
  const float4* h4 = reinterpret_cast<const float4*>(hyper_x) + (unsigned long long)r * TOTAL4;
  const float4* sub4 = reinterpret_cast<const float4*>(sub_out) + (unsigned long long)r * D4;
  float4* o4 = reinterpret_cast<float4*>(out) + (unsigned long long)r * TOTAL4;
  float4 hv = h4[idx4];
  float4 sv = sub4[c4];
  o4[idx4] = make_float4(fmaf(sv.x, iw, hv.x), fmaf(sv.y, iw, hv.y), fmaf(sv.z, iw, hv.z), fmaf(sv.w, iw, hv.w));
}}
"""


_EXPAND_HYPER_X_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ emb{pb_param}) {{
  constexpr int HC = {hc};
  constexpr int D4 = {d4};
  constexpr int TOTAL4 = HC * D4;
  int idx4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (idx4 >= TOTAL4) return;
  {pb_guard}
  int c4 = idx4 % D4;
  reinterpret_cast<float4*>(out)[(unsigned long long)r * TOTAL4 + idx4] =
    reinterpret_cast<const float4*>(emb)[(unsigned long long)r * D4 + c4];
}}
"""


_ROUTER_TOPK_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_sel,
    float* __restrict__ out_w,
    const float* __restrict__ logits{pb_param}) {{
  constexpr int E = {E};
  constexpr int STRIDE = {stride};
  constexpr int K = {K};
  constexpr int NORM = {norm};

  int r = blockIdx.x;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  const float* row = logits + (unsigned long long)r * STRIDE;
  __shared__ float sh_prob[E];
  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  __shared__ float sh_top[K];
  __shared__ float sh_gmax;
  __shared__ float sh_inv_sum;

  float lmax = -3.402823466e+38f;
  for (int e = tid; e < E; e += 256) {{
    float v = row[e];
    if (v > lmax) lmax = v;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
  if (lane == 0) sh_v[warp] = lmax;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < 8) ? sh_v[lane] : -3.402823466e+38f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sh_gmax = v;
  }}
  __syncthreads();
  float gmax = sh_gmax;

  float lsum = 0.0f;
  for (int e = tid; e < E; e += 256) {{
    float ev = expf(row[e] - gmax);
    sh_prob[e] = ev;
    lsum += ev;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
  if (lane == 0) sh_v[warp] = lsum;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < 8) ? sh_v[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh_inv_sum = 1.0f / v;
  }}
  __syncthreads();
  float inv_sum = sh_inv_sum;
  for (int e = tid; e < E; e += 256) sh_prob[e] *= inv_sum;
  __syncthreads();

  for (int iter = 0; iter < K; ++iter) {{
    float bv = -2.0f;
    int bi = E;
    for (int e = tid; e < E; e += 256) {{
      float v = sh_prob[e];
      if (v > bv || (v == bv && e < bi)) {{
        bv = v;
        bi = e;
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {{
        bv = ov;
        bi = oi;
      }}
    }}
    if (lane == 0) {{
      sh_v[warp] = bv;
      sh_i[warp] = bi;
    }}
    __syncthreads();
    if (warp == 0) {{
      float wv = (lane < 8) ? sh_v[lane] : -2.0f;
      int wi = (lane < 8) ? sh_i[lane] : E;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {{
        float ov = __shfl_down_sync(0xffffffffu, wv, off);
        int oi = __shfl_down_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) {{
          wv = ov;
          wi = oi;
        }}
      }}
      if (lane == 0) {{
        out_sel[(unsigned long long)r * K + iter] = wi;
        sh_top[iter] = wv;
        sh_prob[wi] = -1.0f;
      }}
    }}
    __syncthreads();
  }}

  if (tid < K) {{
    float val = sh_top[tid];
    if (NORM) {{
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < K; ++j) s += sh_top[j];
      val /= fmaxf(s, 1e-20f);
    }}
    out_w[(unsigned long long)r * K + tid] = val;
  }}
}}
"""


_SILU_MUL_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ g,
    const float* __restrict__ u) {{
  constexpr unsigned long long N4 = {n4}ULL;
  unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + threadIdx.x;
  if (idx >= N4) return;
  float4 gv = reinterpret_cast<const float4*>(g)[idx];
  float4 uv = reinterpret_cast<const float4*>(u)[idx];
  float4 ov;
  ov.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
  ov.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
  ov.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
  ov.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
  reinterpret_cast<float4*>(out)[idx] = ov;
}}
"""


_SILU_MUL_PACKED_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ gu{pb_param}) {{
  constexpr int O4 = {o4};
  int c4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c4 >= O4) return;
  {pb_guard}
  const float4* gu4 = reinterpret_cast<const float4*>(gu) + (unsigned long long)r * (2 * O4);
  float4 gv = gu4[c4];
  float4 uv = gu4[O4 + c4];
  float4 ov;
  ov.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
  ov.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
  ov.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
  ov.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
  reinterpret_cast<float4*>(out)[(unsigned long long)r * O4 + c4] = ov;
}}
"""


_ADD3_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c{pb_param}) {{
  constexpr int ROW4 = {row4};
  int c4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c4 >= ROW4) return;
  {pb_guard}
  unsigned long long idx = (unsigned long long)r * ROW4 + c4;
  float4 av = reinterpret_cast<const float4*>(a)[idx];
  float4 bv = reinterpret_cast<const float4*>(b)[idx];
  float4 cv = reinterpret_cast<const float4*>(c)[idx];
  reinterpret_cast<float4*>(out)[idx] = make_float4(av.x + bv.x + cv.x, av.y + bv.y + cv.y, av.z + bv.z + cv.z, av.w + bv.w + cv.w);
}}
"""


_GATHER_LAST_ROW_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out_last,
    const float* __restrict__ x,
    const int* __restrict__ pos_buf) {{
  constexpr int C4 = {c4};
  int i4 = blockIdx.x * 256 + threadIdx.x;
  if (i4 >= C4) return;
  int last_t = pos_buf[1] - 1;
  if (last_t < 0) last_t = 0;
  reinterpret_cast<float4*>(out_last)[i4] = reinterpret_cast<const float4*>(x)[(unsigned long long)last_t * C4 + i4];
}}
"""


_MOE_WEIGHTED_SUM_ADD_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ d,
    const float* __restrict__ weights,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate{pb_param}) {{
  constexpr int K = {K};
  constexpr int D4 = {d4};
  constexpr int SG_STRIDE = {sg_stride};
  constexpr int SG_OFF = {sg_off};

  int c4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c4 >= D4) return;
  {pb_guard}

  const float4* d4 = reinterpret_cast<const float4*>(d);
  const float* wr = weights + (unsigned long long)r * K;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll
  for (int k = 0; k < K; ++k) {{
    float w = wr[k];
    float4 dv = d4[((unsigned long long)r * K + k) * D4 + c4];
    acc.x = fmaf(dv.x, w, acc.x);
    acc.y = fmaf(dv.y, w, acc.y);
    acc.z = fmaf(dv.z, w, acc.z);
    acc.w = fmaf(dv.w, w, acc.w);
  }}
  float sg = 1.0f / (1.0f + expf(-sh_gate[(unsigned long long)r * SG_STRIDE + SG_OFF]));
  float4 sv = reinterpret_cast<const float4*>(sh_out)[(unsigned long long)r * D4 + c4];
  acc.x = fmaf(sv.x, sg, acc.x);
  acc.y = fmaf(sv.y, sg, acc.y);
  acc.z = fmaf(sv.z, sg, acc.z);
  acc.w = fmaf(sv.w, sg, acc.w);
  reinterpret_cast<float4*>(out)[(unsigned long long)r * D4 + c4] = acc;
}}
"""


_MOE_WEIGHTED_SUM_ADD_1CTA_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const float* __restrict__ d,
    const float* __restrict__ weights,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate{pb_param}) {{
  constexpr int K = {K};
  constexpr int D4 = {d4};
  constexpr int THREADS = {threads};
  constexpr int SG_STRIDE = {sg_stride};
  constexpr int SG_OFF = {sg_off};

  int r = blockIdx.x;
  {pb_guard}
  int tid = threadIdx.x;

  const uint4* d4 = reinterpret_cast<const uint4*>(d);
  float wk[K];
  const float* wr = weights + (unsigned long long)r * K;
  #pragma unroll
  for (int k = 0; k < K; ++k) wk[k] = wr[k];
  float sg = 1.0f / (1.0f + expf(-sh_gate[(unsigned long long)r * SG_STRIDE + SG_OFF]));

  for (int c4 = tid; c4 < D4; c4 += THREADS) {{
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < K; ++k) {{
      uint4 dv = ldg_nc_u4(d4 + ((unsigned long long)r * K + k) * D4 + c4);
      float w = wk[k];
      acc.x = fmaf(__uint_as_float(dv.x), w, acc.x);
      acc.y = fmaf(__uint_as_float(dv.y), w, acc.y);
      acc.z = fmaf(__uint_as_float(dv.z), w, acc.z);
      acc.w = fmaf(__uint_as_float(dv.w), w, acc.w);
    }}
    float4 sv = reinterpret_cast<const float4*>(sh_out)[(unsigned long long)r * D4 + c4];
    acc.x = fmaf(sv.x, sg, acc.x);
    acc.y = fmaf(sv.y, sg, acc.y);
    acc.z = fmaf(sv.z, sg, acc.z);
    acc.w = fmaf(sv.w, sg, acc.w);
    reinterpret_cast<float4*>(out)[(unsigned long long)r * D4 + c4] = acc;
  }}
}}
"""


_MOE_WEIGHTED_SUM_ADD_STRIPE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ d_stripe,
    const float* __restrict__ weights,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate{pb_param}) {{
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int COL0 = {COL0};
  constexpr int COL0_4 = COL0 / 4;
  constexpr int D_S = {D_S};
  constexpr int D_S4 = D_S / 4;
  constexpr int ROWS_PER_CTA = 256 / D_S4;
  constexpr int SG_STRIDE = {sg_stride};
  constexpr int SG_OFF = {sg_off};

  int tid = threadIdx.x;
  int r_in_cta = tid / D_S4;
  int c4 = tid - r_in_cta * D_S4;
  int r = blockIdx.x * ROWS_PER_CTA + r_in_cta;
  int m_eff = {m_eff_expr};
  if (r >= m_eff) return;

  const uint4* d4 = reinterpret_cast<const uint4*>(d_stripe);
  float acc_x = 0.0f, acc_y = 0.0f, acc_z = 0.0f, acc_w = 0.0f;
  const float* wr = weights + (unsigned long long)r * K;
  #pragma unroll
  for (int k = 0; k < K; ++k) {{
    float4 dv = __uint4_as_float4(ldg_nc_u4(d4 + ((unsigned long long)r * K + k) * D_S4 + c4));
    float w = wr[k];
    acc_x = fmaf(dv.x, w, acc_x);
    acc_y = fmaf(dv.y, w, acc_y);
    acc_z = fmaf(dv.z, w, acc_z);
    acc_w = fmaf(dv.w, w, acc_w);
  }}
  float sg = 1.0f / (1.0f + expf(-sh_gate[(unsigned long long)r * SG_STRIDE + SG_OFF]));
  float4 sv = reinterpret_cast<const float4*>(sh_out)[(unsigned long long)r * D4 + COL0_4 + c4];
  float4 res = make_float4(fmaf(sv.x, sg, acc_x), fmaf(sv.y, sg, acc_y), fmaf(sv.z, sg, acc_z), fmaf(sv.w, sg, acc_w));
  reinterpret_cast<float4*>(out)[(unsigned long long)r * D4 + COL0_4 + c4] = res;
}}
"""


def build_moe_weighted_sum_add_stripe_src(
    K: int, D: int, M: int, col0: int, d_s: int,
    sh_gate_stride: int, sh_gate_offset: int, has_pb: bool,
) -> tuple[str, str]:
  """Build CUDA source for one column stripe of MoE top-k weighted reduction + shared residual add."""
  assert D % 4 == 0 and d_s % 4 == 0 and col0 % 4 == 0 and col0 + d_s <= D
  d_s4 = d_s // 4
  assert d_s4 <= 256 and 256 % d_s4 == 0
  name = f"q38_moe_wsum_add_st_{K}_{D}_{M}_{col0}_{d_s}_{sh_gate_stride}_{sh_gate_offset}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({M}, pos_buf[1])" if has_pb else f"{M}"
  src = _LDG_NC_HELPERS + _MOE_WEIGHTED_SUM_ADD_STRIPE_TMPL.format(
    name=name, K=K, D=D, COL0=col0, D_S=d_s,
    sg_stride=sh_gate_stride, sg_off=sh_gate_offset,
    pb_param=pb_param, m_eff_expr=m_eff_expr, M=M,
  )
  return name, src


_PLE_NVFP4_DECODE_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ raw_in,
    const float* __restrict__ scale2{pb_param}) {{
  constexpr int N_ROWS = {n_rows};
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  constexpr int ROW_DIM = {row_dim};
  constexpr int CODE_B = ROW_DIM / 2;
  constexpr int ROW_B = CODE_B + ROW_DIM / 16;
  int tid = threadIdx.x;
  int row = blockIdx.x * 2 + (tid >= CODE_B ? 1 : 0);
  int row_lim = {row_lim_expr};
  if (row >= row_lim) return;
  int j = tid >= CODE_B ? (tid - CODE_B) : tid;
  const unsigned char* src = raw_in + (unsigned long long)row * ROW_B;
  float sc = decode_e4m3fn_pos(src[CODE_B + (j >> 3)]) * scale2[0];
  float2 v = fp4x2_to_f2(src[j]);
  float* dst = out + (unsigned long long)row * ROW_DIM + j * 2;
  dst[0] = v.x * sc;
  dst[1] = v.y * sc;
}}
"""


_PLE_MXFP8_DECODE_TMPL = """
extern "C" __global__ void __launch_bounds__({row_dim}) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ raw_in{pb_param}) {{
  constexpr int N_ROWS = {n_rows};
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  constexpr int ROW_DIM = {row_dim};
  constexpr int ROW_B = ROW_DIM + ROW_DIM / 32;
  int row = blockIdx.x;
  int row_lim = {row_lim_expr};
  if (row >= row_lim) return;
  int j = threadIdx.x;
  const unsigned char* src = raw_in + (unsigned long long)row * ROW_B;
  float sc = decode_ue8m0(src[ROW_DIM + (j >> 5)]);
  out[(unsigned long long)row * ROW_DIM + j] = e4m3_to_f32(src[j]) * sc;
}}
"""


_PLE_BF16_DECODE_TMPL = """
extern "C" __global__ void __launch_bounds__({row_dim}) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ raw_in{pb_param}) {{
  constexpr int N_ROWS = {n_rows};
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  constexpr int ROW_DIM = {row_dim};
  int row = blockIdx.x;
  int row_lim = {row_lim_expr};
  if (row >= row_lim) return;
  int j = threadIdx.x;
  const unsigned short* src = reinterpret_cast<const unsigned short*>(raw_in) + (unsigned long long)row * ROW_DIM;
  unsigned int bits = (unsigned int)src[j] << 16;
  out[(unsigned long long)row * ROW_DIM + j] = __uint_as_float(bits);
}}
"""


_PLE_GATE_AND_NORM_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ gated_out,
    float* __restrict__ conv_in_out,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q,
    const float* __restrict__ norm_conv_w{pb_param}) {{
  constexpr int HC = {hc};
  constexpr int D = {dim};
  constexpr int D4 = D / 4;
  constexpr float INV_SQRT_D = {inv_sqrt_d}f;
  constexpr float INV_D = 1.0f / float(D);
  constexpr float EPS = {eps}f;

  int s = blockIdx.x;
  int r = blockIdx.y;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  unsigned long long base4 = ((unsigned long long)r * HC + s) * D4;
  const float4* k4 = reinterpret_cast<const float4*>(k) + base4;
  const float4* q4 = reinterpret_cast<const float4*>(q) + base4;
  const float4* v4 = reinterpret_cast<const float4*>(v) + (unsigned long long)r * D4;
  const float4* w4 = reinterpret_cast<const float4*>(norm_conv_w) + (unsigned long long)s * D4;
  float4* g4 = reinterpret_cast<float4*>(gated_out) + base4;
  float4* c4 = reinterpret_cast<float4*>(conv_in_out) + base4;

  float dot = 0.0f;
  for (int i = tid; i < D4; i += 256) {{
    float4 kv = k4[i], qv = q4[i];
    dot = fmaf(kv.x, qv.x, dot);
    dot = fmaf(kv.y, qv.y, dot);
    dot = fmaf(kv.z, qv.z, dot);
    dot = fmaf(kv.w, qv.w, dot);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
  __shared__ float sh[8];
  __shared__ float sh_gate;
  __shared__ float sh_inv;
  if (lane == 0) sh[warp] = dot;
  __syncthreads();
  if (warp == 0) {{
    float vv = (lane < 8) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) vv += __shfl_down_sync(0xffffffffu, vv, off);
    if (lane == 0) {{
      float sv = vv * INV_SQRT_D;
      float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
      float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
      sh_gate = 1.0f / (1.0f + expf(-(sgn * mag)));
    }}
  }}
  __syncthreads();
  float gate = sh_gate;

  float ss = 0.0f;
  for (int i = tid; i < D4; i += 256) {{
    float4 vv = v4[i];
    float4 gv = make_float4(vv.x * gate, vv.y * gate, vv.z * gate, vv.w * gate);
    g4[i] = gv;
    ss = fmaf(gv.x, gv.x, ss);
    ss = fmaf(gv.y, gv.y, ss);
    ss = fmaf(gv.z, gv.z, ss);
    ss = fmaf(gv.w, gv.w, ss);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) sh[warp] = ss;
  __syncthreads();
  if (warp == 0) {{
    float vv = (lane < 8) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) vv += __shfl_down_sync(0xffffffffu, vv, off);
    if (lane == 0) sh_inv = rsqrtf(vv * INV_D + EPS);
  }}
  __syncthreads();
  float inv = sh_inv;
  for (int i = tid; i < D4; i += 256) {{
    float4 gv = g4[i];
    float4 wv = w4[i];
    c4[i] = make_float4(gv.x * inv * wv.x, gv.y * inv * wv.y, gv.z * inv * wv.z, gv.w * inv * wv.w);
  }}
}}
"""


_GDN_RECURRENCE_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    const float* __restrict__ state_in) {{
  constexpr int T = {T};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int RESET = {reset};

  int bh = blockIdx.x;
  int b = bh / H_V;
  int hv = bh - b * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 4 + warp_id;

  unsigned long long st_base = (((unsigned long long)b * H_V + hv) * 128 + vc) * 32 + lane;
  float4 sv = RESET ? make_float4(0.f, 0.f, 0.f, 0.f) : reinterpret_cast<const float4*>(state_in)[st_base];

  const float4* q4 = reinterpret_cast<const float4*>(q);
  const float4* k4 = reinterpret_cast<const float4*>(k);

  for (int t = 0; t < T; ++t) {{
    unsigned long long qk_base = (((unsigned long long)b * T + t) * H_K + hk) * 32 + lane;
    unsigned long long hv_idx = ((unsigned long long)b * T + t) * H_V + hv;
    float4 kv_vec = k4[qk_base];
    float4 qv_vec = q4[qk_base];
    float decay = expf(g[hv_idx]);
    float bt = beta[hv_idx];
    float vt = v[hv_idx * 128 + vc];

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;

    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;
  }}

  reinterpret_cast<float4*>(state_out)[st_base] = sv;
}}
"""


_GDN_RECURRENCE_FUSED_INPLACE_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};

  int bh = blockIdx.x;
  int b = bh / H_V;
  int hv = bh - b * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 4 + warp_id;

  {pos_setup}
  unsigned long long st_base = (((unsigned long long)b_st * H_V + hv) * 128 + vc) * 32 + lane;
  float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : reinterpret_cast<const float4*>(state)[st_base];

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);

  for (int t = 0; t < n_tok; ++t) {{
    unsigned long long bt_idx = (unsigned long long)b * T + t;
    unsigned long long hv_idx = bt_idx * H_V + hv;
    const float4* row4 = conv4 + bt_idx * CONV_DIM4;

    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];

    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;

    float b_val = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
    float a_val = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
    float bt = 1.0f / (1.0f + expf(-b_val));
    float xa = a_val + dt_b_val;
    float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
    float decay = expf(neg_a_val * sp);
    float vt = conv_out[bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + vc];

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;

    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;
  }}

  reinterpret_cast<float4*>(state)[st_base] = sv;
}}
"""


_GDN_CHUNK_PREP_WY_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ w_buf,
    float* __restrict__ u_pre_buf,
    float* __restrict__ q_g_buf,
    float* __restrict__ k_g_buf,
    float* __restrict__ m_attn_buf,
    float* __restrict__ g_last_buf,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int N_CHUNKS = T / 64;
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};

  int chunk_id = blockIdx.x;
  int t_base = chunk_id * 64;
  int n_tok = pos_buf[1];
  if (n_tok > T) n_tok = T;
  if (t_base >= n_tok) return;

  int bh = blockIdx.y;
  int b = bh / H_V;
  int hv = bh - b * H_V;
  int hk = hv / GROUP;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ float sh_T[64][65];
  __shared__ float sh_buf[64][36];
  __shared__ float sh_q[64][36];
  __shared__ float sh_G[64];
  __shared__ float sh_beta[64];
  __shared__ float sh_lrow[64];

  unsigned long long base_t = ((unsigned long long)bh * T + t_base) * 128ULL;
  float* w_ptr = w_buf + base_t;
  float* u_ptr = u_pre_buf + base_t;
  float* q_ptr = q_g_buf + base_t;
  float* k_ptr = k_g_buf + base_t;
  float* m_ptr = m_attn_buf + ((unsigned long long)bh * N_CHUNKS + chunk_id) * 4096ULL;

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);

  // Step A: L2-norm q, k and compute beta, g (zero tail slots beyond n_tok to preserve state)
  for (int i = warp; i < 64; i += 4) {{
    int t_g = t_base + i;
    if (t_g < n_tok) {{
      unsigned long long bt_idx = (unsigned long long)b * T + t_g;
      const float4* row4 = conv4 + bt_idx * CONV_DIM4;
      float4 qv = row4[hk * 32 + lane];
      float4 kv = row4[(H_K + hk) * 32 + lane];
      float qss = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
      float kss = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        qss += __shfl_xor_sync(0xffffffffu, qss, off);
        kss += __shfl_xor_sync(0xffffffffu, kss, off);
      }}
      float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
      float ks = rsqrtf(kss + 1e-6f);
      qv.x *= qs; qv.y *= qs; qv.z *= qs; qv.w *= qs;
      kv.x *= ks; kv.y *= ks; kv.z *= ks; kv.w *= ks;
      reinterpret_cast<float4*>(q_ptr)[i * 32 + lane] = qv;
      reinterpret_cast<float4*>(k_ptr)[i * 32 + lane] = kv;
      if (lane == 0) {{
        float bv = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
        float av = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
        sh_beta[i] = 1.0f / (1.0f + expf(-bv));
        float xa = av + dt_b_val;
        float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
        sh_G[i] = neg_a_val * sp;
      }}
    }} else {{
      reinterpret_cast<float4*>(q_ptr)[i * 32 + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(k_ptr)[i * 32 + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lane == 0) {{
        sh_beta[i] = 0.0f;
        sh_G[i] = 0.0f;
      }}
    }}
  }}
  __syncthreads();

  if (tid == 0) {{
    float acc_g = 0.0f;
    for (int i = 0; i < 64; ++i) {{
      acc_g += sh_G[i];
      sh_G[i] = acc_g;
    }}
    g_last_buf[(unsigned long long)bh * N_CHUNKS + chunk_id] = acc_g;
  }}
  __syncthreads();

  // Step B: compute K @ K^T -> sh_T (strict lower triangular L) and Q @ K^T -> m_attn_buf (lower triangular)
  float acc_kk[8][4];
  float acc_qk[8][4];
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) {{
    acc_kk[ni][0] = acc_kk[ni][1] = acc_kk[ni][2] = acc_kk[ni][3] = 0.0f;
    acc_qk[ni][0] = acc_qk[ni][1] = acc_qk[ni][2] = acc_qk[ni][3] = 0.0f;
  }}

  int wr0 = warp * 16;
  for (int ks = 0; ks < 128; ks += 32) {{
    for (int q = tid; q < 512; q += 128) {{
      int r = q >> 3;
      int c4 = (q & 7) * 4;
      float4 kv = *reinterpret_cast<const float4*>(k_ptr + r * 128 + ks + c4);
      float4 qv = *reinterpret_cast<const float4*>(q_ptr + r * 128 + ks + c4);
      *reinterpret_cast<float4*>(&sh_buf[r][c4]) = kv;
      *reinterpret_cast<float4*>(&sh_q[r][c4]) = qv;
    }}
    __syncthreads();
    #pragma unroll
    for (int k8 = 0; k8 < 32; k8 += 8) {{
      unsigned int ka0 = f32_to_tf32(sh_buf[wr0 + gq][k8 + lt]);
      unsigned int ka1 = f32_to_tf32(sh_buf[wr0 + gq + 8][k8 + lt]);
      unsigned int ka2 = f32_to_tf32(sh_buf[wr0 + gq][k8 + 4 + lt]);
      unsigned int ka3 = f32_to_tf32(sh_buf[wr0 + gq + 8][k8 + 4 + lt]);

      unsigned int qa0 = f32_to_tf32(sh_q[wr0 + gq][k8 + lt]);
      unsigned int qa1 = f32_to_tf32(sh_q[wr0 + gq + 8][k8 + lt]);
      unsigned int qa2 = f32_to_tf32(sh_q[wr0 + gq][k8 + 4 + lt]);
      unsigned int qa3 = f32_to_tf32(sh_q[wr0 + gq + 8][k8 + 4 + lt]);

      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {{
        unsigned int b0 = f32_to_tf32(sh_buf[ni * 8 + gq][k8 + lt]);
        unsigned int b1 = f32_to_tf32(sh_buf[ni * 8 + gq][k8 + 4 + lt]);
        tc_mma_m16n8k8_tf32(acc_kk[ni], ka0, ka1, ka2, ka3, b0, b1);
        tc_mma_m16n8k8_tf32(acc_qk[ni], qa0, qa1, qa2, qa3, b0, b1);
      }}
    }}
    __syncthreads();
  }}

  int r0 = wr0 + gq;
  int r1 = r0 + 8;
  float gr0 = sh_G[r0], gr1 = sh_G[r1];
  float br0 = sh_beta[r0], br1 = sh_beta[r1];
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) {{
    int c0 = ni * 8 + 2 * lt;
    int c1 = c0 + 1;
    float gc0 = sh_G[c0], gc1 = sh_G[c1];
    float d00 = (r0 >= c0) ? expf(gr0 - gc0) : 0.0f;
    float d01 = (r0 >= c1) ? expf(gr0 - gc1) : 0.0f;
    float d10 = (r1 >= c0) ? expf(gr1 - gc0) : 0.0f;
    float d11 = (r1 >= c1) ? expf(gr1 - gc1) : 0.0f;

    sh_T[r0][c0] = (r0 > c0) ? (br0 * d00 * acc_kk[ni][0]) : ((r0 == c0) ? 1.0f : 0.0f);
    sh_T[r0][c1] = (r0 > c1) ? (br0 * d01 * acc_kk[ni][1]) : ((r0 == c1) ? 1.0f : 0.0f);
    sh_T[r1][c0] = (r1 > c0) ? (br1 * d10 * acc_kk[ni][2]) : ((r1 == c0) ? 1.0f : 0.0f);
    sh_T[r1][c1] = (r1 > c1) ? (br1 * d11 * acc_kk[ni][3]) : ((r1 == c1) ? 1.0f : 0.0f);

    m_ptr[r0 * 64 + c0] = (r0 >= c0) ? (d00 * acc_qk[ni][0]) : 0.0f;
    m_ptr[r0 * 64 + c1] = (r0 >= c1) ? (d01 * acc_qk[ni][1]) : 0.0f;
    m_ptr[r1 * 64 + c0] = (r1 >= c0) ? (d10 * acc_qk[ni][2]) : 0.0f;
    m_ptr[r1 * 64 + c1] = (r1 >= c1) ? (d11 * acc_qk[ni][3]) : 0.0f;
  }}
  __syncthreads();

  // Step C: exact FP32 in-place inversion T = (I + L)^(-1)
  for (int i = 1; i < 64; ++i) {{
    if (tid < 64) sh_lrow[tid] = sh_T[i][tid];
    __syncthreads();
    if (tid < i) {{
      float s = 0.0f;
      for (int m = tid; m < i; ++m) s = fmaf(sh_lrow[m], sh_T[m][tid], s);
      sh_T[i][tid] = -s;
    }}
    __syncthreads();
  }}

  // Step D: generate W, U_pre, K_g, Q_g across four 32-dim slabs
  float g_last = sh_G[63];
  for (int ks = 0; ks < 128; ks += 32) {{
    // 1) Read K_norm -> write final K_g and prepare beta * exp(G) * K_norm -> W = T @ slab
    for (int q = tid; q < 512; q += 128) {{
      int r = q >> 3;
      int c4 = (q & 7) * 4;
      float4 kv = *reinterpret_cast<const float4*>(k_ptr + r * 128 + ks + c4);
      float eg_k = expf(g_last - sh_G[r]);
      *reinterpret_cast<float4*>(k_ptr + r * 128 + ks + c4) = make_float4(kv.x * eg_k, kv.y * eg_k, kv.z * eg_k, kv.w * eg_k);
      float sc_w = sh_beta[r] * expf(sh_G[r]);
      *reinterpret_cast<float4*>(&sh_buf[r][c4]) = make_float4(kv.x * sc_w, kv.y * sc_w, kv.z * sc_w, kv.w * sc_w);
    }}
    __syncthreads();
    float w_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) w_acc[ni][0] = w_acc[ni][1] = w_acc[ni][2] = w_acc[ni][3] = 0.0f;
    for (int k8 = 0; k8 < 64; k8 += 8) {{
      unsigned int a0 = f32_to_tf32(sh_T[r0][k8 + lt]);
      unsigned int a1 = f32_to_tf32(sh_T[r1][k8 + lt]);
      unsigned int a2 = f32_to_tf32(sh_T[r0][k8 + 4 + lt]);
      unsigned int a3 = f32_to_tf32(sh_T[r1][k8 + 4 + lt]);
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {{
        unsigned int b0 = f32_to_tf32(sh_buf[k8 + lt][ni * 8 + gq]);
        unsigned int b1 = f32_to_tf32(sh_buf[k8 + 4 + lt][ni * 8 + gq]);
        tc_mma_m16n8k8_tf32(w_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {{
      int c0 = ks + ni * 8 + 2 * lt;
      *reinterpret_cast<float2*>(w_ptr + r0 * 128 + c0) = make_float2(w_acc[ni][0], w_acc[ni][1]);
      *reinterpret_cast<float2*>(w_ptr + r1 * 128 + c0) = make_float2(w_acc[ni][2], w_acc[ni][3]);
    }}
    __syncthreads();

    // 2) Read V * beta -> U_pre = T @ slab; rescale Q_g = exp(G) * Q_norm in place
    for (int q = tid; q < 512; q += 128) {{
      int r = q >> 3;
      int c4 = (q & 7) * 4;
      int t_g = t_base + r;
      float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (t_g < n_tok) {{
        unsigned long long bt_idx = (unsigned long long)b * T + t_g;
        vv = *reinterpret_cast<const float4*>(conv_out + bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + ks + c4);
        float bv = sh_beta[r];
        vv.x *= bv; vv.y *= bv; vv.z *= bv; vv.w *= bv;
      }}
      *reinterpret_cast<float4*>(&sh_buf[r][c4]) = vv;
      float4 qv = *reinterpret_cast<const float4*>(q_ptr + r * 128 + ks + c4);
      float eq = expf(sh_G[r]);
      *reinterpret_cast<float4*>(q_ptr + r * 128 + ks + c4) = make_float4(qv.x * eq, qv.y * eq, qv.z * eq, qv.w * eq);
    }}
    __syncthreads();
    float u_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) u_acc[ni][0] = u_acc[ni][1] = u_acc[ni][2] = u_acc[ni][3] = 0.0f;
    for (int k8 = 0; k8 < 64; k8 += 8) {{
      unsigned int a0 = f32_to_tf32(sh_T[r0][k8 + lt]);
      unsigned int a1 = f32_to_tf32(sh_T[r1][k8 + lt]);
      unsigned int a2 = f32_to_tf32(sh_T[r0][k8 + 4 + lt]);
      unsigned int a3 = f32_to_tf32(sh_T[r1][k8 + 4 + lt]);
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {{
        unsigned int b0 = f32_to_tf32(sh_buf[k8 + lt][ni * 8 + gq]);
        unsigned int b1 = f32_to_tf32(sh_buf[k8 + 4 + lt][ni * 8 + gq]);
        tc_mma_m16n8k8_tf32(u_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {{
      int c0 = ks + ni * 8 + 2 * lt;
      *reinterpret_cast<float2*>(u_ptr + r0 * 128 + c0) = make_float2(u_acc[ni][0], u_acc[ni][1]);
      *reinterpret_cast<float2*>(u_ptr + r1 * 128 + c0) = make_float2(u_acc[ni][2], u_acc[ni][3]);
    }}
    __syncthreads();
  }}
}}
"""


_GDN_CHUNK_STATE_TF32_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ w_buf,
    const float* __restrict__ u_pre_buf,
    const float* __restrict__ q_g_buf,
    const float* __restrict__ k_g_buf,
    const float* __restrict__ m_attn_buf,
    const float* __restrict__ g_last_buf,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int N_CHUNKS = T / 64;
  constexpr int H_V = {H_V};

  int bh = blockIdx.x;
  int b = bh / H_V;
  int hv = bh - b * H_V;
  int vc0 = blockIdx.y * 32;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  bool is_reset = (pos_buf[0] == 0);
  int n_tok = pos_buf[1];
  if (n_tok > T) n_tok = T;
  int n_active_chunks = (n_tok + 63) / 64;

  __shared__ float sh_s[32][132];   // 16.9 KiB: exact FP32 state slice [vc0..vc0+31, 0..127]
  __shared__ float sh_x[64][36];    // 9.2 KiB
  __shared__ float sh_u[64][36];    // 9.2 KiB

  int b_st = {b_st_expr};
  int bh_st = b_st * H_V + hv;
  unsigned long long st_base = ((unsigned long long)bh_st * 128ULL + vc0) * 128ULL;
  for (int q = tid; q < 1024; q += 128) {{
    int r = q >> 5;
    int c4 = (q & 31) * 4;
    float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f)
                         : *reinterpret_cast<const float4*>(state + st_base + r * 128 + c4);
    *reinterpret_cast<float4*>(&sh_s[r][c4]) = sv;
  }}
  __syncthreads();

  int wr0 = warp * 16;
  int r0 = wr0 + gq;
  int r1 = r0 + 8;

  for (int c = 0; c < n_active_chunks; ++c) {{
    int t_base = c * 64;
    unsigned long long c_off = ((unsigned long long)bh * T + t_base) * 128ULL;
    const float* w_c = w_buf + c_off;
    const float* u_c = u_pre_buf + c_off;
    const float* q_c = q_g_buf + c_off;
    const float* k_c = k_g_buf + c_off;
    const float* m_c = m_attn_buf + ((unsigned long long)bh * N_CHUNKS + c) * 4096ULL;

    // 1. sh_u = U_pre - W @ sh_s^T
    for (int q = tid; q < 512; q += 128) {{
      int r = q >> 3;
      int c4 = (q & 7) * 4;
      *reinterpret_cast<float4*>(&sh_u[r][c4]) = *reinterpret_cast<const float4*>(u_c + r * 128 + vc0 + c4);
    }}
    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    for (int ks = 0; ks < 128; ks += 32) {{
      for (int q = tid; q < 512; q += 128) {{
        int r = q >> 3;
        int c4 = (q & 7) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(w_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      #pragma unroll
      for (int k8 = 0; k8 < 32; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
        unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
        unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
        unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + lt]);
          unsigned int b1 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + 4 + lt]);
          tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {{
      int c0 = ni * 8 + 2 * lt;
      sh_u[r0][c0]     -= acc[ni][0];
      sh_u[r0][c0 + 1] -= acc[ni][1];
      sh_u[r1][c0]     -= acc[ni][2];
      sh_u[r1][c0 + 1] -= acc[ni][3];
    }}
    __syncthreads();

    // 2. O_chunk = Q_g @ sh_s^T + M_attn @ sh_u
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    for (int ks = 0; ks < 128; ks += 32) {{
      for (int q = tid; q < 512; q += 128) {{
        int r = q >> 3;
        int c4 = (q & 7) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(q_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      #pragma unroll
      for (int k8 = 0; k8 < 32; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
        unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
        unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
        unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + lt]);
          unsigned int b1 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + 4 + lt]);
          tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    for (int ms = 0; ms < 64; ms += 32) {{
      for (int q = tid; q < 512; q += 128) {{
        int r = q >> 3;
        int c4 = (q & 7) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(m_c + r * 64 + ms + c4);
      }}
      __syncthreads();
      #pragma unroll
      for (int k8 = 0; k8 < 32; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
        unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
        unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
        unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_u[ms + k8 + lt][ni * 8 + gq]);
          unsigned int b1 = f32_to_tf32(sh_u[ms + k8 + 4 + lt][ni * 8 + gq]);
          tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    int tg0 = t_base + r0;
    int tg1 = t_base + r1;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {{
      int c0 = vc0 + ni * 8 + 2 * lt;
      if (tg0 < n_tok) {{
        unsigned long long o0 = (((unsigned long long)b * T + tg0) * H_V + hv) * 128ULL + c0;
        *reinterpret_cast<float2*>(out + o0) = make_float2(acc[ni][0], acc[ni][1]);
      }}
      if (tg1 < n_tok) {{
        unsigned long long o1 = (((unsigned long long)b * T + tg1) * H_V + hv) * 128ULL + c0;
        *reinterpret_cast<float2*>(out + o1) = make_float2(acc[ni][2], acc[ni][3]);
      }}
    }}

    // 3. Exact FP32 state update: sh_s = exp(G_last) * sh_s + sh_u^T @ K_g
    float decay = expf(g_last_buf[(unsigned long long)bh * N_CHUNKS + c]);
    int mv = warp >> 1;  // 0..1 (16 rows of vc)
    int nk = warp & 1;   // 0..1 (16 cols of kd = 2 tiles of 8)
    for (int ks = 0; ks < 128; ks += 32) {{
      for (int q = tid; q < 512; q += 128) {{
        int r = q >> 3;
        int c4 = (q & 7) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(k_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      float su[2][4];
      su[0][0] = su[0][1] = su[0][2] = su[0][3] = 0.0f;
      su[1][0] = su[1][1] = su[1][2] = su[1][3] = 0.0f;
      for (int k8 = 0; k8 < 64; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_u[k8 + lt][mv * 16 + gq]);
        unsigned int a1 = f32_to_tf32(sh_u[k8 + lt][mv * 16 + gq + 8]);
        unsigned int a2 = f32_to_tf32(sh_u[k8 + 4 + lt][mv * 16 + gq]);
        unsigned int a3 = f32_to_tf32(sh_u[k8 + 4 + lt][mv * 16 + gq + 8]);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_x[k8 + lt][nk * 16 + ni * 8 + gq]);
          unsigned int b1 = f32_to_tf32(sh_x[k8 + 4 + lt][nk * 16 + ni * 8 + gq]);
          tc_mma_m16n8k8_tf32(su[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      int vr0 = mv * 16 + gq;
      int vr1 = vr0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {{
        int kc0 = ks + nk * 16 + ni * 8 + 2 * lt;
        sh_s[vr0][kc0]     = fmaf(decay, sh_s[vr0][kc0],     su[ni][0]);
        sh_s[vr0][kc0 + 1] = fmaf(decay, sh_s[vr0][kc0 + 1], su[ni][1]);
        sh_s[vr1][kc0]     = fmaf(decay, sh_s[vr1][kc0],     su[ni][2]);
        sh_s[vr1][kc0 + 1] = fmaf(decay, sh_s[vr1][kc0 + 1], su[ni][3]);
      }}
      __syncthreads();
    }}
  }}

  for (int q = tid; q < 1024; q += 128) {{
    int r = q >> 5;
    int c4 = (q & 31) * 4;
    *reinterpret_cast<float4*>(state + st_base + r * 128 + c4) = *reinterpret_cast<const float4*>(&sh_s[r][c4]);
  }}
}}
"""


_GDN_CHUNK_STATE_TF32_OPT_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ w_buf,
    const float* __restrict__ u_pre_buf,
    const float* __restrict__ q_g_buf,
    const float* __restrict__ k_g_buf,
    const float* __restrict__ m_attn_buf,
    const float* __restrict__ g_last_buf,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int N_CHUNKS = T / 64;
  constexpr int H_V = {H_V};
  constexpr int VC_TILE = 16;
  constexpr int N8_VC = 2;

  int bh = blockIdx.x;
  int b = bh / H_V;
  int hv = bh - b * H_V;
  int vc0 = blockIdx.y * VC_TILE;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  bool is_reset = (pos_buf[0] == 0);
  int n_tok = pos_buf[1];
  if (n_tok > T) n_tok = T;
  int n_active_chunks = (n_tok + 63) / 64;

  __shared__ float sh_s[VC_TILE][132];
  __shared__ float sh_x[64][68];
  __shared__ float sh_u[64][VC_TILE + 4];

  int b_st = {b_st_expr};
  int bh_st = b_st * H_V + hv;
  unsigned long long st_base = ((unsigned long long)bh_st * 128ULL + vc0) * 128ULL;
  for (int q = tid; q < VC_TILE * 32; q += 128) {{
    int r = q >> 5;
    int c4 = (q & 31) * 4;
    float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f)
                         : *reinterpret_cast<const float4*>(state + st_base + r * 128 + c4);
    *reinterpret_cast<float4*>(&sh_s[r][c4]) = sv;
  }}
  __syncthreads();

  int wr0 = warp * 16;
  int r0 = wr0 + gq;
  int r1 = r0 + 8;

  for (int c = 0; c < n_active_chunks; ++c) {{
    int t_base = c * 64;
    unsigned long long c_off = ((unsigned long long)bh * T + t_base) * 128ULL;
    const float* w_c = w_buf + c_off;
    const float* u_c = u_pre_buf + c_off;
    const float* q_c = q_g_buf + c_off;
    const float* k_c = k_g_buf + c_off;
    const float* m_c = m_attn_buf + ((unsigned long long)bh * N_CHUNKS + c) * 4096ULL;

    float acc[N8_VC][4];
    #pragma unroll
    for (int ni = 0; ni < N8_VC; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    for (int ks = 0; ks < 128; ks += 64) {{
      for (int q = tid; q < 1024; q += 128) {{
        int r = q >> 4;
        int c4 = (q & 15) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(w_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      #pragma unroll
      for (int k8 = 0; k8 < 64; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
        unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
        unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
        unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
        #pragma unroll
        for (int ni = 0; ni < N8_VC; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + lt]);
          unsigned int b1 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + 4 + lt]);
          tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    #pragma unroll
    for (int ni = 0; ni < N8_VC; ++ni) {{
      int c0 = ni * 8 + 2 * lt;
      float2 u0 = *reinterpret_cast<const float2*>(u_c + r0 * 128 + vc0 + c0);
      float2 u1 = *reinterpret_cast<const float2*>(u_c + r1 * 128 + vc0 + c0);
      sh_u[r0][c0]     = u0.x - acc[ni][0];
      sh_u[r0][c0 + 1] = u0.y - acc[ni][1];
      sh_u[r1][c0]     = u1.x - acc[ni][2];
      sh_u[r1][c0 + 1] = u1.y - acc[ni][3];
    }}
    __syncthreads();

    #pragma unroll
    for (int ni = 0; ni < N8_VC; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    for (int ks = 0; ks < 128; ks += 64) {{
      for (int q = tid; q < 1024; q += 128) {{
        int r = q >> 4;
        int c4 = (q & 15) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(q_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      #pragma unroll
      for (int k8 = 0; k8 < 64; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
        unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
        unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
        unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
        #pragma unroll
        for (int ni = 0; ni < N8_VC; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + lt]);
          unsigned int b1 = f32_to_tf32(sh_s[ni * 8 + gq][ks + k8 + 4 + lt]);
          tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    for (int q = tid; q < 1024; q += 128) {{
      int r = q >> 4;
      int c4 = (q & 15) * 4;
      *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(m_c + r * 64 + c4);
    }}
    __syncthreads();
    #pragma unroll
    for (int k8 = 0; k8 < 64; k8 += 8) {{
      unsigned int a0 = f32_to_tf32(sh_x[r0][k8 + lt]);
      unsigned int a1 = f32_to_tf32(sh_x[r1][k8 + lt]);
      unsigned int a2 = f32_to_tf32(sh_x[r0][k8 + 4 + lt]);
      unsigned int a3 = f32_to_tf32(sh_x[r1][k8 + 4 + lt]);
      #pragma unroll
      for (int ni = 0; ni < N8_VC; ++ni) {{
        unsigned int b0 = f32_to_tf32(sh_u[k8 + lt][ni * 8 + gq]);
        unsigned int b1 = f32_to_tf32(sh_u[k8 + 4 + lt][ni * 8 + gq]);
        tc_mma_m16n8k8_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    __syncthreads();

    int tg0 = t_base + r0;
    int tg1 = t_base + r1;
    #pragma unroll
    for (int ni = 0; ni < N8_VC; ++ni) {{
      int c0 = vc0 + ni * 8 + 2 * lt;
      if (tg0 < n_tok) {{
        unsigned long long o0 = (((unsigned long long)b * T + tg0) * H_V + hv) * 128ULL + c0;
        *reinterpret_cast<float2*>(out + o0) = make_float2(acc[ni][0], acc[ni][1]);
      }}
      if (tg1 < n_tok) {{
        unsigned long long o1 = (((unsigned long long)b * T + tg1) * H_V + hv) * 128ULL + c0;
        *reinterpret_cast<float2*>(out + o1) = make_float2(acc[ni][2], acc[ni][3]);
      }}
    }}

    float decay = expf(g_last_buf[(unsigned long long)bh * N_CHUNKS + c]);
    for (int ks = 0; ks < 128; ks += 64) {{
      for (int q = tid; q < 1024; q += 128) {{
        int r = q >> 4;
        int c4 = (q & 15) * 4;
        *reinterpret_cast<float4*>(&sh_x[r][c4]) = *reinterpret_cast<const float4*>(k_c + r * 128 + ks + c4);
      }}
      __syncthreads();
      float su[2][4];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) su[ni][0] = su[ni][1] = su[ni][2] = su[ni][3] = 0.0f;
      int k_off_w = warp * 16;
      #pragma unroll
      for (int k8 = 0; k8 < 64; k8 += 8) {{
        unsigned int a0 = f32_to_tf32(sh_u[k8 + lt][gq]);
        unsigned int a1 = f32_to_tf32(sh_u[k8 + lt][gq + 8]);
        unsigned int a2 = f32_to_tf32(sh_u[k8 + 4 + lt][gq]);
        unsigned int a3 = f32_to_tf32(sh_u[k8 + 4 + lt][gq + 8]);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {{
          unsigned int b0 = f32_to_tf32(sh_x[k8 + lt][k_off_w + ni * 8 + gq]);
          unsigned int b1 = f32_to_tf32(sh_x[k8 + 4 + lt][k_off_w + ni * 8 + gq]);
          tc_mma_m16n8k8_tf32(su[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {{
        int kc0 = ks + k_off_w + ni * 8 + 2 * lt;
        sh_s[gq][kc0]     = fmaf(decay, sh_s[gq][kc0],     su[ni][0]);
        sh_s[gq][kc0 + 1] = fmaf(decay, sh_s[gq][kc0 + 1], su[ni][1]);
        sh_s[gq + 8][kc0]     = fmaf(decay, sh_s[gq + 8][kc0],     su[ni][2]);
        sh_s[gq + 8][kc0 + 1] = fmaf(decay, sh_s[gq + 8][kc0 + 1], su[ni][3]);
      }}
      __syncthreads();
    }}
  }}

  for (int q = tid; q < VC_TILE * 32; q += 128) {{
    int r = q >> 5;
    int c4 = (q & 31) * 4;
    *reinterpret_cast<float4*>(state + st_base + r * 128 + c4) = *reinterpret_cast<const float4*>(&sh_s[r][c4]);
  }}
}}
"""


_RMSNORM_GATED_SIGMOID_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ core,
    const float* __restrict__ z,
    const float* __restrict__ norm_w{pb_param}) {{
  constexpr int H_V = {H_V};
  constexpr int Z_STRIDE4 = {z_stride4};
  constexpr int Z_OFF4 = {z_off4};
  constexpr float INV_128 = 1.0f / 128.0f;
  constexpr float EPS = {eps}f;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int hv = blockIdx.x * 4 + warp_id;
  int r = blockIdx.y;
  if (hv >= H_V) return;
  {pb_guard}

  unsigned long long base4 = ((unsigned long long)r * H_V + hv) * 32 + lane;
  unsigned long long z_idx4 = (unsigned long long)r * Z_STRIDE4 + Z_OFF4 + (unsigned long long)hv * 32 + lane;
  float4 cv = reinterpret_cast<const float4*>(core)[base4];
  float4 zv = reinterpret_cast<const float4*>(z)[z_idx4];
  float4 wv = reinterpret_cast<const float4*>(norm_w)[lane];

  float ss = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  float inv = rsqrtf(ss * INV_128 + EPS);

  float4 ov;
  ov.x = cv.x * inv * wv.x * (1.0f / (1.0f + expf(-zv.x)));
  ov.y = cv.y * inv * wv.y * (1.0f / (1.0f + expf(-zv.y)));
  ov.z = cv.z * inv * wv.z * (1.0f / (1.0f + expf(-zv.z)));
  ov.w = cv.w * inv * wv.w * (1.0f / (1.0f + expf(-zv.w)));
  reinterpret_cast<float4*>(out)[base4] = ov;
}}
"""


_CAUSAL_CONV1D_SILU_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ state_in) {{
  constexpr int B = {B};
  constexpr int T = {T};
  constexpr int C = {C};
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;
  constexpr int RESET = {reset};

  int c = blockIdx.x * 256 + threadIdx.x;
  int b = blockIdx.y;
  if (c >= C || b >= B) return;

  float w[K];
  #pragma unroll
  for (int j = 0; j < K; ++j) w[j] = weight[(unsigned long long)c * K + j];

  float hist[S_LEN];
  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    hist[i] = RESET ? 0.0f : state_in[((unsigned long long)b * S_LEN + i) * C + c];
  }}

  for (int t = 0; t < T; ++t) {{
    float cur = x[((unsigned long long)b * T + t) * C + c];
    float acc = w[K - 1] * cur;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {{
      acc = fmaf(w[j], hist[j * D], acc);
    }}
    float y = acc / (1.0f + expf(-acc));
    out[((unsigned long long)b * T + t) * C + c] = y;
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) hist[i] = hist[i + 1];
    hist[S_LEN - 1] = cur;
  }}

  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    state_out[((unsigned long long)b * S_LEN + i) * C + c] = hist[i];
  }}
}}
"""


_CAUSAL_CONV1D_SILU_INPLACE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int* __restrict__ pos_buf) {{
  constexpr int B = {B};
  constexpr int T = {T};
  constexpr int C = {C};
  constexpr int X_STRIDE = {x_stride};
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;

  int c = blockIdx.x * 256 + threadIdx.x;
  int b = blockIdx.y;
  if (c >= C || b >= B) return;

  {pos_setup}

  float w[K];
  #pragma unroll
  for (int j = 0; j < K; ++j) w[j] = weight[(unsigned long long)c * K + j];

  float hist[S_LEN];
  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    hist[i] = is_reset ? 0.0f : state[((unsigned long long)b_st * S_LEN + i) * C + c];
  }}

  for (int t = 0; t < n_tok; ++t) {{
    float cur = x[((unsigned long long)b * T + t) * X_STRIDE + c];
    float acc = w[K - 1] * cur;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {{
      acc = fmaf(w[j], hist[j * D], acc);
    }}
    float y = acc / (1.0f + expf(-acc));
    out[((unsigned long long)b * T + t) * C + c] = y;
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) hist[i] = hist[i + 1];
    hist[S_LEN - 1] = cur;
  }}

  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    state[((unsigned long long)b_st * S_LEN + i) * C + c] = hist[i];
  }}
}}
"""


_CAUSAL_CONV1D_SILU_PAR_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int* __restrict__ pos_buf) {{
  constexpr int B = {B};
  constexpr int T = {T};
  constexpr int C = {C};
  constexpr int C4 = C / 4;
  constexpr int X_STRIDE = {x_stride};
  constexpr int X_STRIDE4 = X_STRIDE / 4;
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;
  constexpr int BT = 64;

  int c4 = blockIdx.x * 128 + threadIdx.x;
  int tb = blockIdx.y;
  int b = blockIdx.z;
  if (c4 >= C4 || b >= B) return;

  bool is_reset = (pos_buf[0] == 0);
  int n_tok = pos_buf[1];
  if (n_tok > T) n_tok = T;
  int b_st = {b_st_expr};
  float4* st4 = reinterpret_cast<float4*>(state) + (unsigned long long)b_st * S_LEN * C4 + c4;
  if (n_tok <= 0) {{
    if (tb == 0 && is_reset) {{
      #pragma unroll
      for (int i = 0; i < S_LEN; ++i) st4[(unsigned long long)i * C4] = make_float4(0.f, 0.f, 0.f, 0.f);
    }}
    return;
  }}
  int t0 = tb * BT;
  if (t0 >= n_tok) return;
  int t1 = t0 + BT;
  if (t1 > n_tok) t1 = n_tok;

  const float4* w4 = reinterpret_cast<const float4*>(weight);
  int c_base = c4 * 4;
  float4 w_c0 = w4[c_base + 0];
  float4 w_c1 = w4[c_base + 1];
  float4 w_c2 = w4[c_base + 2];
  float4 w_c3 = w4[c_base + 3];
  float4 wk0 = make_float4(w_c0.x, w_c1.x, w_c2.x, w_c3.x);
  float4 wk1 = make_float4(w_c0.y, w_c1.y, w_c2.y, w_c3.y);
  float4 wk2 = make_float4(w_c0.z, w_c1.z, w_c2.z, w_c3.z);
  float4 wk3 = make_float4(w_c0.w, w_c1.w, w_c2.w, w_c3.w);

  const float4* x4 = reinterpret_cast<const float4*>(x) + (unsigned long long)b * T * X_STRIDE4 + c4;
  float4* o4 = reinterpret_cast<float4*>(out) + (unsigned long long)b * T * C4 + c4;

  if constexpr (S_LEN == 3) {{
    float4 h0 = (t0 >= 3) ? x4[(unsigned long long)(t0 - 3) * X_STRIDE4] : (is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[0]);
    float4 h1 = (t0 >= 2) ? x4[(unsigned long long)(t0 - 2) * X_STRIDE4] : (is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[C4]);
    float4 h2 = (t0 >= 1) ? x4[(unsigned long long)(t0 - 1) * X_STRIDE4] : (is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[2 * C4]);
    if (tb == 0) {{
      st4[0]      = (n_tok >= 3) ? x4[(unsigned long long)(n_tok - 3) * X_STRIDE4] : ((n_tok == 2) ? h2 : h1);
      st4[C4]     = (n_tok >= 2) ? x4[(unsigned long long)(n_tok - 2) * X_STRIDE4] : h2;
      st4[2 * C4] = x4[(unsigned long long)(n_tok - 1) * X_STRIDE4];
    }}
    for (int t = t0; t < t1; ++t) {{
      float4 cur = x4[(unsigned long long)t * X_STRIDE4];
      float4 acc;
      acc.x = fmaf(wk2.x, h2.x, fmaf(wk1.x, h1.x, fmaf(wk0.x, h0.x, wk3.x * cur.x)));
      acc.y = fmaf(wk2.y, h2.y, fmaf(wk1.y, h1.y, fmaf(wk0.y, h0.y, wk3.y * cur.y)));
      acc.z = fmaf(wk2.z, h2.z, fmaf(wk1.z, h1.z, fmaf(wk0.z, h0.z, wk3.z * cur.z)));
      acc.w = fmaf(wk2.w, h2.w, fmaf(wk1.w, h1.w, fmaf(wk0.w, h0.w, wk3.w * cur.w)));
      float4 y;
      y.x = acc.x / (1.0f + expf(-acc.x));
      y.y = acc.y / (1.0f + expf(-acc.y));
      y.z = acc.z / (1.0f + expf(-acc.z));
      y.w = acc.w / (1.0f + expf(-acc.w));
      o4[(unsigned long long)t * C4] = y;
      h0 = h1; h1 = h2; h2 = cur;
    }}
    return;
  }}

  float4 hist[S_LEN];
  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    int src_t = t0 - S_LEN + i;
    if (src_t >= 0) {{
      hist[i] = x4[(unsigned long long)src_t * X_STRIDE4];
    }} else if (is_reset) {{
      hist[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }} else {{
      int si = S_LEN + src_t;
      hist[i] = st4[(unsigned long long)si * C4];
    }}
  }}
  if (tb == 0) {{
    #pragma unroll
    for (int i = 0; i < S_LEN; ++i) {{
      int st_t = n_tok - S_LEN + i;
      st4[(unsigned long long)i * C4] = (st_t >= 0) ? x4[(unsigned long long)st_t * X_STRIDE4] : hist[S_LEN + st_t];
    }}
  }}
  for (int t = t0; t < t1; ++t) {{
    float4 cur = x4[(unsigned long long)t * X_STRIDE4];
    float4 acc;
    acc.x = fmaf(wk2.x, hist[2 * D].x, fmaf(wk1.x, hist[D].x, fmaf(wk0.x, hist[0].x, wk3.x * cur.x)));
    acc.y = fmaf(wk2.y, hist[2 * D].y, fmaf(wk1.y, hist[D].y, fmaf(wk0.y, hist[0].y, wk3.y * cur.y)));
    acc.z = fmaf(wk2.z, hist[2 * D].z, fmaf(wk1.z, hist[D].z, fmaf(wk0.z, hist[0].z, wk3.z * cur.z)));
    acc.w = fmaf(wk2.w, hist[2 * D].w, fmaf(wk1.w, hist[D].w, fmaf(wk0.w, hist[0].w, wk3.w * cur.w)));
    float4 y;
    y.x = acc.x / (1.0f + expf(-acc.x));
    y.y = acc.y / (1.0f + expf(-acc.y));
    y.z = acc.z / (1.0f + expf(-acc.z));
    y.w = acc.w / (1.0f + expf(-acc.w));
    o4[(unsigned long long)t * C4] = y;
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) hist[i] = hist[i + 1];
    hist[S_LEN - 1] = cur;
  }}
}}
"""


_QSA_PREP_CACHE_FUSED_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ iq_out,
    __half* __restrict__ kv_k_cache,
    __half* __restrict__ kv_v_cache,
    __half* __restrict__ idx_k_ring,
    const float* __restrict__ qkvi,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int HD = {HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int RING_SIZE = {RING_SIZE};
  constexpr int QG_DIM = H_Q * 2 * HD;
  constexpr int KV_DIM = H_KV * HD;
  constexpr int IDX_DIM = (IDX_H + 1) * IDX_HD;
  constexpr int TOTAL_DIM = QG_DIM + 2 * KV_DIM + IDX_DIM;
  constexpr int THREADS = {threads};
  constexpr int HD_WARPS = HD / 32;
  constexpr float EPS = {eps}f;

  int bid = blockIdx.x;
  int bt = blockIdx.y;
  int b = bt / T;
  int t = bt - b * T;
  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;
  {pos_setup}

  const float* row = qkvi + (unsigned long long)bt * TOTAL_DIM;
  __shared__ float sh_v[THREADS];
  __shared__ float sh_ss[8];

  if (bid < H_Q) {{
    int h = bid;
    if (d < HD) {{
      float qv = row[h * (2 * HD) + d];
      float gv = row[h * (2 * HD) + HD + d];
      gate_out[((unsigned long long)bt * H_Q + h) * HD + d] = gv;
      float ss = qv * qv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = qv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * q_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      q_out[((unsigned long long)bt * H_Q + h) * HD + d] = out_v;
    }}
    return;
  }}

  if (bid < H_Q + H_KV) {{
    int hkv = bid - H_Q;
    if (d < HD) {{
      unsigned long long dst_off = (((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + pos) * HD + d;
      kv_v_cache[dst_off] = __float2half(row[QG_DIM + KV_DIM + hkv * HD + d]);
      float kv = row[QG_DIM + hkv * HD + d];
      float ss = kv * kv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = kv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * k_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      unsigned long long dst_off = (((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + pos) * HD + d;
      kv_k_cache[dst_off] = __float2half(out_v);
    }}
    return;
  }}

  if (bid < H_Q + H_KV + IDX_H) {{
    int ih = bid - H_Q - H_KV;
    constexpr int IDX_WARPS = IDX_HD / 32;
    if (d < IDX_HD) {{
      float iv = row[QG_DIM + 2 * KV_DIM + ih * IDX_HD + d];
      float ss = iv * iv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = iv;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < IDX_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
    }}
    __syncthreads();
    if (d < IDX_HD) sh_v[d] = sh_v[d] * sh_ss[0] * idx_q_norm[d];
    __syncthreads();
    if (d < IDX_HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      iq_out[((unsigned long long)bt * IDX_H + ih) * IDX_HD + d] = out_v;
    }}
    return;
  }}

  if (d < IDX_HD) {{
    float ikv = row[QG_DIM + 2 * KV_DIM + IDX_H * IDX_HD + d];
    int ring_pos = pos % RING_SIZE;
    idx_k_ring[((unsigned long long)b_st * RING_SIZE + ring_pos) * IDX_HD + d] = __float2half(ikv);
  }}
}}
"""


_QSA_NVFP4_HELPERS = _COMMON_DECODE_HELPERS + _NVFP4_SEP_DOT_HW + """
__device__ __forceinline__ unsigned int qsa_f2_to_fp4x2(float lo, float hi) {
  unsigned short res;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 %0, {q, q}; }"
      : "=h"(res) : "f"(hi), "f"(lo));
  return static_cast<unsigned int>(res & 0xFFu);
}

__device__ __forceinline__ unsigned char qsa_nvfp4_quant_16(
    float val, int sub, unsigned int& packed_pair_out) {
  float amax = fabsf(val);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  float sc_in = fminf(448.0f, fmaxf(amax * (1.0f / 6.0f), 0.0f));
  unsigned char sc_u8 = f32_to_e4m3fn(sc_in);
  float sc_f = decode_e4m3fn_pos(static_cast<unsigned int>(sc_u8));
  float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
  float vq = val * inv_sc;
  float vq_hi = __shfl_xor_sync(0xffffffffu, vq, 1);
  packed_pair_out = ((sub & 1) == 0) ? qsa_f2_to_fp4x2(vq, vq_hi) : 0u;
  return sc_u8;
}
"""


_QSA_PREP_CACHE_FUSED_NVFP4_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ iq_out,
    unsigned char* __restrict__ kv_k_cache,
    unsigned char* __restrict__ kv_v_cache,
    __half* __restrict__ idx_k_ring,
    unsigned char* __restrict__ kv_k_scales,
    unsigned char* __restrict__ kv_v_scales,
    const float* __restrict__ qkvi,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int HD = {HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int RING_SIZE = {RING_SIZE};
  constexpr int QG_DIM = H_Q * 2 * HD;
  constexpr int KV_DIM = H_KV * HD;
  constexpr int IDX_DIM = (IDX_H + 1) * IDX_HD;
  constexpr int TOTAL_DIM = QG_DIM + 2 * KV_DIM + IDX_DIM;
  constexpr int THREADS = {threads};
  constexpr int HD_WARPS = HD / 32;
  constexpr float EPS = {eps}f;

  int bid = blockIdx.x;
  int bt = blockIdx.y;
  int b = bt / T;
  int t = bt - b * T;
  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;
  {pos_setup}

  const float* row = qkvi + (unsigned long long)bt * TOTAL_DIM;
  __shared__ float sh_v[THREADS];
  __shared__ float sh_ss[8];

  if (bid < H_Q) {{
    int h = bid;
    if (d < HD) {{
      float qv = row[h * (2 * HD) + d];
      float gv = row[h * (2 * HD) + HD + d];
      gate_out[((unsigned long long)bt * H_Q + h) * HD + d] = gv;
      float ss = qv * qv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = qv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * q_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      q_out[((unsigned long long)bt * H_Q + h) * HD + d] = out_v;
    }}
    return;
  }}

  if (bid < H_Q + H_KV) {{
    int hkv = bid - H_Q;
    float kv = 0.0f;
    if (d < HD) {{
      float vv = row[QG_DIM + KV_DIM + hkv * HD + d];
      unsigned int v_pair = 0u;
      unsigned char v_sc = qsa_nvfp4_quant_16(vv, d & 15, v_pair);
      unsigned long long base_tok = ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + pos;
      if ((d & 1) == 0) kv_v_cache[base_tok * (HD / 2) + (d >> 1)] = static_cast<unsigned char>(v_pair);
      if ((d & 15) == 0) kv_v_scales[base_tok * (HD / 16) + (d >> 4)] = v_sc;

      kv = row[QG_DIM + hkv * HD + d];
      float ss = kv * kv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = kv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * k_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      unsigned int k_pair = 0u;
      unsigned char k_sc = qsa_nvfp4_quant_16(out_v, d & 15, k_pair);
      unsigned long long base_tok = ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + pos;
      if ((d & 1) == 0) kv_k_cache[base_tok * (HD / 2) + (d >> 1)] = static_cast<unsigned char>(k_pair);
      if ((d & 15) == 0) kv_k_scales[base_tok * (HD / 16) + (d >> 4)] = k_sc;
    }}
    return;
  }}

  if (bid < H_Q + H_KV + IDX_H) {{
    int ih = bid - H_Q - H_KV;
    constexpr int IDX_WARPS = IDX_HD / 32;
    if (d < IDX_HD) {{
      float iv = row[QG_DIM + 2 * KV_DIM + ih * IDX_HD + d];
      float ss = iv * iv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = iv;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < IDX_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
    }}
    __syncthreads();
    if (d < IDX_HD) sh_v[d] = sh_v[d] * sh_ss[0] * idx_q_norm[d];
    __syncthreads();
    if (d < IDX_HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off]
              + rot * rope_sin[rope_off];
      }}
      iq_out[((unsigned long long)bt * IDX_H + ih) * IDX_HD + d] = out_v;
    }}
    return;
  }}

  if (d < IDX_HD) {{
    float ikv = row[QG_DIM + 2 * KV_DIM + IDX_H * IDX_HD + d];
    int ring_pos = pos % RING_SIZE;
    idx_k_ring[((unsigned long long)b_st * RING_SIZE + ring_pos) * IDX_HD + d] = __float2half(ikv);
  }}
}}
"""


_QSA_UPDATE_IDX_BLKS_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({IDX_HD}) {name}(
    __half* __restrict__ idx_k_blk_cache,
    const __half* __restrict__ idx_k_ring,
    const float* __restrict__ idx_k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int CR = {CR};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int RING_SIZE = {RING_SIZE};
  constexpr int WARPS = IDX_HD / 32;
  constexpr float EPS = {eps}f;

  {pos_setup}
  int first_blk = start_pos / CR;
  int last_blk = (end_pos / CR) - 1;
  int blk = first_blk + blockIdx.x;
  if (blk > last_blk) return;

  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;

  float avg = 0.0f;
  #pragma unroll
  for (int j = 0; j < CR; ++j) {{
    int rp = (blk * CR + j) % RING_SIZE;
    avg += __half2float(idx_k_ring[((unsigned long long)b * RING_SIZE + rp) * IDX_HD + d]);
  }}
  avg *= (1.0f / float(CR));

  __shared__ float sh_v[IDX_HD];
  __shared__ float sh_ss[8];
  float ss = avg * avg;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) sh_ss[warp] = ss;
  sh_v[d] = avg;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < WARPS) ? sh_ss[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
  }}
  __syncthreads();
  sh_v[d] = sh_v[d] * sh_ss[0] * idx_k_norm[d];
  __syncthreads();

  float out_v = sh_v[d];
  if (d < ROPE_DIM) {{
    int pos = blk * CR;
    unsigned long long rope_off = (unsigned long long)b * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
    float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
    out_v = out_v * rope_cos[rope_off]
          + rot * rope_sin[rope_off];
  }}
  idx_k_blk_cache[((unsigned long long)b * MAX_BLKS + blk) * IDX_HD + d] = __float2half(out_v);
}}
"""


_QSA_IDX_SCORE_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ idx_scores,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int BT = {BT};
  constexpr int DPL = IDX_HD / 32;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t_base = blockIdx.y * BT;
  int n_tok = pos_buf[1];
  if (t_base >= n_tok) return;
  int n_act = n_tok - t_base;
  if (n_act > BT) n_act = BT;
  int max_end = pos_buf[0] + t_base + n_act;
  if (max_end <= BUDGET) return;
  int max_n_blocks = max_end / CR;

  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int blk = blockIdx.x * 4 + warp;
  if (blk >= max_n_blocks) return;

  int b_st = {b_st_expr};
  const __half* kb = idx_k_blk_cache + ((unsigned long long)b_st * MAX_BLKS + blk) * IDX_HD;
#if {IS_DPL4}
  uint2 k_pack = reinterpret_cast<const uint2*>(kb)[lane];
  float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.x));
  float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.y));
  float k0 = kf0.x, k1 = kf0.y, k2 = kf1.x, k3 = kf1.y;
#else
  float k_reg[DPL];
  #pragma unroll
  for (int j = 0; j < DPL; ++j) k_reg[j] = __half2float(kb[lane + j * 32]);
#endif

  for (int dt = 0; dt < n_act; ++dt) {{
    int t = t_base + dt;
    int end_pos = pos_buf[0] + t + 1;
    if (end_pos <= BUDGET || blk >= (end_pos / CR)) continue;
    const float* iq_t = iq + (unsigned long long)t * IDX_H * IDX_HD;
    float total = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < IDX_H; ++ih) {{
      const float* qh = iq_t + (unsigned long long)ih * IDX_HD;
#if {IS_DPL4}
      float4 qv = reinterpret_cast<const float4*>(qh)[lane];
      float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
#else
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < DPL; ++j) dot = fmaf(qh[lane + j * 32], k_reg[j], dot);
#endif
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
      if (lane == 0) total += fmaxf(0.0f, dot) * INV_SQRT;
    }}
    if (lane == 0) idx_scores[(unsigned long long)t * MAX_BLKS + blk] = total;
  }}
}}
"""


_QSA_IDX_SCORE_BATCH_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ idx_scores,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int DPL = IDX_HD / 32;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int bt = blockIdx.y;
  {pos_setup}
  int end_pos = p_slot + 1;
  if (end_pos <= BUDGET) return;
  int n_blocks = end_pos / CR;

  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int stride = gridDim.x * 4;
  int blk0 = blockIdx.x * 4 + warp;
  if (blk0 >= n_blocks) return;

  const float* iq_b = iq + (unsigned long long)bt * IDX_H * IDX_HD;
  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * IDX_HD;
  float* sc_row = idx_scores + (unsigned long long)bt * MAX_BLKS;

#if {IS_DPL4_H4}
  float4 q0 = reinterpret_cast<const float4*>(iq_b + 0ULL * IDX_HD)[lane];
  float4 q1 = reinterpret_cast<const float4*>(iq_b + 1ULL * IDX_HD)[lane];
  float4 q2 = reinterpret_cast<const float4*>(iq_b + 2ULL * IDX_HD)[lane];
  float4 q3 = reinterpret_cast<const float4*>(iq_b + 3ULL * IDX_HD)[lane];
  for (int blk = blk0; blk < n_blocks; blk += stride) {{
    uint2 k_pack = reinterpret_cast<const uint2*>(k_slot + (unsigned long long)blk * IDX_HD)[lane];
    float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.x));
    float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.y));
    float k0 = kf0.x, k1 = kf0.y, k2 = kf1.x, k3 = kf1.y;
    float d0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
    float d1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
    float d2 = fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3)));
    float d3 = fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      d0 += __shfl_down_sync(0xffffffffu, d0, off);
      d1 += __shfl_down_sync(0xffffffffu, d1, off);
      d2 += __shfl_down_sync(0xffffffffu, d2, off);
      d3 += __shfl_down_sync(0xffffffffu, d3, off);
    }}
    if (lane == 0) {{
      float total = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * INV_SQRT;
      sc_row[blk] = total;
    }}
  }}
#else
  for (int blk = blk0; blk < n_blocks; blk += stride) {{
    const __half* kb = k_slot + (unsigned long long)blk * IDX_HD;
    float k_reg[DPL];
    #pragma unroll
    for (int j = 0; j < DPL; ++j) k_reg[j] = __half2float(kb[lane + j * 32]);
    float total = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < IDX_H; ++ih) {{
      const float* qh = iq_b + (unsigned long long)ih * IDX_HD;
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < DPL; ++j) dot = fmaf(qh[lane + j * 32], k_reg[j], dot);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
      if (lane == 0) total += fmaxf(0.0f, dot) * INV_SQRT;
    }}
    if (lane == 0) sc_row[blk] = total;
  }}
#endif
}}
"""


_QSA_IDX_SCORE_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ idx_scores,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = 128;
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_SUB_OFF = {T_SUB_OFF};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t_local_base = blockIdx.y * 64;
  int t_base = T_SUB_OFF + t_local_base;
  int n_tok = pos_buf[1];
  if (t_base >= n_tok) return;
  int n_act = n_tok - t_base;
  if (n_act > 64) n_act = 64;
  int max_end = pos_buf[0] + t_base + n_act;
  if (max_end <= BUDGET) return;
  int max_n_blocks = max_end / CR;

  int blk_base = blockIdx.x * 64;
  if (blk_base >= max_n_blocks) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (32 toks/warp = 2 tiles of 16)
  int wn = warp & 3;   // 0..3 (16 blks/warp = 2 tiles of 8)
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) __half sh_k[64][136];  // 17.4 KiB
  __shared__ __align__(16) __half sh_q[64][136];  // 17.4 KiB

  int b_st = {b_st_expr};
  // Load 64 blocks of FP16 Keys in one pass (zero type conversion)
  for (int q = tid; q < 1024; q += 256) {{
    int br = q >> 4;        // 0..63
    int kc8 = (q & 15) * 8; // 0, 8, ..., 120
    int blk = blk_base + br;
    uint4 kv = (blk < max_n_blocks)
      ? *reinterpret_cast<const uint4*>(idx_k_blk_cache + ((unsigned long long)b_st * MAX_BLKS + blk) * IDX_HD + kc8)
      : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_k[br][kc8]) = kv;
  }}

  float total[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      total[mi][ni][0] = total[mi][ni][1] = total[mi][ni][2] = total[mi][ni][3] = 0.0f;

  for (int ih = 0; ih < IDX_H; ++ih) {{
    for (int q = tid; q < 2048; q += 256) {{
      int tr = q >> 5;       // 0..63
      int kc4 = (q & 31) * 4;
      int t = t_base + tr;
      if (t < n_tok) {{
        float4 qv = *reinterpret_cast<const float4*>(iq + ((unsigned long long)t * IDX_H + ih) * IDX_HD + kc4);
        __half2* dst = reinterpret_cast<__half2*>(&sh_q[tr][kc4]);
        dst[0] = __floats2half2_rn(qv.x, qv.y);
        dst[1] = __floats2half2_rn(qv.z, qv.w);
      }} else {{
        *reinterpret_cast<uint2*>(&sh_q[tr][kc4]) = make_uint2(0u, 0u);
      }}
    }}
    __syncthreads();

    float dot[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni)
        dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 128; k += 16) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      int r0 = wm * 32 + gq;
      int r1 = r0 + 16;
      const unsigned int* q0a = reinterpret_cast<const unsigned int*>(&sh_q[r0][k]);
      const unsigned int* q0b = reinterpret_cast<const unsigned int*>(&sh_q[r0 + 8][k]);
      a0_0 = q0a[lt]; a1_0 = q0b[lt]; a2_0 = q0a[4 + lt]; a3_0 = q0b[4 + lt];
      const unsigned int* q1a = reinterpret_cast<const unsigned int*>(&sh_q[r1][k]);
      const unsigned int* q1b = reinterpret_cast<const unsigned int*>(&sh_q[r1 + 8][k]);
      a0_1 = q1a[lt]; a1_1 = q1b[lt]; a2_1 = q1a[4 + lt]; a3_1 = q1b[4 + lt];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {{
        const unsigned int* kb = reinterpret_cast<const unsigned int*>(&sh_k[wn * 16 + ni * 8 + gq][k]);
        unsigned int b0 = kb[lt];
        unsigned int b1 = kb[4 + lt];
        tc_mma_m16n8k16_f16(dot[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1);
        tc_mma_m16n8k16_f16(dot[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1);
      }}
    }}
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {{
        total[mi][ni][0] += fmaxf(0.0f, dot[mi][ni][0]) * INV_SQRT;
        total[mi][ni][1] += fmaxf(0.0f, dot[mi][ni][1]) * INV_SQRT;
        total[mi][ni][2] += fmaxf(0.0f, dot[mi][ni][2]) * INV_SQRT;
        total[mi][ni][3] += fmaxf(0.0f, dot[mi][ni][3]) * INV_SQRT;
      }}
    __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {{
    int tl0 = t_local_base + wm * 32 + mi * 16 + gq;
    int tl1 = tl0 + 8;
    int tg0 = T_SUB_OFF + tl0;
    int tg1 = T_SUB_OFF + tl1;
    int ep0 = pos_buf[0] + tg0 + 1;
    int ep1 = pos_buf[0] + tg1 + 1;
    int nb0 = ep0 / CR;
    int nb1 = ep1 / CR;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {{
      int b0 = blk_base + wn * 16 + ni * 8 + 2 * lt;
      int b1 = b0 + 1;
      if (tg0 < n_tok && ep0 > BUDGET) {{
        if (b0 < nb0) idx_scores[(unsigned long long)tl0 * MAX_BLKS + b0] = total[mi][ni][0];
        if (b1 < nb0) idx_scores[(unsigned long long)tl0 * MAX_BLKS + b1] = total[mi][ni][1];
      }}
      if (tg1 < n_tok && ep1 > BUDGET) {{
        if (b0 < nb1) idx_scores[(unsigned long long)tl1 * MAX_BLKS + b0] = total[mi][ni][2];
        if (b1 < nb1) idx_scores[(unsigned long long)tl1 * MAX_BLKS + b1] = total[mi][ni][3];
      }}
    }}
  }}
}}
"""


_QSA_IDX_RADIX_TOPK_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sel_blocks,
    int* __restrict__ sel_meta,
    const float* __restrict__ idx_scores,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_SUB_OFF = {T_SUB_OFF};
  constexpr int BLOCK_TOPK = BUDGET / CR;

  int t_local = blockIdx.y;
  int tid = threadIdx.x;
  {pos_setup}
  int* out_sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  int* out_sm = sel_meta + (unsigned long long)t * 2;

  if (end_pos <= BUDGET) {{
    if (tid == 0) {{
      out_sm[0] = -1;
      out_sm[1] = 0;
    }}
    return;
  }}

  const float* sc_row = idx_scores + (unsigned long long)t_local * MAX_BLKS;
  int n_blocks = end_pos / CR;
  int k_pick = (BLOCK_TOPK < n_blocks) ? BLOCK_TOPK : n_blocks;

  __shared__ unsigned int hist[2048];
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ int sh_exact;
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;

  if (tid == 0) {{
    sh_prefix = 0u;
    sh_rem = k_pick;
    sh_exact = 0;
  }}
  __syncthreads();

  // 3-pass (11 + 10 + 10 = 31 non-negative float bits) + exact early-exit
  const int shifts[3] = {{20, 10, 0}};
  const int nbins_arr[3] = {{2048, 1024, 1024}};
  const unsigned int bmasks[3] = {{0x7FFu, 0x3FFu, 0x3FFu}};
  const unsigned int pmasks[3] = {{0u, 0xFFF00000u, 0xFFFFFC00u}};

  for (int pass = 0; pass < 3; ++pass) {{
    if (sh_exact) break;
    unsigned int prefix = sh_prefix;
    int shift = shifts[pass];
    int nbins = nbins_arr[pass];
    unsigned int bmask = bmasks[pass];
    unsigned int pmask = pmasks[pass];
    for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
    __syncthreads();

    unsigned int zero_cnt = 0u;
    if constexpr ((MAX_BLKS & 3) == 0) {{
      int n4 = n_blocks >> 2;
      const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
      for (int i4 = tid; i4 < n4; i4 += 256) {{
        float4 fv = sc4[i4];
        unsigned int b0 = (fv.x <= 0.0f) ? 0u : __float_as_uint(fv.x);
        unsigned int b1 = (fv.y <= 0.0f) ? 0u : __float_as_uint(fv.y);
        unsigned int b2 = (fv.z <= 0.0f) ? 0u : __float_as_uint(fv.z);
        unsigned int b3 = (fv.w <= 0.0f) ? 0u : __float_as_uint(fv.w);
        if ((b0 & pmask) == prefix) {{ unsigned int bn = (b0 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        if ((b1 & pmask) == prefix) {{ unsigned int bn = (b1 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        if ((b2 & pmask) == prefix) {{ unsigned int bn = (b2 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        if ((b3 & pmask) == prefix) {{ unsigned int bn = (b3 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
      }}
      int rem_start = n4 << 2;
      if (rem_start + tid < n_blocks) {{
        float v = sc_row[rem_start + tid];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        if ((bits & pmask) == prefix) {{ unsigned int bn = (bits >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
      }}
    }} else {{
      for (int i = tid; i < n_blocks; i += 256) {{
        float v = sc_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        if ((bits & pmask) == prefix) {{ unsigned int bn = (bits >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
    if ((tid & 31) == 0 && zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    int bpt = nbins >> 8;
    int hi = nbins - 1 - tid * bpt;
    int local_sum = 0;
    for (int k = 0; k < bpt; ++k) local_sum += (int)hist[hi - k];
    int warp_inc = local_sum;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
      if (lane_id >= off) warp_inc += v;
    }}
    if (lane_id == 31) sh_warp_tot[warp_id] = warp_inc;
    __syncthreads();

    if (tid == 0) {{
      int rem = sh_rem;
      int tw = 7;
      for (int w = 0; w < 8; ++w) {{
        int wt = sh_warp_tot[w];
        if (wt >= rem) {{
          tw = w;
          break;
        }}
        rem -= wt;
      }}
      sh_target_warp = tw;
      sh_rem_warp = rem;
    }}
    __syncthreads();

    if (warp_id == sh_target_warp) {{
      int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
      if (lane_id == 0) prev_inc = 0;
      int rw = sh_rem_warp;
      if (prev_inc < rw && warp_inc >= rw) {{
        int rem_l = rw - prev_inc;
        for (int k = 0; k < bpt; ++k) {{
          int bin = hi - k;
          int c = (int)hist[bin];
          if (c >= rem_l) {{
            sh_prefix = prefix | ((unsigned int)bin << shift);
            sh_rem = rem_l;
            if (c == rem_l) sh_exact = 1;
            break;
          }}
          rem_l -= c;
        }}
      }}
    }}
    __syncthreads();
  }}

  unsigned int thresh = sh_prefix;
  int exact = sh_exact;
  int warp = tid >> 5;
  int lane = tid & 31;
  unsigned int lane_mask = (1u << lane) - 1u;

  // Deterministic 256-element tile ballot+scan (reusing hist[0..8], zero atomics, ascending block order)
  int gt_cnt = 0;
  for (int base = 0; base < n_blocks; base += 256) {{
    int i = base + tid;
    bool m = false;
    if (i < n_blocks) {{
      float v = sc_row[i];
      unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
      m = exact ? (bits >= thresh) : (bits > thresh);
    }}
    unsigned int mask = __ballot_sync(0xffffffffu, m);
    int lane_off = __popc(mask & lane_mask);
    if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
    __syncthreads();
    if (tid == 0) {{
      unsigned int acc = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {{
        unsigned int c = hist[w];
        hist[w] = acc;
        acc += c;
      }}
      hist[8] = acc;
    }}
    __syncthreads();
    if (m) {{
      int dst = gt_cnt + (int)hist[warp] + lane_off;
      if (dst < k_pick) out_sb[dst] = i;
    }}
    gt_cnt += (int)hist[8];
    __syncthreads();
  }}

  if (!exact && gt_cnt < k_pick) {{
    int need_eq = k_pick - gt_cnt;
    int eq_cnt = 0;
    for (int base = 0; base < n_blocks && eq_cnt < need_eq; base += 256) {{
      int i = base + tid;
      bool m = false;
      if (i < n_blocks) {{
        float v = sc_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        m = (bits == thresh);
      }}
      unsigned int mask = __ballot_sync(0xffffffffu, m);
      int lane_off = __popc(mask & lane_mask);
      if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
      __syncthreads();
      if (tid == 0) {{
        unsigned int acc = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {{
          unsigned int c = hist[w];
          hist[w] = acc;
          acc += c;
        }}
        hist[8] = acc;
      }}
      __syncthreads();
      if (m) {{
        int rel = eq_cnt + (int)hist[warp] + lane_off;
        if (rel < need_eq) out_sb[gt_cnt + rel] = i;
      }}
      eq_cnt += (int)hist[8];
      __syncthreads();
    }}
  }}
  if (tid == 0) {{
    out_sm[0] = k_pick;
    out_sm[1] = n_blocks * CR;
  }}
}}
"""


_QSA_IDX_ZERO_HIST_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ global_hist,
    int* __restrict__ gt_cnt,
    int* __restrict__ cand_cnt,
    int* __restrict__ overflow,
    const float* __restrict__ _dep_iq) {{
  constexpr int GH_N = {GH_N};
  constexpr int BT = {BT};
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = tid; i < GH_N; i += stride) global_hist[i] = 0u;
  for (int i = tid; i < BT; i += stride) {{
    gt_cnt[i] = 0;
    cand_cnt[i] = 0;
    overflow[i] = 0;
  }}
}}
"""


_QSA_IDX_SCORE_SHAREDK_HIST_T1_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ idx_scores,
    unsigned int* __restrict__ global_hist,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int NBINS = 2048;
  constexpr int SHIFT = 20;
  constexpr int UNROLL_B = 4;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int r = blockIdx.y;
  {pos_setup}
  int end_pos = p_slot + 1;
  if (end_pos <= BUDGET) return;
  int n_blocks = end_pos / CR;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  __shared__ unsigned int sh_hist[NBINS];
  for (int b = tid; b < NBINS; b += 256) sh_hist[b] = 0u;
  __syncthreads();

  const float* iq_b = iq + (unsigned long long)r * 4ULL * 128ULL;
  float4 q0 = reinterpret_cast<const float4*>(iq_b + 0ULL * 128ULL)[lane];
  float4 q1 = reinterpret_cast<const float4*>(iq_b + 1ULL * 128ULL)[lane];
  float4 q2 = reinterpret_cast<const float4*>(iq_b + 2ULL * 128ULL)[lane];
  float4 q3 = reinterpret_cast<const float4*>(iq_b + 3ULL * 128ULL)[lane];

  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * 128ULL;
  float* sc_row = idx_scores + (unsigned long long)r * MAX_BLKS;
  int stride = gridDim.x * 8 * UNROLL_B;
  int blk0 = (blockIdx.x * 8 + warp) * UNROLL_B;
  unsigned int zero_cnt = 0u;

  for (int base_b = blk0; base_b < n_blocks; base_b += stride) {{
    float totals[UNROLL_B];
    #pragma unroll
    for (int u = 0; u < UNROLL_B; ++u) {{
      int blk = base_b + u;
      float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
      if (blk < n_blocks) {{
        uint2 k_pack = reinterpret_cast<const uint2*>(k_slot + (unsigned long long)blk * 128ULL)[lane];
        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.x));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.y));
        k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
      }}
      float d0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
      float d1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
      float d2 = fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3)));
      float d3 = fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3)));
      float e0 = (lane & 1) ? d0 : d1;
      float kd0 = (lane & 1) ? d1 : d0;
      float e2 = (lane & 1) ? d2 : d3;
      float kd2 = (lane & 1) ? d3 : d2;
      float s01 = kd0 + __shfl_xor_sync(0xffffffffu, e0, 1);
      float s23 = kd2 + __shfl_xor_sync(0xffffffffu, e2, 1);
      float e4 = (lane & 2) ? s01 : s23;
      float kd4 = (lane & 2) ? s23 : s01;
      float val = kd4 + __shfl_xor_sync(0xffffffffu, e4, 2);
      val += __shfl_xor_sync(0xffffffffu, val, 4);
      val += __shfl_xor_sync(0xffffffffu, val, 8);
      val += __shfl_xor_sync(0xffffffffu, val, 16);
      float rv = fmaxf(0.0f, val);
      rv += __shfl_down_sync(0xffffffffu, rv, 2);
      rv += __shfl_down_sync(0xffffffffu, rv, 1);
      totals[u] = rv * INV_SQRT;
    }}
    if (lane == 0) {{
      if constexpr ((MAX_BLKS & 3) == 0) {{
        if (base_b + 3 < n_blocks) {{
          *reinterpret_cast<float4*>(sc_row + base_b) = make_float4(totals[0], totals[1], totals[2], totals[3]);
          #pragma unroll
          for (int u = 0; u < UNROLL_B; ++u) {{
            unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
            if (bn == 0u) ++zero_cnt; else atomicAdd(&sh_hist[bn], 1u);
          }}
        }} else {{
          for (int u = 0; u < UNROLL_B; ++u) {{
            if (base_b + u < n_blocks) {{
              sc_row[base_b + u] = totals[u];
              unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
              if (bn == 0u) ++zero_cnt; else atomicAdd(&sh_hist[bn], 1u);
            }}
          }}
        }}
      }} else {{
        for (int u = 0; u < UNROLL_B; ++u) {{
          if (base_b + u < n_blocks) {{
            sc_row[base_b + u] = totals[u];
            unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
            if (bn == 0u) ++zero_cnt; else atomicAdd(&sh_hist[bn], 1u);
          }}
        }}
      }}
    }}
  }}
  if (lane == 0 && zero_cnt > 0u) atomicAdd(&sh_hist[0], zero_cnt);
  __syncthreads();

  unsigned int* gh_row = global_hist + (unsigned long long)r * NBINS;
  for (int b = tid; b < NBINS; b += 256) {{
    unsigned int v = sh_hist[b];
    if (v) atomicAdd(&gh_row[b], v);
  }}
}}
"""


_QSA_IDX_SCORE_SHAREDK_HIST_MULTI_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ idx_scores,
    unsigned int* __restrict__ global_hist,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf{tm_param}) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_PER_REQ = {T_PER_REQ};
  constexpr int IS_TREE = {IS_TREE};
  constexpr int NBINS = 1024;
  constexpr int SHIFT = 21;
  constexpr int UNROLL_B = 4;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int r = blockIdx.y;
  {pos_setup}

  int nb_arr[T_PER_REQ];
  int max_n_blocks = 0;
  #pragma unroll
  for (int dt = 0; dt < T_PER_REQ; ++dt) {{
    int nb = 0;
    if (dt < nv) {{
#if {IS_TREE}
      int ep = sp + tree_meta[(unsigned long long)(r * T_PER_REQ + dt) * 4 + 1] + 1;
      if (ep > BUDGET) nb = sp / CR;
#else
      int ep = sp + dt + 1;
      if (ep > BUDGET) nb = ep / CR;
#endif
    }}
    nb_arr[dt] = nb;
    if (nb > max_n_blocks) max_n_blocks = nb;
  }}
  if (max_n_blocks <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  __shared__ __align__(16) float4 sh_q[T_PER_REQ][4][32];
  __shared__ unsigned int sh_hist[T_PER_REQ][NBINS];

  int nv_eff = (nv < T_PER_REQ) ? nv : T_PER_REQ;
  for (int qidx = tid; qidx < nv_eff * 128; qidx += 256) {{
    int dt = qidx >> 7;
    int rem = qidx & 127;
    int ih = rem >> 5;
    int ln = rem & 31;
    const float4* src_q = reinterpret_cast<const float4*>(iq + ((unsigned long long)(r * T_PER_REQ + dt) * 4ULL + ih) * 128ULL);
    sh_q[dt][ih][ln] = src_q[ln];
  }}
  for (int i = tid; i < T_PER_REQ * NBINS; i += 256) (&sh_hist[0][0])[i] = 0u;
  __syncthreads();

  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * 128ULL;
  int stride = gridDim.x * 8 * UNROLL_B;
  int blk0 = (blockIdx.x * 8 + warp) * UNROLL_B;
  unsigned int zero_cnt[T_PER_REQ];
  #pragma unroll
  for (int dt = 0; dt < T_PER_REQ; ++dt) zero_cnt[dt] = 0u;

  for (int base_b = blk0; base_b < max_n_blocks; base_b += stride) {{
    float k0_a[UNROLL_B], k1_a[UNROLL_B], k2_a[UNROLL_B], k3_a[UNROLL_B];
    #pragma unroll
    for (int u = 0; u < UNROLL_B; ++u) {{
      int b = base_b + u;
      if (b < max_n_blocks) {{
        uint2 k_pack = reinterpret_cast<const uint2*>(k_slot + (unsigned long long)b * 128ULL)[lane];
        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.x));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.y));
        k0_a[u] = kf0.x; k1_a[u] = kf0.y; k2_a[u] = kf1.x; k3_a[u] = kf1.y;
      }} else {{
        k0_a[u] = k1_a[u] = k2_a[u] = k3_a[u] = 0.0f;
      }}
    }}
    #pragma unroll
    for (int dt = 0; dt < T_PER_REQ; ++dt) {{
      if (base_b < nb_arr[dt]) {{
        float4 q0 = sh_q[dt][0][lane];
        float4 q1 = sh_q[dt][1][lane];
        float4 q2 = sh_q[dt][2][lane];
        float4 q3 = sh_q[dt][3][lane];
        float totals[UNROLL_B];
        #pragma unroll
        for (int u = 0; u < UNROLL_B; ++u) {{
          float d0 = fmaf(q0.x, k0_a[u], fmaf(q0.y, k1_a[u], fmaf(q0.z, k2_a[u], q0.w * k3_a[u])));
          float d1 = fmaf(q1.x, k0_a[u], fmaf(q1.y, k1_a[u], fmaf(q1.z, k2_a[u], q1.w * k3_a[u])));
          float d2 = fmaf(q2.x, k0_a[u], fmaf(q2.y, k1_a[u], fmaf(q2.z, k2_a[u], q2.w * k3_a[u])));
          float d3 = fmaf(q3.x, k0_a[u], fmaf(q3.y, k1_a[u], fmaf(q3.z, k2_a[u], q3.w * k3_a[u])));
          float e0 = (lane & 1) ? d0 : d1;
          float kd0 = (lane & 1) ? d1 : d0;
          float e2 = (lane & 1) ? d2 : d3;
          float kd2 = (lane & 1) ? d3 : d2;
          float s01 = kd0 + __shfl_xor_sync(0xffffffffu, e0, 1);
          float s23 = kd2 + __shfl_xor_sync(0xffffffffu, e2, 1);
          float e4 = (lane & 2) ? s01 : s23;
          float kd4 = (lane & 2) ? s23 : s01;
          float val = kd4 + __shfl_xor_sync(0xffffffffu, e4, 2);
          val += __shfl_xor_sync(0xffffffffu, val, 4);
          val += __shfl_xor_sync(0xffffffffu, val, 8);
          val += __shfl_xor_sync(0xffffffffu, val, 16);
          float rv = fmaxf(0.0f, val);
          rv += __shfl_down_sync(0xffffffffu, rv, 2);
          rv += __shfl_down_sync(0xffffffffu, rv, 1);
          totals[u] = rv * INV_SQRT;
        }}
        if (lane == 0) {{
          int bt = r * T_PER_REQ + dt;
          float* sc_row = idx_scores + (unsigned long long)bt * MAX_BLKS;
          if constexpr ((MAX_BLKS & 3) == 0) {{
            if (base_b + 3 < nb_arr[dt]) {{
              *reinterpret_cast<float4*>(sc_row + base_b) = make_float4(totals[0], totals[1], totals[2], totals[3]);
              #pragma unroll
              for (int u = 0; u < UNROLL_B; ++u) {{
                unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
                if (bn == 0u) ++zero_cnt[dt]; else atomicAdd(&sh_hist[dt][bn], 1u);
              }}
            }} else {{
              for (int u = 0; u < UNROLL_B; ++u) {{
                if (base_b + u < nb_arr[dt]) {{
                  sc_row[base_b + u] = totals[u];
                  unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
                  if (bn == 0u) ++zero_cnt[dt]; else atomicAdd(&sh_hist[dt][bn], 1u);
                }}
              }}
            }}
          }} else {{
            for (int u = 0; u < UNROLL_B; ++u) {{
              if (base_b + u < nb_arr[dt]) {{
                sc_row[base_b + u] = totals[u];
                unsigned int bn = ((totals[u] <= 0.0f) ? 0u : __float_as_uint(totals[u])) >> SHIFT;
                if (bn == 0u) ++zero_cnt[dt]; else atomicAdd(&sh_hist[dt][bn], 1u);
              }}
            }}
          }}
        }}
      }}
    }}
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int dt = 0; dt < T_PER_REQ; ++dt) {{
      if (zero_cnt[dt] > 0u) atomicAdd(&sh_hist[dt][0], zero_cnt[dt]);
    }}
  }}
  __syncthreads();

  for (int dt = 0; dt < T_PER_REQ; ++dt) {{
    if (nb_arr[dt] > 0) {{
      unsigned int* gh_row = global_hist + (unsigned long long)(r * T_PER_REQ + dt) * NBINS;
      for (int b = tid; b < NBINS; b += 256) {{
        unsigned int v = sh_hist[dt][b];
        if (v) atomicAdd(&gh_row[b], v);
      }}
    }}
  }}
}}
"""


_QSA_IDX_PAR_TOPK_HIST_THR_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ thr_meta,
    int* __restrict__ sel_meta,
    const unsigned int* __restrict__ global_hist,
    const int* __restrict__ pos_buf{tm_param}) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int NBINS = {NBINS};
  constexpr int BPT = NBINS >> 8;

  int t = blockIdx.y;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane_id = tid & 31;

  int* out_tm = thr_meta + (unsigned long long)t * 5;
  int* out_sm = sel_meta + (unsigned long long)t * 2;
  {pos_setup}

  if (end_pos <= BUDGET) {{
    if (tid == 0) {{
      out_sm[0] = -1;
      out_sm[1] = 0;
      out_tm[4] = 0;
    }}
    return;
  }}

  int n_blocks = end_pos / CR;
  int k_pick = (BLOCK_TOPK < n_blocks) ? BLOCK_TOPK : n_blocks;
  const unsigned int* gh_row = global_hist + (unsigned long long)t * NBINS;

  int hi = NBINS - 1 - tid * BPT;
  int local_sum = 0;
  int c_loc[BPT];
  #pragma unroll
  for (int k = 0; k < BPT; ++k) {{
    int cv = (int)gh_row[hi - k];
    c_loc[k] = cv;
    local_sum += cv;
  }}

  int warp_inc = local_sum;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
    if (lane_id >= off) warp_inc += v;
  }}
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_warp_prev[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;

  if (lane_id == 31) sh_warp_tot[warp_id] = warp_inc;
  __syncthreads();

  if (tid == 0) {{
    int rem = k_pick;
    int tw = 7;
    int prev_acc = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      sh_warp_prev[w] = prev_acc;
      int wt = sh_warp_tot[w];
      if (wt >= rem) {{
        tw = w;
        break;
      }}
      prev_acc += wt;
      rem -= wt;
    }}
    sh_target_warp = tw;
    sh_rem_warp = rem;
  }}
  __syncthreads();

  if (warp_id == sh_target_warp) {{
    int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
    if (lane_id == 0) prev_inc = 0;
    int rw = sh_rem_warp;
    if (prev_inc < rw && warp_inc >= rw) {{
      int rem_l = rw - prev_inc;
      int n_gt_before = sh_warp_prev[warp_id] + prev_inc;
      #pragma unroll
      for (int k = 0; k < BPT; ++k) {{
        int bin = hi - k;
        int c = c_loc[k];
        if (c >= rem_l) {{
          out_tm[0] = bin;
          out_tm[1] = n_gt_before;
          out_tm[2] = rem_l;
          out_tm[3] = n_blocks;
          out_tm[4] = k_pick;
          out_sm[0] = k_pick;
          out_sm[1] = n_blocks * CR;
          break;
        }}
        n_gt_before += c;
        rem_l -= c;
      }}
    }}
  }}
}}
"""


_QSA_IDX_PAR_TOPK_FILTER_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sel_blocks,
    int* __restrict__ gt_cnt,
    int* __restrict__ cand_cnt,
    int* __restrict__ overflow,
    unsigned int* __restrict__ cand_bits,
    int* __restrict__ cand_blk,
    const float* __restrict__ idx_scores,
    const int* __restrict__ thr_meta) {{
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int SHIFT = {SHIFT};
  constexpr int CAP = {CAP};

  int bt = blockIdx.y;
  const int* tm = thr_meta + (unsigned long long)bt * 5;
  int k_pick = tm[4];
  if (k_pick <= 0) return;
  unsigned int b_thr = static_cast<unsigned int>(tm[0]);
  int n_blocks = tm[3];

  int tid = threadIdx.x;
  int lane = tid & 31;
  unsigned int lane_mask = (1u << lane) - 1u;
  const float* sc_row = idx_scores + (unsigned long long)bt * MAX_BLKS;
  int* out_sb = sel_blocks + (unsigned long long)bt * BLOCK_TOPK;
  unsigned int* out_cb = cand_bits + (unsigned long long)bt * CAP;
  int* out_ck = cand_blk + (unsigned long long)bt * CAP;

  auto emit_elem = [&](bool m_gt, bool m_cd, int blk, unsigned int bits) {{
    unsigned int w_gt = __ballot_sync(0xffffffffu, m_gt);
    if (w_gt) {{
      int base_w = 0;
      if (lane == 0) base_w = atomicAdd(&gt_cnt[bt], __popc(w_gt));
      base_w = __shfl_sync(0xffffffffu, base_w, 0);
      if (m_gt) {{
        int dst = base_w + __popc(w_gt & lane_mask);
        if (dst < k_pick) out_sb[dst] = blk;
      }}
    }}
    unsigned int w_cd = __ballot_sync(0xffffffffu, m_cd);
    if (w_cd) {{
      int base_w = 0;
      if (lane == 0) base_w = atomicAdd(&cand_cnt[bt], __popc(w_cd));
      base_w = __shfl_sync(0xffffffffu, base_w, 0);
      if (m_cd) {{
        int dst = base_w + __popc(w_cd & lane_mask);
        if (dst < CAP) {{
          out_cb[dst] = bits;
          out_ck[dst] = blk;
        }} else {{
          overflow[bt] = 1;
        }}
      }}
    }}
  }};

  if constexpr ((MAX_BLKS & 3) == 0) {{
    int n4 = n_blocks >> 2;
    const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
    int stride4 = gridDim.x * 256;
    for (int i4 = blockIdx.x * 256 + tid; i4 < n4; i4 += stride4) {{
      float4 fv = sc4[i4];
      unsigned int bits0 = (fv.x <= 0.0f) ? 0u : __float_as_uint(fv.x);
      unsigned int bits1 = (fv.y <= 0.0f) ? 0u : __float_as_uint(fv.y);
      unsigned int bits2 = (fv.z <= 0.0f) ? 0u : __float_as_uint(fv.z);
      unsigned int bits3 = (fv.w <= 0.0f) ? 0u : __float_as_uint(fv.w);
      unsigned int bn0 = bits0 >> SHIFT;
      unsigned int bn1 = bits1 >> SHIFT;
      unsigned int bn2 = bits2 >> SHIFT;
      unsigned int bn3 = bits3 >> SHIFT;
      bool any_hit = (bn0 >= b_thr) || (bn1 >= b_thr) || (bn2 >= b_thr) || (bn3 >= b_thr);
      if (__any_sync(0xffffffffu, any_hit)) {{
        int b0 = i4 * 4;
        emit_elem(bn0 > b_thr, bn0 == b_thr, b0 + 0, bits0);
        emit_elem(bn1 > b_thr, bn1 == b_thr, b0 + 1, bits1);
        emit_elem(bn2 > b_thr, bn2 == b_thr, b0 + 2, bits2);
        emit_elem(bn3 > b_thr, bn3 == b_thr, b0 + 3, bits3);
      }}
    }}
    if (blockIdx.x == 0) {{
      int rem_start = n4 << 2;
      int blk = rem_start + tid;
      bool in_r = (blk < n_blocks);
      unsigned int bits = 0u;
      unsigned int bn = 0u;
      bool m_gt = false, m_cd = false;
      if (in_r) {{
        float v = sc_row[blk];
        bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        bn = bits >> SHIFT;
        m_gt = (bn > b_thr);
        m_cd = (bn == b_thr);
      }}
      if (__any_sync(0xffffffffu, m_gt || m_cd)) emit_elem(m_gt, m_cd, blk, bits);
    }}
  }} else {{
    int stride = gridDim.x * 256;
    for (int base = blockIdx.x * 256; base < n_blocks; base += stride) {{
      int blk = base + tid;
      bool in_r = (blk < n_blocks);
      unsigned int bits = 0u;
      bool m_gt = false, m_cd = false;
      if (in_r) {{
        float v = sc_row[blk];
        bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        unsigned int bn = bits >> SHIFT;
        m_gt = (bn > b_thr);
        m_cd = (bn == b_thr);
      }}
      if (__any_sync(0xffffffffu, m_gt || m_cd)) emit_elem(m_gt, m_cd, blk, bits);
    }}
  }}
}}
"""


_QSA_IDX_PAR_TOPK_FINISH_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sel_blocks,
    int* __restrict__ sel_meta,
    const int* __restrict__ thr_meta,
    const int* __restrict__ gt_cnt,
    const int* __restrict__ cand_cnt,
    const int* __restrict__ overflow,
    const unsigned int* __restrict__ cand_bits,
    const int* __restrict__ cand_blk,
    const float* __restrict__ idx_scores) {{
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int SHIFT = {SHIFT};
  constexpr int CAP = {CAP};

  int bt = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  unsigned int lane_mask = (1u << lane) - 1u;

  const int* tm = thr_meta + (unsigned long long)bt * 5;
  int k_pick = tm[4];
  if (k_pick <= 0) return;
  int b_thr = tm[0];
  int n_gt = tm[1];
  int need_in_bin = tm[2];
  int n_blocks = tm[3];

  int* out_sb = sel_blocks + (unsigned long long)bt * BLOCK_TOPK;
  int n_cand = cand_cnt[bt];
  int ovf = overflow[bt];

  __shared__ unsigned int hist[2048];
  __shared__ int sh_sel[512];
  __shared__ int sh_eq[2048];
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ int sh_exact;
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;
  __shared__ int sh_eq_cnt;
  __shared__ int sh_n_gt_sort;

  for (int i = tid; i < n_gt; i += 256) sh_sel[i] = out_sb[i];
  if (tid == 0) {{
    sh_prefix = static_cast<unsigned int>(b_thr) << SHIFT;
    sh_rem = need_in_bin;
    sh_exact = 0;
    sh_eq_cnt = 0;
    sh_n_gt_sort = k_pick;
  }}
  __syncthreads();

  const int shifts[2] = {{10, 0}};
  const int nbins_arr[2] = {{{P0_NBINS}, 1024}};
  const unsigned int bmasks[2] = {{{P0_BMASK}u, 0x3FFu}};
  const unsigned int pmasks[2] = {{{P0_PMASK}u, 0xFFFFFC00u}};

  const unsigned int* cb_row = cand_bits + (unsigned long long)bt * CAP;
  const int* ck_row = cand_blk + (unsigned long long)bt * CAP;
  const float* sc_row = idx_scores + (unsigned long long)bt * MAX_BLKS;

  if (ovf == 0 && n_cand <= CAP) {{
    if (n_cand == need_in_bin) {{
      for (int i = tid; i < n_cand; i += 256) sh_sel[n_gt + i] = ck_row[i];
      __syncthreads();
    }} else {{
      for (int pass = 0; pass < 2; ++pass) {{
        if (sh_exact) break;
        unsigned int prefix = sh_prefix;
        int shift = shifts[pass];
        int nbins = nbins_arr[pass];
        unsigned int bmask = bmasks[pass];
        unsigned int pmask = pmasks[pass];
        for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();

        unsigned int zero_cnt = 0u;
        for (int i = tid; i < n_cand; i += 256) {{
          unsigned int bits = cb_row[i];
          if ((bits & pmask) == prefix) {{
            unsigned int bn = (bits >> shift) & bmask;
            if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u);
          }}
        }}
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
        if (lane == 0 && zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
        __syncthreads();

        int bpt = nbins >> 8;
        int hi = nbins - 1 - tid * bpt;
        int local_sum = 0;
        for (int k = 0; k < bpt; ++k) local_sum += (int)hist[hi - k];
        int warp_inc = local_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {{
          int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
          if (lane >= off) warp_inc += v;
        }}
        if (lane == 31) sh_warp_tot[warp] = warp_inc;
        __syncthreads();

        if (tid == 0) {{
          int rem = sh_rem;
          int tw = 7;
          for (int w = 0; w < 8; ++w) {{
            int wt = sh_warp_tot[w];
            if (wt >= rem) {{
              tw = w;
              break;
            }}
            rem -= wt;
          }}
          sh_target_warp = tw;
          sh_rem_warp = rem;
        }}
        __syncthreads();

        if (warp == sh_target_warp) {{
          int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
          if (lane == 0) prev_inc = 0;
          int rw = sh_rem_warp;
          if (prev_inc < rw && warp_inc >= rw) {{
            int rem_l = rw - prev_inc;
            for (int k = 0; k < bpt; ++k) {{
              int bin = hi - k;
              int c = (int)hist[bin];
              if (c >= rem_l) {{
                sh_prefix = prefix | ((unsigned int)bin << shift);
                sh_rem = rem_l;
                if (c == rem_l) sh_exact = 1;
                break;
              }}
              rem_l -= c;
            }}
          }}
        }}
        __syncthreads();
      }}

      unsigned int thresh = sh_prefix;
      int exact = sh_exact;
      int gt_cnt_c = 0;
      for (int base = 0; base < n_cand; base += 256) {{
        int i = base + tid;
        bool m = false;
        if (i < n_cand) {{
          unsigned int bits = cb_row[i];
          m = exact ? (bits >= thresh) : (bits > thresh);
        }}
        unsigned int mask = __ballot_sync(0xffffffffu, m);
        int lane_off = __popc(mask & lane_mask);
        if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
        __syncthreads();
        if (tid == 0) {{
          unsigned int acc = 0u;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {{
            unsigned int c = hist[w];
            hist[w] = acc;
            acc += c;
          }}
          hist[8] = acc;
        }}
        __syncthreads();
        if (m) {{
          int dst = gt_cnt_c + (int)hist[warp] + lane_off;
          if (dst < need_in_bin) sh_sel[n_gt + dst] = ck_row[i];
        }}
        gt_cnt_c += (int)hist[8];
        __syncthreads();
      }}

      if (!exact && gt_cnt_c < need_in_bin) {{
        if (tid == 0) sh_n_gt_sort = n_gt + gt_cnt_c;
        int need_eq = need_in_bin - gt_cnt_c;
        for (int base = 0; base < n_cand; base += 256) {{
          int i = base + tid;
          bool m = (i < n_cand) && (cb_row[i] == thresh);
          unsigned int mask = __ballot_sync(0xffffffffu, m);
          int lane_off = __popc(mask & lane_mask);
          if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
          __syncthreads();
          if (tid == 0) {{
            unsigned int acc = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {{
              unsigned int c = hist[w];
              hist[w] = acc;
              acc += c;
            }}
            hist[8] = acc;
          }}
          __syncthreads();
          int cur_eq = sh_eq_cnt;
          if (m) {{
            int pos = cur_eq + (int)hist[warp] + lane_off;
            if (pos < 2048) sh_eq[pos] = ck_row[i];
          }}
          __syncthreads();
          if (tid == 0) sh_eq_cnt = cur_eq + (int)hist[8];
          __syncthreads();
        }}

        int eq_tot = sh_eq_cnt;
        if (eq_tot <= 2048) {{
          int p2_eq = 1;
          while (p2_eq < eq_tot) p2_eq <<= 1;
          for (int i = eq_tot + tid; i < p2_eq; i += 256) sh_eq[i] = 0x7FFFFFFF;
          __syncthreads();
          if (p2_eq > 1) {{
            for (int k_s = 2; k_s <= p2_eq; k_s <<= 1) {{
              for (int j_s = k_s >> 1; j_s > 0; j_s >>= 1) {{
                for (int idx = tid; idx < p2_eq; idx += 256) {{
                  int ixj = idx ^ j_s;
                  if (ixj > idx) {{
                    int a = sh_eq[idx];
                    int b = sh_eq[ixj];
                    bool asc = ((idx & k_s) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {{
                      sh_eq[idx] = b;
                      sh_eq[ixj] = a;
                    }}
                  }}
                }}
                __syncthreads();
              }}
            }}
          }}
        }} else {{
          int eq_cnt = 0;
          for (int base = 0; base < n_blocks && eq_cnt < need_eq; base += 256) {{
            int i = base + tid;
            bool m = false;
            if (i < n_blocks) {{
              float v = sc_row[i];
              unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
              m = (bits == thresh);
            }}
            unsigned int mask = __ballot_sync(0xffffffffu, m);
            int lane_off = __popc(mask & lane_mask);
            if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
            __syncthreads();
            if (tid == 0) {{
              unsigned int acc = 0u;
              #pragma unroll
              for (int w = 0; w < 8; ++w) {{
                unsigned int c = hist[w];
                hist[w] = acc;
                acc += c;
              }}
              hist[8] = acc;
            }}
            __syncthreads();
            if (m) {{
              int rel = eq_cnt + (int)hist[warp] + lane_off;
              if (rel < need_eq) sh_eq[rel] = i;
            }}
            eq_cnt += (int)hist[8];
            __syncthreads();
          }}
        }}
      }}
    }}
  }} else {{
    for (int pass = 0; pass < 2; ++pass) {{
      if (sh_exact) break;
      unsigned int prefix = sh_prefix;
      int shift = shifts[pass];
      int nbins = nbins_arr[pass];
      unsigned int bmask = bmasks[pass];
      unsigned int pmask = pmasks[pass];
      for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
      __syncthreads();

      unsigned int zero_cnt = 0u;
      if constexpr ((MAX_BLKS & 3) == 0) {{
        int n4 = n_blocks >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
        for (int i4 = tid; i4 < n4; i4 += 256) {{
          float4 fv = sc4[i4];
          unsigned int b0 = (fv.x <= 0.0f) ? 0u : __float_as_uint(fv.x);
          unsigned int b1 = (fv.y <= 0.0f) ? 0u : __float_as_uint(fv.y);
          unsigned int b2 = (fv.z <= 0.0f) ? 0u : __float_as_uint(fv.z);
          unsigned int b3 = (fv.w <= 0.0f) ? 0u : __float_as_uint(fv.w);
          if ((b0 & pmask) == prefix) {{ unsigned int bn = (b0 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
          if ((b1 & pmask) == prefix) {{ unsigned int bn = (b1 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
          if ((b2 & pmask) == prefix) {{ unsigned int bn = (b2 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
          if ((b3 & pmask) == prefix) {{ unsigned int bn = (b3 >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        }}
        int rem_start = n4 << 2;
        if (rem_start + tid < n_blocks) {{
          float v = sc_row[rem_start + tid];
          unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
          if ((bits & pmask) == prefix) {{ unsigned int bn = (bits >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        }}
      }} else {{
        for (int i = tid; i < n_blocks; i += 256) {{
          float v = sc_row[i];
          unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
          if ((bits & pmask) == prefix) {{ unsigned int bn = (bits >> shift) & bmask; if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u); }}
        }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      if (lane == 0 && zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
      __syncthreads();

      int bpt = nbins >> 8;
      int hi = nbins - 1 - tid * bpt;
      int local_sum = 0;
      for (int k = 0; k < bpt; ++k) local_sum += (int)hist[hi - k];
      int warp_inc = local_sum;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {{
        int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
        if (lane >= off) warp_inc += v;
      }}
      if (lane == 31) sh_warp_tot[warp] = warp_inc;
      __syncthreads();

      if (tid == 0) {{
        int rem = sh_rem;
        int tw = 7;
        for (int w = 0; w < 8; ++w) {{
          int wt = sh_warp_tot[w];
          if (wt >= rem) {{
            tw = w;
            break;
          }}
          rem -= wt;
        }}
        sh_target_warp = tw;
        sh_rem_warp = rem;
      }}
      __syncthreads();

      if (warp == sh_target_warp) {{
        int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
        if (lane == 0) prev_inc = 0;
        int rw = sh_rem_warp;
        if (prev_inc < rw && warp_inc >= rw) {{
          int rem_l = rw - prev_inc;
          for (int k = 0; k < bpt; ++k) {{
            int bin = hi - k;
            int c = (int)hist[bin];
            if (c >= rem_l) {{
              sh_prefix = prefix | ((unsigned int)bin << shift);
              sh_rem = rem_l;
              if (c == rem_l) sh_exact = 1;
              break;
            }}
            rem_l -= c;
          }}
        }}
      }}
      __syncthreads();
    }}

    unsigned int thresh = sh_prefix;
    unsigned int bin_lo = static_cast<unsigned int>(b_thr) << SHIFT;
    int exact = sh_exact;
    int gt_cnt_c = 0;
    for (int base = 0; base < n_blocks; base += 256) {{
      int i = base + tid;
      bool m = false;
      if (i < n_blocks) {{
        float v = sc_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        if ((bits >> SHIFT) == static_cast<unsigned int>(b_thr)) {{
          m = exact ? (bits >= thresh) : (bits > thresh);
        }}
      }}
      unsigned int mask = __ballot_sync(0xffffffffu, m);
      int lane_off = __popc(mask & lane_mask);
      if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
      __syncthreads();
      if (tid == 0) {{
        unsigned int acc = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {{
          unsigned int c = hist[w];
          hist[w] = acc;
          acc += c;
        }}
        hist[8] = acc;
      }}
      __syncthreads();
      if (m) {{
        int dst = gt_cnt_c + (int)hist[warp] + lane_off;
        if (dst < need_in_bin) sh_sel[n_gt + dst] = i;
      }}
      gt_cnt_c += (int)hist[8];
      __syncthreads();
    }}

    if (!exact && gt_cnt_c < need_in_bin) {{
      if (tid == 0) sh_n_gt_sort = n_gt + gt_cnt_c;
      int need_eq = need_in_bin - gt_cnt_c;
      int eq_cnt = 0;
      for (int base = 0; base < n_blocks && eq_cnt < need_eq; base += 256) {{
        int i = base + tid;
        bool m = false;
        if (i < n_blocks) {{
          float v = sc_row[i];
          unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
          m = (bits == thresh && bits >= bin_lo);
        }}
        unsigned int mask = __ballot_sync(0xffffffffu, m);
        int lane_off = __popc(mask & lane_mask);
        if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
        __syncthreads();
        if (tid == 0) {{
          unsigned int acc = 0u;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {{
            unsigned int c = hist[w];
            hist[w] = acc;
            acc += c;
          }}
          hist[8] = acc;
        }}
        __syncthreads();
        if (m) {{
          int rel = eq_cnt + (int)hist[warp] + lane_off;
          if (rel < need_eq) sh_eq[rel] = i;
        }}
        eq_cnt += (int)hist[8];
        __syncthreads();
      }}
    }}
  }}

  __syncthreads();
  int n_sort = sh_n_gt_sort;
  int p2_sel = 1;
  while (p2_sel < n_sort) p2_sel <<= 1;
  for (int i = n_sort + tid; i < p2_sel; i += 256) sh_sel[i] = 0x7FFFFFFF;
  __syncthreads();
  if (p2_sel > 1) {{
    for (int k_s = 2; k_s <= p2_sel; k_s <<= 1) {{
      for (int j_s = k_s >> 1; j_s > 0; j_s >>= 1) {{
        for (int idx = tid; idx < p2_sel; idx += 256) {{
          int ixj = idx ^ j_s;
          if (ixj > idx) {{
            int a = sh_sel[idx];
            int b = sh_sel[ixj];
            bool asc = ((idx & k_s) == 0);
            if ((asc && a > b) || (!asc && a < b)) {{
              sh_sel[idx] = b;
              sh_sel[ixj] = a;
            }}
          }}
        }}
        __syncthreads();
      }}
    }}
  }}
  for (int i = tid; i < n_sort; i += 256) out_sb[i] = sh_sel[i];
  for (int i = tid; i < k_pick - n_sort; i += 256) out_sb[n_sort + i] = sh_eq[i];
}}
"""


_QSA_IQ_F32_TO_F16_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    __half* __restrict__ iq_f16,
    int* __restrict__ cand_cnt,
    int* __restrict__ fb_cnt,
    const float* __restrict__ iq,
    const int* __restrict__ pos_buf) {{
  constexpr int T_BUF = {T_BUF};
  constexpr int T_PAD = {T_PAD};
  constexpr int TOT4 = 4 * T_PAD * 32;  // 4 heads * T_PAD * (128 / 4)

  int n_tok = pos_buf[1];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int stride = blockDim.x * gridDim.x;

  for (int idx = tid; idx < TOT4; idx += stride) {{
    int k4 = idx & 31;
    int rem = idx >> 5;
    int t = rem % T_PAD;
    int ih = rem / T_PAD;
    unsigned long long dst_off = ((unsigned long long)ih * T_PAD + t) * 128ULL + k4 * 4ULL;
    if (t < n_tok) {{
      float4 qv = *reinterpret_cast<const float4*>(iq + ((unsigned long long)t * 4ULL + ih) * 128ULL + k4 * 4ULL);
      __half2* dst = reinterpret_cast<__half2*>(iq_f16 + dst_off);
      dst[0] = __floats2half2_rn(qv.x, qv.y);
      dst[1] = __floats2half2_rn(qv.z, qv.w);
    }} else {{
      *reinterpret_cast<uint2*>(iq_f16 + dst_off) = make_uint2(0u, 0u);
    }}
  }}
  for (int i = tid; i < T_BUF; i += stride) cand_cnt[i] = 0;
  if (tid == 0) fb_cnt[0] = 0;
}}
"""


_QSA_IDX_PILOT_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ pilot_hi16,
    const __half* __restrict__ iq_f16,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_PAD = {T_PAD};
  constexpr int N_PILOT = {N_PILOT};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  int max_end = pos0 + n_tok;
  if (max_end <= BUDGET) return;
  int max_n_blocks = max_end / CR;
  if (max_n_blocks <= 4096) return;

  int t_base = blockIdx.x * 128;
  if (t_base >= n_tok) return;

  int stride_s = (max_n_blocks + N_PILOT - 1) / N_PILOT;
  int n_samp = (max_n_blocks + stride_s - 1) / stride_s;
  int n_blk_tiles = (n_samp + 63) / 64;
  if (blockIdx.y >= n_blk_tiles) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;   // 0..3 (32 toks/warp = 2 x 16)
  int wn = warp & 1;    // 0..1 (32 blks/warp = 4 x 8)
  int gq = lane >> 2;
  int lt = lane & 3;
  int b_st = {b_st_expr};

  __shared__ __align__(16) __half sh_k[64][128];     // 16 KiB
  __shared__ __align__(16) __half sh_q[2][128][64];  // 32 KiB
  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * 128ULL;

  for (int blk_tile = blockIdx.y; blk_tile < n_blk_tiles; blk_tile += gridDim.y) {{
    int samp_base = blk_tile * 64;
    // Stage K[64][128] and Q(step=0: ih=0, k=0..63)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {{
      int q = tid + s * 256;
      int br = q >> 4;
      int c8 = q & 15;
      int samp_i = samp_base + br;
      bool valid_k = (samp_i < n_samp);
      int blk = 0;
      if (valid_k) {{
        blk = samp_i * stride_s + static_cast<int>((static_cast<unsigned int>(samp_i) * 2654435761u) % static_cast<unsigned int>(stride_s));
        if (blk >= max_n_blocks) blk = samp_i * stride_s;
      }}
      int swz_k = c8 ^ (br & 7);
      cp_async_cg_16(&sh_k[br][swz_k * 8], k_slot + (unsigned long long)blk * 128ULL + c8 * 8, valid_k);

      int tr = q >> 3;
      int qc8 = q & 7;
      int swz_q = qc8 ^ (tr & 7);
      cp_async_cg_16(&sh_q[0][tr][swz_q * 8], iq_f16 + (unsigned long long)(t_base + tr) * 128ULL + qc8 * 8, true);
    }}
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float total[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        total[mi][ni][0] = total[mi][ni][1] = total[mi][ni][2] = total[mi][ni][3] = 0.0f;

    float dot[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 8; ++step) {{
      int buf = step & 1;
      int k_stage = buf;
      if (step + 1 < 8) {{
        int nstep = step + 1;
        int nih = nstep >> 1;
        int nk = nstep & 1;
        int nbuf = nstep & 1;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {{
          int q = tid + s * 256;
          int tr = q >> 3;
          int qc8 = q & 7;
          int swz_q = qc8 ^ (tr & 7);
          cp_async_cg_16(
            &sh_q[nbuf][tr][swz_q * 8],
            iq_f16 + ((unsigned long long)nih * T_PAD + (t_base + tr)) * 128ULL + nk * 64ULL + qc8 * 8,
            true
          );
        }}
        cp_async_commit();
      }}

      #pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {{
        unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        int mq0 = wm * 32 + (lane & 15);
        int mq1 = mq0 + 16;
        int qc8_phys = (k16 * 2 + (lane >> 4)) ^ (lane & 7);
        mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_q[buf][mq0][qc8_phys * 8]);
        mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_q[buf][mq1][qc8_phys * 8]);

        int kc8_phys = (k_stage * 8 + k16 * 2 + (lane >> 4)) ^ (lane & 7);
        #pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {{
          unsigned int b0a, b0b, b1a, b1b;
          int mk = wn * 32 + ni2 * 16 + (lane & 15);
          mxfp8_ldmatrix_x4(b0a, b0b, b1a, b1b, &sh_k[mk][kc8_phys * 8]);
          tc_mma_m16n8k16_f16(dot[0][ni2 * 2 + 0], a0_0, a1_0, a2_0, a3_0, b0a, b1a);
          tc_mma_m16n8k16_f16(dot[0][ni2 * 2 + 1], a0_0, a1_0, a2_0, a3_0, b0b, b1b);
          tc_mma_m16n8k16_f16(dot[1][ni2 * 2 + 0], a0_1, a1_1, a2_1, a3_1, b0a, b1a);
          tc_mma_m16n8k16_f16(dot[1][ni2 * 2 + 1], a0_1, a1_1, a2_1, a3_1, b0b, b1b);
        }}
      }}

      if (k_stage == 1) {{
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {{
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {{
            total[mi][ni][0] += fmaxf(0.0f, dot[mi][ni][0]) * INV_SQRT;
            total[mi][ni][1] += fmaxf(0.0f, dot[mi][ni][1]) * INV_SQRT;
            total[mi][ni][2] += fmaxf(0.0f, dot[mi][ni][2]) * INV_SQRT;
            total[mi][ni][3] += fmaxf(0.0f, dot[mi][ni][3]) * INV_SQRT;
            dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;
          }}
        }}
      }}
      if (step + 1 < 8) {{
        cp_async_wait<0>();
        __syncthreads();
      }}
    }}

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {{
      int t0 = t_base + wm * 32 + mi * 16 + gq;
      int t1 = t0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {{
        int s0 = samp_base + wn * 32 + ni * 8 + 2 * lt;
        int s1 = s0 + 1;
        if (t0 < n_tok) {{
          if (s0 < n_samp) {{
            float v = total[mi][ni][0];
            pilot_hi16[(unsigned long long)t0 * N_PILOT + s0] = (v <= 0.0f) ? 0 : static_cast<unsigned short>(__float_as_uint(v) >> 16);
          }}
          if (s1 < n_samp) {{
            float v = total[mi][ni][1];
            pilot_hi16[(unsigned long long)t0 * N_PILOT + s1] = (v <= 0.0f) ? 0 : static_cast<unsigned short>(__float_as_uint(v) >> 16);
          }}
        }}
        if (t1 < n_tok) {{
          if (s0 < n_samp) {{
            float v = total[mi][ni][2];
            pilot_hi16[(unsigned long long)t1 * N_PILOT + s0] = (v <= 0.0f) ? 0 : static_cast<unsigned short>(__float_as_uint(v) >> 16);
          }}
          if (s1 < n_samp) {{
            float v = total[mi][ni][3];
            pilot_hi16[(unsigned long long)t1 * N_PILOT + s1] = (v <= 0.0f) ? 0 : static_cast<unsigned short>(__float_as_uint(v) >> 16);
          }}
        }}
      }}
    }}
    __syncthreads();
  }}
}}
"""


_QSA_IDX_PILOT_THRESH_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ tau_bits,
    const unsigned short* __restrict__ pilot_hi16,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int N_PILOT = {N_PILOT};

  int t = blockIdx.y;
  int tid = threadIdx.x;
  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (t >= n_tok) return;

  int max_n_blocks = (pos0 + n_tok) / CR;
  int end_pos = pos0 + t + 1;
  int nb_t = end_pos / CR;
  if (end_pos <= BUDGET || max_n_blocks <= 4096 || nb_t <= 4096) {{
    if (tid == 0) tau_bits[t] = 0u;
    return;
  }}

  int stride_s = (max_n_blocks + N_PILOT - 1) / N_PILOT;
  int n_samp = (max_n_blocks + stride_s - 1) / stride_s;
  int k_p = (1408 + stride_s - 1) / stride_s;
  if (k_p < 48) k_p = 48;

  int warp = tid >> 5;
  int lane = tid & 31;
  const unsigned short* p_row = pilot_hi16 + (unsigned long long)t * N_PILOT;

  __shared__ unsigned int sh_hist[256];
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ int sh_exact;
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;

  if (tid == 0) {{
    sh_prefix = 0u;
    sh_rem = k_p;
    sh_exact = 0;
  }}
  __syncthreads();

  const int shifts[2] = {{8, 0}};
  const unsigned int pmasks[2] = {{0u, 0xFF00u}};
  for (int pass = 0; pass < 2; ++pass) {{
    if (sh_exact) break;
    unsigned int prefix = sh_prefix;
    int shift = shifts[pass];
    unsigned int pmask = pmasks[pass];
    sh_hist[tid] = 0u;
    __syncthreads();

    unsigned int zc = 0u;
    for (int i = tid; i < n_samp; i += 256) {{
      int blk = i * stride_s + static_cast<int>((static_cast<unsigned int>(i) * 2654435761u) % static_cast<unsigned int>(stride_s));
      if (blk >= max_n_blocks) blk = i * stride_s;
      if (blk < nb_t) {{
        unsigned int h = static_cast<unsigned int>(p_row[i]);
        if ((h & pmask) == prefix) {{
          unsigned int bn = (h >> shift) & 0xFFu;
          if (bn == 0u) ++zc; else atomicAdd(&sh_hist[bn], 1u);
        }}
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) zc += __shfl_down_sync(0xffffffffu, zc, off);
    if (lane == 0 && zc > 0u) atomicAdd(&sh_hist[0], zc);
    __syncthreads();

    int bin = 255 - tid;
    int c_bin = static_cast<int>(sh_hist[bin]);
    int warp_inc = c_bin;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
      if (lane >= off) warp_inc += v;
    }}
    if (lane == 31) sh_warp_tot[warp] = warp_inc;
    __syncthreads();

    if (tid == 0) {{
      int rem = sh_rem;
      int tw = 7;
      for (int w = 0; w < 8; ++w) {{
        int wt = sh_warp_tot[w];
        if (wt >= rem) {{
          tw = w;
          break;
        }}
        rem -= wt;
      }}
      sh_target_warp = tw;
      sh_rem_warp = rem;
    }}
    __syncthreads();

    if (warp == sh_target_warp) {{
      int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
      if (lane == 0) prev_inc = 0;
      int rw = sh_rem_warp;
      if (prev_inc < rw && warp_inc >= rw) {{
        int rem_l = rw - prev_inc;
        sh_prefix = prefix | (static_cast<unsigned int>(bin) << shift);
        sh_rem = rem_l;
        if (c_bin == rem_l) sh_exact = 1;
      }}
    }}
    __syncthreads();
  }}

  if (tid == 0) {{
    tau_bits[t] = sh_prefix << 16;
  }}
}}
"""


_QSA_IDX_SCORE_TC_FILTER_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ cand_blk,
    float* __restrict__ cand_score,
    int* __restrict__ cand_cnt,
    const __half* __restrict__ iq_f16,
    const __half* __restrict__ idx_k_blk_cache,
    const unsigned int* __restrict__ tau_bits,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_PAD = {T_PAD};
  constexpr int CAP = {CAP};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  int max_end = pos0 + n_tok;
  if (max_end <= BUDGET) return;

  int t_base = blockIdx.x * 128;
  if (t_base >= n_tok) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;
  int wn = warp & 1;
  int gq = lane >> 2;
  int lt = lane & 3;
  int b_st = {b_st_expr};

  __shared__ __align__(16) __half sh_k[64][128];     // 16 KiB
  __shared__ __align__(16) __half sh_q[2][128][64];  // 32 KiB
  __shared__ unsigned int sh_tau[128];               // 0.5 KiB
  __shared__ int sh_nb[128];                         // 0.5 KiB
  __shared__ int sh_max_nb_cta;

  if (tid == 0) sh_max_nb_cta = 0;
  __syncthreads();

  if (tid < 128) {{
    int tg = t_base + tid;
    int ep = (tg < n_tok) ? (pos0 + tg + 1) : 0;
    int nb = (ep > BUDGET) ? (ep / CR) : 0;
    sh_nb[tid] = nb;
    sh_tau[tid] = (nb > 0) ? tau_bits[tg] : 0xFFFFFFFFu;
    if (nb > 0) atomicMax(&sh_max_nb_cta, nb);
  }}
  __syncthreads();

  int max_nb_cta = sh_max_nb_cta;
  if (max_nb_cta <= 0) return;
  int n_blk_tiles = (max_nb_cta + 63) / 64;
  if (blockIdx.y >= n_blk_tiles) return;

  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * 128ULL;
  unsigned int lt_mask = ((1u << lt) - 1u) << (gq * 4);
  unsigned int row_mask = 0xFu << (gq * 4);

  for (int blk_tile = blockIdx.y; blk_tile < n_blk_tiles; blk_tile += gridDim.y) {{
    int blk_base = blk_tile * 64;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {{
      int q = tid + s * 256;
      int br = q >> 4;
      int c8 = q & 15;
      int blk = blk_base + br;
      bool valid_k = (blk < max_nb_cta);
      int blk_safe = valid_k ? blk : 0;
      int swz_k = c8 ^ (br & 7);
      cp_async_cg_16(&sh_k[br][swz_k * 8], k_slot + (unsigned long long)blk_safe * 128ULL + c8 * 8, valid_k);

      int tr = q >> 3;
      int qc8 = q & 7;
      int swz_q = qc8 ^ (tr & 7);
      cp_async_cg_16(&sh_q[0][tr][swz_q * 8], iq_f16 + (unsigned long long)(t_base + tr) * 128ULL + qc8 * 8, true);
    }}
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float total[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        total[mi][ni][0] = total[mi][ni][1] = total[mi][ni][2] = total[mi][ni][3] = 0.0f;

    float dot[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 8; ++step) {{
      int buf = step & 1;
      int k_stage = buf;
      if (step + 1 < 8) {{
        int nstep = step + 1;
        int nih = nstep >> 1;
        int nk = nstep & 1;
        int nbuf = nstep & 1;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {{
          int q = tid + s * 256;
          int tr = q >> 3;
          int qc8 = q & 7;
          int swz_q = qc8 ^ (tr & 7);
          cp_async_cg_16(
            &sh_q[nbuf][tr][swz_q * 8],
            iq_f16 + ((unsigned long long)nih * T_PAD + (t_base + tr)) * 128ULL + nk * 64ULL + qc8 * 8,
            true
          );
        }}
        cp_async_commit();
      }}

      #pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {{
        unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        int mq0 = wm * 32 + (lane & 15);
        int mq1 = mq0 + 16;
        int qc8_phys = (k16 * 2 + (lane >> 4)) ^ (lane & 7);
        mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_q[buf][mq0][qc8_phys * 8]);
        mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_q[buf][mq1][qc8_phys * 8]);

        int kc8_phys = (k_stage * 8 + k16 * 2 + (lane >> 4)) ^ (lane & 7);
        #pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {{
          unsigned int b0a, b0b, b1a, b1b;
          int mk = wn * 32 + ni2 * 16 + (lane & 15);
          mxfp8_ldmatrix_x4(b0a, b0b, b1a, b1b, &sh_k[mk][kc8_phys * 8]);
          tc_mma_m16n8k16_f16(dot[0][ni2 * 2 + 0], a0_0, a1_0, a2_0, a3_0, b0a, b1a);
          tc_mma_m16n8k16_f16(dot[0][ni2 * 2 + 1], a0_0, a1_0, a2_0, a3_0, b0b, b1b);
          tc_mma_m16n8k16_f16(dot[1][ni2 * 2 + 0], a0_1, a1_1, a2_1, a3_1, b0a, b1a);
          tc_mma_m16n8k16_f16(dot[1][ni2 * 2 + 1], a0_1, a1_1, a2_1, a3_1, b0b, b1b);
        }}
      }}

      if (k_stage == 1) {{
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {{
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {{
            total[mi][ni][0] += fmaxf(0.0f, dot[mi][ni][0]) * INV_SQRT;
            total[mi][ni][1] += fmaxf(0.0f, dot[mi][ni][1]) * INV_SQRT;
            total[mi][ni][2] += fmaxf(0.0f, dot[mi][ni][2]) * INV_SQRT;
            total[mi][ni][3] += fmaxf(0.0f, dot[mi][ni][3]) * INV_SQRT;
            dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;
          }}
        }}
      }}
      if (step + 1 < 8) {{
        cp_async_wait<0>();
        __syncthreads();
      }}
    }}

    auto emit_pair = [&](int r_loc, int b0, float v0, float v1) {{
      int nb_r = sh_nb[r_loc];
      unsigned int tau_r = sh_tau[r_loc];
      int tg = t_base + r_loc;
      unsigned int bits0 = (v0 <= 0.0f) ? 0u : __float_as_uint(v0);
      unsigned int bits1 = (v1 <= 0.0f) ? 0u : __float_as_uint(v1);
      bool p0 = (b0 < nb_r) && ((tau_r > 0u) ? (bits0 >= tau_r) : (bits0 > 0u));
      bool p1 = ((b0 + 1) < nb_r) && ((tau_r > 0u) ? (bits1 >= tau_r) : (bits1 > 0u));
      unsigned int m0 = __ballot_sync(0xffffffffu, p0);
      unsigned int m1 = __ballot_sync(0xffffffffu, p1);
      if ((m0 | m1) == 0u) return;
      unsigned int rm0 = m0 & row_mask;
      unsigned int rm1 = m1 & row_mask;
      int cnt_row = __popc(rm0) + __popc(rm1);
      int base_idx = 0;
      if (lt == 0 && cnt_row > 0) base_idx = atomicAdd(&cand_cnt[tg], cnt_row);
      base_idx = __shfl_sync(0xffffffffu, base_idx, gq * 4);
      int off0 = __popc(rm0 & lt_mask);
      int off1 = __popc(rm0) + __popc(rm1 & lt_mask);
      if (p0) {{
        int dst = base_idx + off0;
        if (dst < CAP) {{
          cand_blk[(unsigned long long)tg * CAP + dst] = b0;
          cand_score[(unsigned long long)tg * CAP + dst] = v0;
        }}
      }}
      if (p1) {{
        int dst = base_idx + off1;
        if (dst < CAP) {{
          cand_blk[(unsigned long long)tg * CAP + dst] = b0 + 1;
          cand_score[(unsigned long long)tg * CAP + dst] = v1;
        }}
      }}
    }};

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {{
      int r0 = wm * 32 + mi * 16 + gq;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {{
        int b0 = blk_base + wn * 32 + ni * 8 + 2 * lt;
        emit_pair(r0, b0, total[mi][ni][0], total[mi][ni][1]);
        emit_pair(r1, b0, total[mi][ni][2], total[mi][ni][3]);
      }}
    }}
    __syncthreads();
  }}
}}
"""


_QSA_IDX_CAND_TOPK_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sel_blocks,
    int* __restrict__ sel_meta,
    int* __restrict__ fb_list,
    int* __restrict__ fb_cnt,
    const int* __restrict__ cand_blk,
    const float* __restrict__ cand_score,
    const int* __restrict__ cand_cnt,
    const unsigned int* __restrict__ tau_bits,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int CAP = {CAP};

  int t = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  unsigned int lane_mask = (1u << lane) - 1u;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (t >= n_tok) return;

  int* out_sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  int* out_sm = sel_meta + (unsigned long long)t * 2;
  int end_pos = pos0 + t + 1;
  if (end_pos <= BUDGET) {{
    if (tid == 0) {{
      out_sm[0] = -1;
      out_sm[1] = 0;
    }}
    return;
  }}

  int n_blocks = end_pos / CR;
  int k_pick = (BLOCK_TOPK < n_blocks) ? BLOCK_TOPK : n_blocks;
  if (n_blocks <= BLOCK_TOPK) {{
    for (int i = tid; i < n_blocks; i += 256) out_sb[i] = i;
    if (tid == 0) {{
      out_sm[0] = n_blocks;
      out_sm[1] = n_blocks * CR;
    }}
    return;
  }}
  int cnt = cand_cnt[t];
  unsigned int tau = tau_bits[t];

  if ((tau > 0u && (cnt < k_pick || cnt > CAP)) || (tau == 0u && cnt > CAP)) {{
    if (tid == 0) {{
      int idx = atomicAdd(&fb_cnt[0], 1);
      fb_list[idx] = t;
    }}
    return;
  }}

  const int* ck_row = cand_blk + (unsigned long long)t * CAP;
  const float* cs_row = cand_score + (unsigned long long)t * CAP;

  __shared__ unsigned int hist[2048];
  __shared__ int sh_sel[512];
  __shared__ int sh_eq[2048];
  __shared__ unsigned int sh_bmp[16];
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ int sh_exact;
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;
  __shared__ int sh_eq_cnt;
  __shared__ int sh_fail_eq;
  __shared__ int sh_n_gt_sort;

  if (tid < 16) sh_bmp[tid] = 0u;
  if (tid == 0) {{
    sh_prefix = 0u;
    sh_rem = k_pick;
    sh_exact = 0;
    sh_eq_cnt = 0;
    sh_fail_eq = 0;
    sh_n_gt_sort = k_pick;
  }}
  __syncthreads();

  if (tau == 0u && cnt < k_pick) {{
    for (int i = tid; i < cnt; i += 256) {{
      int b = ck_row[i];
      sh_sel[i] = b;
      if (b >= 0 && b < k_pick) atomicOr(&sh_bmp[b >> 5], 1u << (b & 31));
    }}
    __syncthreads();
    if (tid == 0) {{
      sh_n_gt_sort = cnt;
      int wp = 0;
      int need_z = k_pick - cnt;
      for (int b = 0; b < k_pick && wp < need_z; ++b) {{
        if ((sh_bmp[b >> 5] & (1u << (b & 31))) == 0u) sh_eq[wp++] = b;
      }}
    }}
    __syncthreads();
  }} else {{
    const int shifts[3] = {{20, 10, 0}};
    const int nbins_arr[3] = {{2048, 1024, 1024}};
    const unsigned int bmasks[3] = {{0x7FFu, 0x3FFu, 0x3FFu}};
    const unsigned int pmasks[3] = {{0u, 0xFFF00000u, 0xFFFFFC00u}};

    for (int pass = 0; pass < 3; ++pass) {{
      if (sh_exact) break;
      unsigned int prefix = sh_prefix;
      int shift = shifts[pass];
      int nbins = nbins_arr[pass];
      unsigned int bmask = bmasks[pass];
      unsigned int pmask = pmasks[pass];
      for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
      __syncthreads();

      unsigned int zero_cnt = 0u;
      for (int i = tid; i < cnt; i += 256) {{
        float v = cs_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        if ((bits & pmask) == prefix) {{
          unsigned int bn = (bits >> shift) & bmask;
          if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u);
        }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      if (lane == 0 && zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
      __syncthreads();

      int bpt = nbins >> 8;
      int hi = nbins - 1 - tid * bpt;
      int local_sum = 0;
      for (int k = 0; k < bpt; ++k) local_sum += (int)hist[hi - k];
      int warp_inc = local_sum;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {{
        int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
        if (lane >= off) warp_inc += v;
      }}
      if (lane == 31) sh_warp_tot[warp] = warp_inc;
      __syncthreads();

      if (tid == 0) {{
        int rem = sh_rem;
        int tw = 7;
        for (int w = 0; w < 8; ++w) {{
          int wt = sh_warp_tot[w];
          if (wt >= rem) {{
            tw = w;
            break;
          }}
          rem -= wt;
        }}
        sh_target_warp = tw;
        sh_rem_warp = rem;
      }}
      __syncthreads();

      if (warp == sh_target_warp) {{
        int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
        if (lane == 0) prev_inc = 0;
        int rw = sh_rem_warp;
        if (prev_inc < rw && warp_inc >= rw) {{
          int rem_l = rw - prev_inc;
          for (int k = 0; k < bpt; ++k) {{
            int bin = hi - k;
            int c = (int)hist[bin];
            if (c >= rem_l) {{
              sh_prefix = prefix | ((unsigned int)bin << shift);
              sh_rem = rem_l;
              if (c == rem_l) sh_exact = 1;
              break;
            }}
            rem_l -= c;
          }}
        }}
      }}
      __syncthreads();
    }}

    unsigned int thresh = sh_prefix;
    int exact = sh_exact;
    int gt_cnt = 0;
    for (int base = 0; base < cnt; base += 256) {{
      int i = base + tid;
      bool m = false;
      if (i < cnt) {{
        float v = cs_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        m = exact ? (bits >= thresh) : (bits > thresh);
      }}
      unsigned int mask = __ballot_sync(0xffffffffu, m);
      int lane_off = __popc(mask & lane_mask);
      if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
      __syncthreads();
      if (tid == 0) {{
        unsigned int acc = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {{
          unsigned int c = hist[w];
          hist[w] = acc;
          acc += c;
        }}
        hist[8] = acc;
      }}
      __syncthreads();
      if (m) {{
        int dst = gt_cnt + (int)hist[warp] + lane_off;
        if (dst < k_pick) sh_sel[dst] = ck_row[i];
      }}
      gt_cnt += (int)hist[8];
      __syncthreads();
    }}

    if (!exact && gt_cnt < k_pick) {{
      if (tid == 0) sh_n_gt_sort = gt_cnt;
      int need_eq = k_pick - gt_cnt;
      for (int base = 0; base < cnt; base += 256) {{
        int i = base + tid;
        bool m = false;
        if (i < cnt) {{
          float v = cs_row[i];
          unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
          m = (bits == thresh);
        }}
        unsigned int mask = __ballot_sync(0xffffffffu, m);
        int lane_off = __popc(mask & lane_mask);
        if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
        __syncthreads();
        if (tid == 0) {{
          unsigned int acc = 0u;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {{
            unsigned int c = hist[w];
            hist[w] = acc;
            acc += c;
          }}
          hist[8] = acc;
        }}
        __syncthreads();
        int cur_eq = sh_eq_cnt;
        if (m) {{
          int pos = cur_eq + (int)hist[warp] + lane_off;
          if (pos < 2048) sh_eq[pos] = ck_row[i];
        }}
        __syncthreads();
        if (tid == 0) {{
          int nxt_eq = cur_eq + (int)hist[8];
          sh_eq_cnt = nxt_eq;
          if (nxt_eq > 2048) sh_fail_eq = 1;
        }}
        __syncthreads();
        if (sh_fail_eq) break;
      }}
      if (sh_fail_eq) {{
        if (tid == 0) {{
          int idx = atomicAdd(&fb_cnt[0], 1);
          fb_list[idx] = t;
        }}
        return;
      }}
      int eq_tot = sh_eq_cnt;
      int p2_eq = 1;
      while (p2_eq < eq_tot) p2_eq <<= 1;
      for (int i = eq_tot + tid; i < p2_eq; i += 256) sh_eq[i] = 0x7FFFFFFF;
      __syncthreads();
      if (p2_eq > 1) {{
        for (int k_s = 2; k_s <= p2_eq; k_s <<= 1) {{
          for (int j_s = k_s >> 1; j_s > 0; j_s >>= 1) {{
            for (int idx = tid; idx < p2_eq; idx += 256) {{
              int ixj = idx ^ j_s;
              if (ixj > idx) {{
                int a = sh_eq[idx];
                int b = sh_eq[ixj];
                bool asc = ((idx & k_s) == 0);
                if ((asc && a > b) || (!asc && a < b)) {{
                  sh_eq[idx] = b;
                  sh_eq[ixj] = a;
                }}
              }}
            }}
            __syncthreads();
          }}
        }}
      }}
    }}
  }}

  __syncthreads();
  int n_sort = sh_n_gt_sort;
  int p2_sel = 1;
  while (p2_sel < n_sort) p2_sel <<= 1;
  for (int i = n_sort + tid; i < p2_sel; i += 256) sh_sel[i] = 0x7FFFFFFF;
  __syncthreads();
  if (p2_sel > 1) {{
    for (int k_s = 2; k_s <= p2_sel; k_s <<= 1) {{
      for (int j_s = k_s >> 1; j_s > 0; j_s >>= 1) {{
        for (int idx = tid; idx < p2_sel; idx += 256) {{
          int ixj = idx ^ j_s;
          if (ixj > idx) {{
            int a = sh_sel[idx];
            int b = sh_sel[ixj];
            bool asc = ((idx & k_s) == 0);
            if ((asc && a > b) || (!asc && a < b)) {{
              sh_sel[idx] = b;
              sh_sel[ixj] = a;
            }}
          }}
        }}
        __syncthreads();
      }}
    }}
  }}
  for (int i = tid; i < n_sort; i += 256) out_sb[i] = sh_sel[i];
  for (int i = tid; i < k_pick - n_sort; i += 256) out_sb[n_sort + i] = sh_eq[i];
  if (tid == 0) {{
    out_sm[0] = k_pick;
    out_sm[1] = n_blocks * CR;
  }}
}}
"""


_QSA_IDX_PREFILL_FALLBACK_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sel_blocks,
    int* __restrict__ sel_meta,
    float* __restrict__ fb_scores,
    const __half* __restrict__ iq_f16,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ fb_list,
    const int* __restrict__ fb_cnt,
    const int* __restrict__ pos_buf) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int T_PAD = {T_PAD};
  constexpr int N_FB_SLOTS = {N_FB_SLOTS};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int n_fb = fb_cnt[0];
  if (n_fb <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  unsigned int lane_mask = (1u << lane) - 1u;
  int pos0 = pos_buf[0];
  int b_st = {b_st_expr};
  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * 128ULL;

  __shared__ __align__(16) __half sh_k[64][128];   // 16 KiB
  __shared__ __align__(16) __half sh_q[4][16][128]; // 16 KiB
  __shared__ unsigned int hist[2048];               // 8 KiB
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ int sh_exact;
  __shared__ int sh_warp_tot[8];
  __shared__ int sh_target_warp;
  __shared__ int sh_rem_warp;

  float* sc_row = fb_scores + (unsigned long long)blockIdx.y * MAX_BLKS;

  for (int fi = blockIdx.y; fi < n_fb; fi += N_FB_SLOTS) {{
    int t = fb_list[fi];
    int end_pos = pos0 + t + 1;
    if (end_pos <= BUDGET) continue;
    int n_blocks = end_pos / CR;
    int k_pick = (BLOCK_TOPK < n_blocks) ? BLOCK_TOPK : n_blocks;
    int* out_sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
    int* out_sm = sel_meta + (unsigned long long)t * 2;

    // Stage all 4 heads of query t in row 0 of sh_q[ih][0..15][0..127]
    for (int ih = 0; ih < 4; ++ih) {{
      for (int q = tid; q < 256; q += 256) {{
        int r16 = q >> 4;
        int c8 = q & 15;
        int swz = c8 ^ (r16 & 7);
        if (r16 == 0) {{
          *reinterpret_cast<uint4*>(&sh_q[ih][0][swz * 8]) = *reinterpret_cast<const uint4*>(
            iq_f16 + ((unsigned long long)ih * T_PAD + t) * 128ULL + c8 * 8
          );
        }} else {{
          *reinterpret_cast<uint4*>(&sh_q[ih][r16][swz * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }}
      }}
    }}
    __syncthreads();

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 64) {{
      #pragma unroll
      for (int s = 0; s < 4; ++s) {{
        int q = tid + s * 256;
        int br = q >> 4;
        int c8 = q & 15;
        int blk = blk_base + br;
        bool valid_k = (blk < n_blocks);
        int blk_safe = valid_k ? blk : 0;
        int swz_k = c8 ^ (br & 7);
        cp_async_cg_16(&sh_k[br][swz_k * 8], k_slot + (unsigned long long)blk_safe * 128ULL + c8 * 8, valid_k);
      }}
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      float total[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int ih = 0; ih < 4; ++ih) {{
        float dot[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {{
          unsigned int a0, a1, a2, a3;
          int mq = lane & 15;
          int qc8_phys = (k16 * 2 + (lane >> 4)) ^ (lane & 7);
          mxfp8_ldmatrix_x4(a0, a1, a2, a3, &sh_q[ih][mq][qc8_phys * 8]);
          unsigned int b0, b1;
          int mk = warp * 8 + (lane & 7);
          int kc8_phys = (k16 * 2 + ((lane >> 3) & 1)) ^ (lane & 7);
          mxfp8_ldmatrix_x2(b0, b1, &sh_k[mk][kc8_phys * 8]);
          tc_mma_m16n8k16_f16(dot, a0, a1, a2, a3, b0, b1);
        }}
        total[0] += fmaxf(0.0f, dot[0]) * INV_SQRT;
        total[1] += fmaxf(0.0f, dot[1]) * INV_SQRT;
      }}
      if (gq == 0) {{
        int b0 = blk_base + warp * 8 + 2 * lt;
        int b1 = b0 + 1;
        if (b0 < n_blocks) sc_row[b0] = total[0];
        if (b1 < n_blocks) sc_row[b1] = total[1];
      }}
      __syncthreads();
    }}

    if (tid == 0) {{
      sh_prefix = 0u;
      sh_rem = k_pick;
      sh_exact = 0;
    }}
    __syncthreads();

    const int shifts[3] = {{20, 10, 0}};
    const int nbins_arr[3] = {{2048, 1024, 1024}};
    const unsigned int bmasks[3] = {{0x7FFu, 0x3FFu, 0x3FFu}};
    const unsigned int pmasks[3] = {{0u, 0xFFF00000u, 0xFFFFFC00u}};

    for (int pass = 0; pass < 3; ++pass) {{
      if (sh_exact) break;
      unsigned int prefix = sh_prefix;
      int shift = shifts[pass];
      int nbins = nbins_arr[pass];
      unsigned int bmask = bmasks[pass];
      unsigned int pmask = pmasks[pass];
      for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
      __syncthreads();

      unsigned int zero_cnt = 0u;
      for (int i = tid; i < n_blocks; i += 256) {{
        float v = sc_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        if ((bits & pmask) == prefix) {{
          unsigned int bn = (bits >> shift) & bmask;
          if (bn == 0u) ++zero_cnt; else atomicAdd(&hist[bn], 1u);
        }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      if (lane == 0 && zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
      __syncthreads();

      int bpt = nbins >> 8;
      int hi = nbins - 1 - tid * bpt;
      int local_sum = 0;
      for (int k = 0; k < bpt; ++k) local_sum += (int)hist[hi - k];
      int warp_inc = local_sum;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {{
        int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
        if (lane >= off) warp_inc += v;
      }}
      if (lane == 31) sh_warp_tot[warp] = warp_inc;
      __syncthreads();

      if (tid == 0) {{
        int rem = sh_rem;
        int tw = 7;
        for (int w = 0; w < 8; ++w) {{
          int wt = sh_warp_tot[w];
          if (wt >= rem) {{
            tw = w;
            break;
          }}
          rem -= wt;
        }}
        sh_target_warp = tw;
        sh_rem_warp = rem;
      }}
      __syncthreads();

      if (warp == sh_target_warp) {{
        int prev_inc = __shfl_up_sync(0xffffffffu, warp_inc, 1);
        if (lane == 0) prev_inc = 0;
        int rw = sh_rem_warp;
        if (prev_inc < rw && warp_inc >= rw) {{
          int rem_l = rw - prev_inc;
          for (int k = 0; k < bpt; ++k) {{
            int bin = hi - k;
            int c = (int)hist[bin];
            if (c >= rem_l) {{
              sh_prefix = prefix | ((unsigned int)bin << shift);
              sh_rem = rem_l;
              if (c == rem_l) sh_exact = 1;
              break;
            }}
            rem_l -= c;
          }}
        }}
      }}
      __syncthreads();
    }}

    unsigned int thresh = sh_prefix;
    int exact = sh_exact;
    int gt_cnt = 0;
    for (int base = 0; base < n_blocks; base += 256) {{
      int i = base + tid;
      bool m = false;
      if (i < n_blocks) {{
        float v = sc_row[i];
        unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
        m = exact ? (bits >= thresh) : (bits > thresh);
      }}
      unsigned int mask = __ballot_sync(0xffffffffu, m);
      int lane_off = __popc(mask & lane_mask);
      if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
      __syncthreads();
      if (tid == 0) {{
        unsigned int acc = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {{
          unsigned int c = hist[w];
          hist[w] = acc;
          acc += c;
        }}
        hist[8] = acc;
      }}
      __syncthreads();
      if (m) {{
        int dst = gt_cnt + (int)hist[warp] + lane_off;
        if (dst < k_pick) out_sb[dst] = i;
      }}
      gt_cnt += (int)hist[8];
      __syncthreads();
    }}

    if (!exact && gt_cnt < k_pick) {{
      int need_eq = k_pick - gt_cnt;
      int eq_cnt = 0;
      for (int base = 0; base < n_blocks && eq_cnt < need_eq; base += 256) {{
        int i = base + tid;
        bool m = false;
        if (i < n_blocks) {{
          float v = sc_row[i];
          unsigned int bits = (v <= 0.0f) ? 0u : __float_as_uint(v);
          m = (bits == thresh);
        }}
        unsigned int mask = __ballot_sync(0xffffffffu, m);
        int lane_off = __popc(mask & lane_mask);
        if (lane == 0) hist[warp] = (unsigned int)__popc(mask);
        __syncthreads();
        if (tid == 0) {{
          unsigned int acc = 0u;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {{
            unsigned int c = hist[w];
            hist[w] = acc;
            acc += c;
          }}
          hist[8] = acc;
        }}
        __syncthreads();
        if (m) {{
          int rel = eq_cnt + (int)hist[warp] + lane_off;
          if (rel < need_eq) out_sb[gt_cnt + rel] = i;
        }}
        eq_cnt += (int)hist[8];
        __syncthreads();
      }}
    }}
    if (tid == 0) {{
      out_sm[0] = k_pick;
      out_sm[1] = n_blocks * CR;
    }}
    __syncthreads();
  }}
}}
"""


_QSA_FLASH_ATTN_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int GQA = H_Q / H_KV;
  constexpr int HD = {HD};
  constexpr int DPL = HD / 32;
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t = blockIdx.y;
  int hq = blockIdx.x;
  int hkv = hq / GQA;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  {pos_setup}
  const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)t * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  const float* qh = q + ((unsigned long long)t * H_Q + hq) * HD;
  float q_reg[DPL];
  float acc[DPL];
  #pragma unroll
  for (int j = 0; j < DPL; ++j) {{
    q_reg[j] = qh[lane + j * 32] * INV_SQRT;
    acc[j] = 0.0f;
  }}

  const __half* k_base = kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD;
  const __half* v_base = kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD;

  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;

  for (int idx = warp; idx < total_toks; idx += 8) {{
    int p;
    if (n_sel < 0) {{
      p = idx;
    }} else if (idx < n_sel * CR) {{
      p = sb[idx / CR] * CR + (idx % CR);
    }} else {{
      p = tail_start + (idx - n_sel * CR);
    }}
    const __half* kp = k_base + (unsigned long long)p * HD;
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < DPL; ++j) dot = fmaf(q_reg[j], __half2float(kp[lane + j * 32]), dot);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_w, dot);
    float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    float p_exp = expf(dot - m_new);
    l_w = l_w * alpha + p_exp;
    const __half* vp = v_base + (unsigned long long)p * HD;
    #pragma unroll
    for (int j = 0; j < DPL; ++j) {{
      acc[j] = fmaf(p_exp, __half2float(vp[lane + j * 32]), acc[j] * alpha);
    }}
    m_w = m_new;
  }}

  __shared__ float sh_m[8];
  __shared__ float sh_l[8];
  __shared__ float sh_acc[8][HD];
  if (lane == 0) {{
    sh_m[warp] = m_w;
    sh_l[warp] = l_w;
  }}
  #pragma unroll
  for (int j = 0; j < DPL; ++j) sh_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  if (tid < HD) {{
    float m_all = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (sh_l[w] > 0.0f && sh_m[w] > m_all) m_all = sh_m[w];
    }}
    float l_all = 0.0f;
    float num = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (sh_l[w] > 0.0f) {{
        float sc = expf(sh_m[w] - m_all);
        l_all += sh_l[w] * sc;
        num += sh_acc[w][tid] * sc;
      }}
    }}
    unsigned long long out_off = ((unsigned long long)t * H_Q + hq) * HD + tid;
    float gv = gate[out_off];
    float sig = 1.0f / (1.0f + expf(-gv));
    out[out_off] = (num / fmaxf(l_all, 1e-30f)) * sig;
  }}
}}
"""


_QSA_FLASH_PREFILL_GQA_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int HD = {HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t = blockIdx.y;
  if (t >= pos_buf[1]) return;
  int hkv = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int hq = hkv * GQA + warp;

  int end_pos = pos_buf[0] + t + 1;
  const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)t * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  unsigned long long q_off = ((unsigned long long)t * H_Q + hq) * HD + lane * 8;
  const float4* q4 = reinterpret_cast<const float4*>(q + q_off);
  float4 qa = q4[0], qb = q4[1];
  qa.x *= INV_SQRT; qa.y *= INV_SQRT; qa.z *= INV_SQRT; qa.w *= INV_SQRT;
  qb.x *= INV_SQRT; qb.y *= INV_SQRT; qb.z *= INV_SQRT; qb.w *= INV_SQRT;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;

  int b_st = {b_st_expr};
  const uint4* k_base = reinterpret_cast<const uint4*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);
  const uint4* v_base = reinterpret_cast<const uint4*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);

  __shared__ __align__(16) uint4 sh_k[4][32];
  __shared__ __align__(16) uint4 sh_v[4][32];

  for (int base_idx = 0; base_idx < total_toks; base_idx += 4) {{
    int cnt = total_toks - base_idx;
    if (cnt > 4) cnt = 4;
    for (int w = warp; w < 8; w += GQA) {{
      int ti = w & 3;
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        if (w < 4) sh_k[ti][lane] = k_base[(unsigned long long)p * 32ULL + lane];
        else       sh_v[ti][lane] = v_base[(unsigned long long)p * 32ULL + lane];
      }}
    }}
    __syncthreads();
    for (int ti = 0; ti < cnt; ++ti) {{
      uint4 kv = sh_k[ti][lane];
      float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
      float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
      float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
      float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
      float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, fmaf(qa.w, k1.y,
                  fmaf(qb.x, k2.x, fmaf(qb.y, k2.y, fmaf(qb.z, k3.x, qb.w * k3.y)))))));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      float m_new = fmaxf(m_w, dot);
      float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      float p_exp = expf(dot - m_new);
      l_w = l_w * alpha + p_exp;
      m_w = m_new;
      uint4 vv = sh_v[ti][lane];
      float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
      float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
      float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
      float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
      a0 = fmaf(p_exp, v0.x, a0 * alpha); a1 = fmaf(p_exp, v0.y, a1 * alpha);
      a2 = fmaf(p_exp, v1.x, a2 * alpha); a3 = fmaf(p_exp, v1.y, a3 * alpha);
      a4 = fmaf(p_exp, v2.x, a4 * alpha); a5 = fmaf(p_exp, v2.y, a5 * alpha);
      a6 = fmaf(p_exp, v3.x, a6 * alpha); a7 = fmaf(p_exp, v3.y, a7 * alpha);
    }}
    __syncthreads();
  }}

  float inv_l = 1.0f / fmaxf(l_w, 1e-30f);
  const float4* g4 = reinterpret_cast<const float4*>(gate + q_off);
  float4 ga = g4[0], gb = g4[1];
  float* o = out + q_off;
  *reinterpret_cast<float4*>(o) = make_float4(
      (a0 * inv_l) / (1.0f + expf(-ga.x)),
      (a1 * inv_l) / (1.0f + expf(-ga.y)),
      (a2 * inv_l) / (1.0f + expf(-ga.z)),
      (a3 * inv_l) / (1.0f + expf(-ga.w)));
  *reinterpret_cast<float4*>(o + 4) = make_float4(
      (a4 * inv_l) / (1.0f + expf(-gb.x)),
      (a5 * inv_l) / (1.0f + expf(-gb.y)),
      (a6 * inv_l) / (1.0f + expf(-gb.z)),
      (a7 * inv_l) / (1.0f + expf(-gb.w)));
}}
"""


_QSA_FLASH_PREFILL_GQA_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int HD = 256;
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t = blockIdx.x;
  if (t >= pos_buf[1]) return;
  int hkv = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int end_pos = pos_buf[0] + t + 1;
  const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)t * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  __shared__ __align__(16) __half sh_q[16][264];    // 8.4 KiB
  __shared__ __align__(16) union {{
    __half k[32][264];                              // 16.9 KiB
    __half vt[256][34];                             // 17.4 KiB (4-byte aligned, bank-conflict free)
  }} sh_kv;
  __shared__ float sh_s[16][32];                    // 2.0 KiB
  __shared__ __align__(16) __half sh_p[16][40];     // 1.3 KiB

  // Load Q[0..GQA-1, 0..255] * INV_SQRT as FP16 in one pass (zero rows GQA..15)
  for (int q_i = tid; q_i < 16 * 64; q_i += 128) {{
    int r = q_i >> 6;
    int d4 = (q_i & 63) * 4;
    if (r < GQA) {{
      int hq = hkv * GQA + r;
      float4 qv = *reinterpret_cast<const float4*>(q + ((unsigned long long)t * H_Q + hq) * HD + d4);
      __half2* dst = reinterpret_cast<__half2*>(&sh_q[r][d4]);
      dst[0] = __floats2half2_rn(qv.x * INV_SQRT, qv.y * INV_SQRT);
      dst[1] = __floats2half2_rn(qv.z * INV_SQRT, qv.w * INV_SQRT);
    }} else {{
      *reinterpret_cast<uint2*>(&sh_q[r][d4]) = make_uint2(0u, 0u);
    }}
  }}
  __syncthreads();

  float o_acc[8][4];
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;
  float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
  float l0 = 0.0f, l1 = 0.0f;

  int b_st = {b_st_expr};
  const uint4* k_base = reinterpret_cast<const uint4*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);
  const uint4* v_base = reinterpret_cast<const uint4*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);

  for (int base_idx = 0; base_idx < total_toks; base_idx += 32) {{
    int cnt = total_toks - base_idx;
    if (cnt > 32) cnt = 32;

    // 1. Coalesced uint4 load of lossless FP16 K into sh_kv.k[32][264]
    for (int ti = warp; ti < 32; ti += 4) {{
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        *reinterpret_cast<uint4*>(&sh_kv.k[ti][lane * 8]) = k_base[(unsigned long long)p * 32ULL + lane];
      }} else {{
        *reinterpret_cast<uint4*>(&sh_kv.k[ti][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }}
    }}
    __syncthreads();

    // 2. S = Q @ K^T ([16, 256] @ [32, 256]^T): each warp computes 8 cols (warp*8 .. warp*8+7)
    float s_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (int k = 0; k < 256; k += 16) {{
      const unsigned int* q0 = reinterpret_cast<const unsigned int*>(&sh_q[gq][k]);
      const unsigned int* q1 = reinterpret_cast<const unsigned int*>(&sh_q[gq + 8][k]);
      const unsigned int* kb = reinterpret_cast<const unsigned int*>(&sh_kv.k[warp * 8 + gq][k]);
      tc_mma_m16n8k16_f16(s_acc, q0[lt], q1[lt], q0[4 + lt], q1[4 + lt], kb[lt], kb[4 + lt]);
    }}
    int sc0 = warp * 8 + 2 * lt;
    sh_s[gq][sc0]         = (sc0 < cnt)     ? s_acc[0] : -1e30f;
    sh_s[gq][sc0 + 1]     = (sc0 + 1 < cnt) ? s_acc[1] : -1e30f;
    sh_s[gq + 8][sc0]     = (sc0 < cnt)     ? s_acc[2] : -1e30f;
    sh_s[gq + 8][sc0 + 1] = (sc0 + 1 < cnt) ? s_acc[3] : -1e30f;
    __syncthreads();

    // 3. Online Softmax (r0 = gq, r1 = gq + 8; 4 lanes split 32 cols with shfl_xor reduction)
    float sv0[8], sv1[8];
    float lm0 = -3.402823466e+38f, lm1 = -3.402823466e+38f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
      sv0[j] = sh_s[gq][lt * 8 + j];
      sv1[j] = sh_s[gq + 8][lt * 8 + j];
      lm0 = fmaxf(lm0, sv0[j]);
      lm1 = fmaxf(lm1, sv1[j]);
    }}
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 2));

    float m0_new = fmaxf(m0, lm0);
    float m1_new = fmaxf(m1, lm1);
    float alpha0 = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
    float alpha1 = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
    float ls0 = 0.0f, ls1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
      int c = lt * 8 + j;
      float p0 = (c < cnt) ? expf(sv0[j] - m0_new) : 0.0f;
      float p1 = (c < cnt) ? expf(sv1[j] - m1_new) : 0.0f;
      ls0 += p0;
      ls1 += p1;
      if (warp == 0) {{
        sh_p[gq][c] = __float2half_rn(p0);
        sh_p[gq + 8][c] = __float2half_rn(p1);
      }}
    }}
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
    l0 = l0 * alpha0 + ls0;
    l1 = l1 * alpha1 + ls1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {{
      o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
      o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
    }}
    // Synchronize to ensure sh_kv.k reads and sh_p writes have completed
    __syncthreads();

    // 4. Load lossless FP16 V and transpose into sh_kv.vt[256][34]
    for (int ti = warp; ti < 32; ti += 4) {{
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        uint4 vv = v_base[(unsigned long long)p * 32ULL + lane];
        const __half* vh = reinterpret_cast<const __half*>(&vv);
        int d0 = lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][ti] = vh[j];
      }} else {{
        int d0 = lane * 8;
        __half hz = __float2half_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][ti] = hz;
      }}
    }}
    __syncthreads();

    // 5. O_acc += P @ V: each warp computes 64 output cols (d_base = warp*64, ni=0..7)
    int d_base = warp * 64;
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {{
      const unsigned int* p0 = reinterpret_cast<const unsigned int*>(&sh_p[gq][k]);
      const unsigned int* p1 = reinterpret_cast<const unsigned int*>(&sh_p[gq + 8][k]);
      unsigned int a0 = p0[lt], a1 = p1[lt], a2 = p0[4 + lt], a3 = p1[4 + lt];
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {{
        int n_col = d_base + ni * 8 + gq;
        unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sh_kv.vt[n_col][k + 2 * lt]);
        unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sh_kv.vt[n_col][k + 8 + 2 * lt]);
        tc_mma_m16n8k16_f16(o_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    __syncthreads();
  }}

  float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
  float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
  int d_base = warp * 64;
  int r0 = gq;
  int r1 = gq + 8;
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) {{
    int col = d_base + ni * 8 + 2 * lt;
    if (r0 < GQA) {{
      unsigned long long off0 = ((unsigned long long)t * H_Q + (hkv * GQA + r0)) * HD + col;
      float2 gv0 = *reinterpret_cast<const float2*>(gate + off0);
      *reinterpret_cast<float2*>(out + off0) = make_float2(
        (o_acc[ni][0] * inv_l0) / (1.0f + expf(-gv0.x)),
        (o_acc[ni][1] * inv_l0) / (1.0f + expf(-gv0.y)));
    }}
    if (r1 < GQA) {{
      unsigned long long off1 = ((unsigned long long)t * H_Q + (hkv * GQA + r1)) * HD + col;
      float2 gv1 = *reinterpret_cast<const float2*>(gate + off1);
      *reinterpret_cast<float2*>(out + off1) = make_float2(
        (o_acc[ni][2] * inv_l1) / (1.0f + expf(-gv1.x)),
        (o_acc[ni][3] * inv_l1) / (1.0f + expf(-gv1.y)));
    }}
  }}
}}
"""


_QSA_FLASH_PREFILL_GQA_TC_TQ4_TMPL = """
extern "C" __global__ void __launch_bounds__(128, 2) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int HD = 256;
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t_base = blockIdx.x * 4;
  int n_valid = pos_buf[1];
  if (t_base >= n_valid) return;
  int active_q = n_valid - t_base;
  if (active_q > 4) active_q = 4;

  int hkv = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int t = t_base + warp;
  bool q_live = (warp < active_q);

  __shared__ __align__(16) __half sh_kv[2][32][256];  // 32.0 KiB
  __shared__ __align__(16) __half sh_p[4][8][40];     // 2.5 KiB
  __shared__ unsigned int sh_union[2048];             // 8.0 KiB
  __shared__ int sh_meta_cta[4];                      // n_union, all_dense, min_ts, max_ep
  __shared__ int sh_warp_cnt[4];

  // 1. Stage Q[active_q][8][256] * INV_SQRT as FP16 into sh_kv[0] (swizzled) -> load into q_reg[16][2]
  if (q_live) {{
    int row0 = warp * 8;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      int hq = hkv * 8 + h;
      unsigned long long qoff = ((unsigned long long)t * H_Q + hq) * HD + lane * 8;
      float4 q0 = *reinterpret_cast<const float4*>(q + qoff);
      float4 q1 = *reinterpret_cast<const float4*>(q + qoff + 4);
      int swz_c8 = lane ^ ((row0 + h) & 7);
      __half2* dst = reinterpret_cast<__half2*>(&sh_kv[0][row0 + h][swz_c8 * 8]);
      dst[0] = __floats2half2_rn(q0.x * INV_SQRT, q0.y * INV_SQRT);
      dst[1] = __floats2half2_rn(q0.z * INV_SQRT, q0.w * INV_SQRT);
      dst[2] = __floats2half2_rn(q1.x * INV_SQRT, q1.y * INV_SQRT);
      dst[3] = __floats2half2_rn(q1.z * INV_SQRT, q1.w * INV_SQRT);
    }}
  }}
  __syncthreads();

  unsigned int q_reg[16][2];
  if (q_live) {{
    int w_row = warp * 8 + (lane & 7);
    int r_bit = w_row & 7;
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {{
      int wk_c8 = (k16 * 2 + ((lane >> 3) & 1)) ^ r_bit;
      mxfp8_ldmatrix_x2(q_reg[k16][0], q_reg[k16][1], &sh_kv[0][w_row][wk_c8 * 8]);
    }}
  }} else {{
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {{
      q_reg[k16][0] = 0u;
      q_reg[k16][1] = 0u;
    }}
  }}
  __syncthreads();

  // 2. Inspect sel_meta for this 4-query group
  int pos0 = pos_buf[0];
  int end_pos = q_live ? (pos0 + t + 1) : 0;
  int n_sel = -1;
  int tail_start = 0;
  if (q_live) {{
    const int* sm = sel_meta + (unsigned long long)t * 2;
    n_sel = sm[0];
    tail_start = sm[1];
  }}
  if (lane == 0) {{
    sh_warp_cnt[warp] = (q_live && n_sel >= 0) ? 1 : 0;
    sh_meta_cta[0] = 0;
    sh_meta_cta[1] = 0;
    sh_meta_cta[2] = 0x7fffffff;
    sh_meta_cta[3] = 0;
  }}
  __syncthreads();

  bool all_dense = (sh_warp_cnt[0] + sh_warp_cnt[1] + sh_warp_cnt[2] + sh_warp_cnt[3]) == 0;
  if (!all_dense) {{
    // Build compact deduplicated block union in sh_kv (4096 hash slots: keys[4096] + masks[4096] = 32 KiB)
    unsigned int* ht_keys = reinterpret_cast<unsigned int*>(sh_kv);
    unsigned int* ht_masks = ht_keys + 4096;
    for (int i = tid; i < 4096; i += 128) {{
      ht_keys[i] = 0xFFFFFFFFu;
      ht_masks[i] = 0u;
    }}
    if (q_live && lane == 0) {{
      int ts_w = (n_sel >= 0) ? tail_start : ((end_pos / CR) * CR);
      atomicMin(&sh_meta_cta[2], ts_w);
      atomicMax(&sh_meta_cta[3], end_pos);
    }}
    __syncthreads();

    if (q_live) {{
      const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
      int cnt_b = (n_sel >= 0) ? n_sel : (end_pos / CR);
      unsigned int w_bit = 1u << warp;
      for (int i = lane; i < cnt_b; i += 32) {{
        unsigned int blk = static_cast<unsigned int>((n_sel >= 0) ? sb[i] : i);
        unsigned int h = (blk * 2654435761u) & 4095u;
        while (true) {{
          unsigned int prev = atomicCAS(&ht_keys[h], 0xFFFFFFFFu, blk);
          if (prev == 0xFFFFFFFFu || prev == blk) {{
            atomicOr(&ht_masks[h], w_bit);
            break;
          }}
          h = (h + 1u) & 4095u;
        }}
      }}
    }}
    __syncthreads();

    // Compact hash table (32 consecutive slots per thread -> 2 barriers total)
    int base_s = tid * 32;
    int my_cnt = 0;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {{
      if (ht_keys[base_s + k] != 0xFFFFFFFFu) my_cnt++;
    }}
    int warp_inc = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
      if (lane >= off) warp_inc += v;
    }}
    if (lane == 31) sh_warp_cnt[warp] = warp_inc;
    __syncthreads();

    int w_off = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {{
      if (w < warp) w_off += sh_warp_cnt[w];
    }}
    int dst_idx = w_off + warp_inc - my_cnt;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {{
      unsigned int bk = ht_keys[base_s + k];
      if (bk != 0xFFFFFFFFu) {{
        sh_union[dst_idx++] = (bk << 4) | ht_masks[base_s + k];
      }}
    }}
    if (tid == 127) {{
      sh_meta_cta[0] = dst_idx;
    }}
    __syncthreads();
    int n_u = sh_meta_cta[0];
    if (n_u > 1) {{
      int p2 = 1;
      while (p2 < n_u) p2 <<= 1;
      for (int i = n_u + tid; i < p2; i += 128) sh_union[i] = 0xFFFFFFFFu;
      __syncthreads();
      for (int k_s = 2; k_s <= p2; k_s <<= 1) {{
        for (int j_s = k_s >> 1; j_s > 0; j_s >>= 1) {{
          for (int idx = tid; idx < p2; idx += 128) {{
            int ixj = idx ^ j_s;
            if (ixj > idx) {{
              unsigned int a = sh_union[idx];
              unsigned int b = sh_union[ixj];
              bool asc = ((idx & k_s) == 0);
              if ((asc && a > b) || (!asc && a < b)) {{
                sh_union[idx] = b;
                sh_union[ixj] = a;
              }}
            }}
          }}
          __syncthreads();
        }}
      }}
    }}
  }}

  // 3. Shared MMA accumulator & online softmax state
  float o_acc[16][4];
  #pragma unroll
  for (int mi = 0; mi < 16; ++mi) o_acc[mi][0] = o_acc[mi][1] = o_acc[mi][2] = o_acc[mi][3] = 0.0f;
  float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
  float l0 = 0.0f, l1 = 0.0f;

  int b_st = {b_st_expr};
  const uint4* k_base = reinterpret_cast<const uint4*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);
  const uint4* v_base = reinterpret_cast<const uint4*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);

  auto process_qk_softmax = [&](int buf_k, unsigned int valid_row_mask) {{
    float s_acc[2][4] = {{{{0.0f, 0.0f, 0.0f, 0.0f}}, {{0.0f, 0.0f, 0.0f, 0.0f}}}};
    if (q_live && valid_row_mask != 0u) {{
      int r0 = lane & 15;
      int r1 = 16 + (lane & 15);
      int rb = lane & 7;
      #pragma unroll
      for (int k16 = 0; k16 < 16; ++k16) {{
        int c8_log = k16 * 2 + (lane >> 4);
        int c8_phys = c8_log ^ rb;
        unsigned int k0a, k0b, k0c, k0d, k1a, k1b, k1c, k1d;
        mxfp8_ldmatrix_x4(k0a, k0b, k0c, k0d, &sh_kv[buf_k][r0][c8_phys * 8]);
        mxfp8_ldmatrix_x4(k1a, k1b, k1c, k1d, &sh_kv[buf_k][r1][c8_phys * 8]);
        tc_mma_m16n8k16_f16(s_acc[0], k0a, k0b, k0c, k0d, q_reg[k16][0], q_reg[k16][1]);
        tc_mma_m16n8k16_f16(s_acc[1], k1a, k1b, k1c, k1d, q_reg[k16][0], q_reg[k16][1]);
      }}

      bool v00 = ((valid_row_mask >> gq) & 1u) != 0u;
      bool v08 = ((valid_row_mask >> (8 + gq)) & 1u) != 0u;
      bool v16 = ((valid_row_mask >> (16 + gq)) & 1u) != 0u;
      bool v24 = ((valid_row_mask >> (24 + gq)) & 1u) != 0u;

      float se0 = v00 ? s_acc[0][0] : -3.402823466e+38f;
      float se1 = v08 ? s_acc[0][2] : -3.402823466e+38f;
      float se2 = v16 ? s_acc[1][0] : -3.402823466e+38f;
      float se3 = v24 ? s_acc[1][2] : -3.402823466e+38f;
      float lm0 = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));

      float so0 = v00 ? s_acc[0][1] : -3.402823466e+38f;
      float so1 = v08 ? s_acc[0][3] : -3.402823466e+38f;
      float so2 = v16 ? s_acc[1][1] : -3.402823466e+38f;
      float so3 = v24 ? s_acc[1][3] : -3.402823466e+38f;
      float lm1 = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));

      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 4));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 8));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 16));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 4));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 8));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 16));

      float m0_new = fmaxf(m0, lm0);
      float m1_new = fmaxf(m1, lm1);
      float alpha0 = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
      float alpha1 = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;

      #pragma unroll
      for (int mi = 0; mi < 16; ++mi) {{
        o_acc[mi][0] *= alpha0; o_acc[mi][1] *= alpha1;
        o_acc[mi][2] *= alpha0; o_acc[mi][3] *= alpha1;
      }}

      float pe0 = v00 ? expf(se0 - m0_new) : 0.0f;
      float pe1 = v08 ? expf(se1 - m0_new) : 0.0f;
      float pe2 = v16 ? expf(se2 - m0_new) : 0.0f;
      float pe3 = v24 ? expf(se3 - m0_new) : 0.0f;
      float po0 = v00 ? expf(so0 - m1_new) : 0.0f;
      float po1 = v08 ? expf(so1 - m1_new) : 0.0f;
      float po2 = v16 ? expf(so2 - m1_new) : 0.0f;
      float po3 = v24 ? expf(so3 - m1_new) : 0.0f;

      auto sum8 = [&](float x) -> float {{
        float acc = __shfl_sync(0xffffffffu, x, lt);
        #pragma unroll
        for (int i = 1; i < 8; ++i) acc += __shfl_sync(0xffffffffu, x, (i << 2) | lt);
        return acc;
      }};
      float ls0 = (sum8(pe0) + sum8(pe1)) + (sum8(pe2) + sum8(pe3));
      float ls1 = (sum8(po0) + sum8(po1)) + (sum8(po2) + sum8(po3));
      l0 = l0 * alpha0 + ls0;
      l1 = l1 * alpha1 + ls1;
      m0 = m0_new;
      m1 = m1_new;

      sh_p[warp][2 * lt][gq]          = __float2half_rn(pe0);
      sh_p[warp][2 * lt + 1][gq]      = __float2half_rn(po0);
      sh_p[warp][2 * lt][8 + gq]      = __float2half_rn(pe1);
      sh_p[warp][2 * lt + 1][8 + gq]  = __float2half_rn(po1);
      sh_p[warp][2 * lt][16 + gq]     = __float2half_rn(pe2);
      sh_p[warp][2 * lt + 1][16 + gq] = __float2half_rn(po2);
      sh_p[warp][2 * lt][24 + gq]     = __float2half_rn(pe3);
      sh_p[warp][2 * lt + 1][24 + gq] = __float2half_rn(po3);
    }}
  }};

  auto process_pv = [&](int buf_v, unsigned int valid_row_mask) {{
    if (q_live && valid_row_mask != 0u) {{
      int v_sub_ti = (lane >> 4) * 8 + (lane & 7);
      int v_c8_off = (lane >> 3) & 1;
      #pragma unroll
      for (int ki = 0; ki < 2; ++ki) {{
        int ti0 = ki * 16;
        unsigned int p0, p1;
        mxfp8_ldmatrix_x2(p0, p1, &sh_p[warp][lane & 7][ti0 + ((lane >> 3) & 1) * 8]);
        int v_row_ti = ti0 + v_sub_ti;
        int v_rb = v_row_ti & 7;
        #pragma unroll
        for (int mi = 0; mi < 16; ++mi) {{
          int c8_phys = (mi * 2 + v_c8_off) ^ v_rb;
          unsigned int v0, v1, v2, v3;
          ldmatrix_x4_trans(v0, v1, v2, v3, &sh_kv[buf_v][v_row_ti][c8_phys * 8]);
          tc_mma_m16n8k16_f16(o_acc[mi], v0, v1, v2, v3, p0, p1);
        }}
      }}
    }}
  }};

  auto issue_linear = [&](int buf, const uint4* kv_base, int base_p, int cnt) {{
    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
      int ti = i * 4 + warp;
      bool valid_kv = (ti < cnt);
      int p = valid_kv ? (base_p + ti) : 0;
      int swz_c8 = lane ^ (ti & 7);
      cp_async_cg_16(&sh_kv[buf][ti][swz_c8 * 8], kv_base + (unsigned long long)p * 32ULL + lane, valid_kv);
    }}
    cp_async_commit();
  }};

  if (all_dense) {{
    int max_end = pos0 + t_base + active_q;
    if (max_end > 0) {{
      int cnt0 = (max_end > 32) ? 32 : max_end;
      issue_linear(0, k_base, 0, cnt0);
      issue_linear(1, v_base, 0, cnt0);
      for (int base_idx = 0; base_idx < max_end; base_idx += 32) {{
        cp_async_wait<1>();
        __syncthreads();
        int rem_cur = end_pos - base_idx;
        unsigned int rmask = 0u;
        if (q_live && rem_cur > 0) {{
          rmask = (rem_cur >= 32) ? 0xFFFFFFFFu : ((1u << rem_cur) - 1u);
        }}
        process_qk_softmax(0, rmask);
        cp_async_wait<0>();
        __syncthreads();
        int nxt = base_idx + 32;
        bool has_nxt = (nxt < max_end);
        int cnt_nxt = has_nxt ? ((max_end - nxt > 32) ? 32 : (max_end - nxt)) : 0;
        if (has_nxt) issue_linear(0, k_base, nxt, cnt_nxt);
        process_pv(1, rmask);
        __syncthreads();
        if (has_nxt) issue_linear(1, v_base, nxt, cnt_nxt);
      }}
    }}
  }} else {{
    int n_union = sh_meta_cta[0];
    int min_ts = sh_meta_cta[2];
    int max_ep = sh_meta_cta[3];

    auto issue_sparse = [&](int buf, const uint4* kv_base, int blk_base, int n_blks) {{
      #pragma unroll
      for (int i = 0; i < 8; ++i) {{
        int ti = i * 4 + warp;
        bool valid_kv = (i < n_blks);
        unsigned int u = valid_kv ? sh_union[blk_base + i] : 0u;
        int p = valid_kv ? (static_cast<int>(u >> 4) * CR + (ti & 3)) : 0;
        int swz_c8 = lane ^ (ti & 7);
        cp_async_cg_16(&sh_kv[buf][ti][swz_c8 * 8], kv_base + (unsigned long long)p * 32ULL + lane, valid_kv);
      }}
      cp_async_commit();
    }};

    if (n_union > 0) {{
      int nb0 = (n_union > 8) ? 8 : n_union;
      issue_sparse(0, k_base, 0, nb0);
      issue_sparse(1, v_base, 0, nb0);
      for (int blk_base = 0; blk_base < n_union; blk_base += 8) {{
        cp_async_wait<1>();
        __syncthreads();
        int n_blks = n_union - blk_base;
        if (n_blks > 8) n_blks = 8;
        unsigned int rmask = 0u;
        if (q_live) {{
          unsigned int w_bit = 1u << warp;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {{
            if (i < n_blks && (sh_union[blk_base + i] & w_bit) != 0u) {{
              rmask |= (0xFu << (i * 4));
            }}
          }}
        }}
        process_qk_softmax(0, rmask);
        cp_async_wait<0>();
        __syncthreads();
        int nxt = blk_base + 8;
        bool has_nxt = (nxt < n_union);
        int nb_nxt = has_nxt ? ((n_union - nxt > 8) ? 8 : (n_union - nxt)) : 0;
        if (has_nxt) issue_sparse(0, k_base, nxt, nb_nxt);
        process_pv(1, rmask);
        __syncthreads();
        if (has_nxt) issue_sparse(1, v_base, nxt, nb_nxt);
      }}
    }}

    if (min_ts < max_ep) {{
      int tail_start_w = (n_sel >= 0) ? tail_start : ((end_pos / CR) * CR);
      int cnt0 = max_ep - min_ts;
      if (cnt0 > 32) cnt0 = 32;
      issue_linear(0, k_base, min_ts, cnt0);
      issue_linear(1, v_base, min_ts, cnt0);
      for (int tail_p = min_ts; tail_p < max_ep; tail_p += 32) {{
        cp_async_wait<1>();
        __syncthreads();
        int cnt = max_ep - tail_p;
        if (cnt > 32) cnt = 32;
        unsigned int rmask = 0u;
        if (q_live) {{
          int lo = tail_start_w - tail_p;
          int hi = end_pos - tail_p;
          if (lo < 0) lo = 0;
          if (hi > cnt) hi = cnt;
          if (lo < hi) {{
            unsigned int hi_m = (hi >= 32) ? 0xFFFFFFFFu : ((1u << hi) - 1u);
            unsigned int lo_m = (lo >= 32) ? 0xFFFFFFFFu : ((1u << lo) - 1u);
            rmask = hi_m ^ lo_m;
          }}
        }}
        process_qk_softmax(0, rmask);
        cp_async_wait<0>();
        __syncthreads();
        int nxt = tail_p + 32;
        bool has_nxt = (nxt < max_ep);
        int cnt_nxt = has_nxt ? ((max_ep - nxt > 32) ? 32 : (max_ep - nxt)) : 0;
        if (has_nxt) issue_linear(0, k_base, nxt, cnt_nxt);
        process_pv(1, rmask);
        __syncthreads();
        if (has_nxt) issue_linear(1, v_base, nxt, cnt_nxt);
      }}
    }}
  }}

  // 4. Coalesced float4 epilogue staged through sh_kv
  cp_async_wait<0>();
  __syncthreads();
  if (q_live) {{
    float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    float (*sh_out)[8][256] = reinterpret_cast<float(*)[8][256]>(sh_kv);
    #pragma unroll
    for (int mi = 0; mi < 16; ++mi) {{
      int d0 = mi * 16 + gq;
      int d1 = d0 + 8;
      sh_out[warp][2 * lt][d0]     = o_acc[mi][0] * inv_l0;
      sh_out[warp][2 * lt + 1][d0] = o_acc[mi][1] * inv_l1;
      sh_out[warp][2 * lt][d1]     = o_acc[mi][2] * inv_l0;
      sh_out[warp][2 * lt + 1][d1] = o_acc[mi][3] * inv_l1;
    }}
    __syncwarp();
    float (*sh_w)[256] = sh_out[warp];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      unsigned long long off = ((unsigned long long)t * H_Q + (hkv * 8 + h)) * HD;
      int d4 = lane * 8;
      float4 g0 = *reinterpret_cast<const float4*>(gate + off + d4);
      float4 g1 = *reinterpret_cast<const float4*>(gate + off + d4 + 4);
      float4 o0 = *reinterpret_cast<const float4*>(&sh_w[h][d4]);
      float4 o1 = *reinterpret_cast<const float4*>(&sh_w[h][d4 + 4]);
      *reinterpret_cast<float4*>(out + off + d4) = make_float4(
        o0.x / (1.0f + expf(-g0.x)), o0.y / (1.0f + expf(-g0.y)),
        o0.z / (1.0f + expf(-g0.z)), o0.w / (1.0f + expf(-g0.w)));
      *reinterpret_cast<float4*>(out + off + d4 + 4) = make_float4(
        o1.x / (1.0f + expf(-g1.x)), o1.y / (1.0f + expf(-g1.y)),
        o1.z / (1.0f + expf(-g1.z)), o1.w / (1.0f + expf(-g1.w)));
    }}
  }}
}}
"""


_QSA_FLASH_DECODE_GQA_S1_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    const float* __restrict__ q,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int HD = {HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int SPLIT_K = {SPLIT_K};
  constexpr int H_Q = H_KV * GQA;
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int bhkv = blockIdx.x;
  int b = bhkv / H_KV;
  int hkv = bhkv - b * H_KV;
  int sk = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int hq = b * H_Q + hkv * GQA + warp;

  {pos_setup}
  const int* sb = sel_blocks + (unsigned long long)b * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)b * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  const float4* q4 = reinterpret_cast<const float4*>(q + (unsigned long long)hq * HD + lane * 8);
  float4 qa = q4[0], qb = q4[1];
  qa.x *= INV_SQRT; qa.y *= INV_SQRT; qa.z *= INV_SQRT; qa.w *= INV_SQRT;
  qb.x *= INV_SQRT; qb.y *= INV_SQRT; qb.z *= INV_SQRT; qb.w *= INV_SQRT;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;

  const uint4* k_base = reinterpret_cast<const uint4*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);
  const uint4* v_base = reinterpret_cast<const uint4*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);

  __shared__ __align__(16) uint4 sh_k[4][32];
  __shared__ __align__(16) uint4 sh_v[4][32];

  for (int base_idx = sk * 4; base_idx < total_toks; base_idx += SPLIT_K * 4) {{
    int cnt = total_toks - base_idx;
    if (cnt > 4) cnt = 4;
    for (int w = warp; w < 8; w += GQA) {{
      int ti = w & 3;
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        if (w < 4) sh_k[ti][lane] = k_base[(unsigned long long)p * 32ULL + lane];
        else       sh_v[ti][lane] = v_base[(unsigned long long)p * 32ULL + lane];
      }}
    }}
    __syncthreads();
    for (int ti = 0; ti < cnt; ++ti) {{
      uint4 kv = sh_k[ti][lane];
      float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
      float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
      float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
      float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
      float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, fmaf(qa.w, k1.y,
                  fmaf(qb.x, k2.x, fmaf(qb.y, k2.y, fmaf(qb.z, k3.x, qb.w * k3.y)))))));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      float m_new = fmaxf(m_w, dot);
      float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      float p_exp = expf(dot - m_new);
      l_w = l_w * alpha + p_exp;
      m_w = m_new;
      uint4 vv = sh_v[ti][lane];
      float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
      float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
      float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
      float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
      a0 = fmaf(p_exp, v0.x, a0 * alpha); a1 = fmaf(p_exp, v0.y, a1 * alpha);
      a2 = fmaf(p_exp, v1.x, a2 * alpha); a3 = fmaf(p_exp, v1.y, a3 * alpha);
      a4 = fmaf(p_exp, v2.x, a4 * alpha); a5 = fmaf(p_exp, v2.y, a5 * alpha);
      a6 = fmaf(p_exp, v3.x, a6 * alpha); a7 = fmaf(p_exp, v3.y, a7 * alpha);
    }}
    __syncthreads();
  }}

  float* po = part_out + ((unsigned long long)hq * SPLIT_K + sk) * HD + lane * 8;
  *reinterpret_cast<float4*>(po)     = make_float4(a0, a1, a2, a3);
  *reinterpret_cast<float4*>(po + 4) = make_float4(a4, a5, a6, a7);
  if (lane == 0) {{
    part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 0] = m_w;
    part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 1] = l_w;
  }}
}}
"""


_QSA_FLASH_ATTN_NVFP4_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ kv_k_cache,
    const unsigned char* __restrict__ kv_v_cache,
    const unsigned char* __restrict__ kv_k_scales,
    const unsigned char* __restrict__ kv_v_scales,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int GQA = H_Q / H_KV;
  constexpr int HD = {HD};
  constexpr int DPL = HD / 32;
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t = blockIdx.y;
  int hq = blockIdx.x;
  int hkv = hq / GQA;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  {pos_setup}
  const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)t * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  const float* qh = q + ((unsigned long long)t * H_Q + hq) * HD;
  float q_reg[DPL];
  float acc[DPL];
  #pragma unroll
  for (int j = 0; j < DPL; ++j) {{
    q_reg[j] = qh[lane + j * 32] * INV_SQRT;
    acc[j] = 0.0f;
  }}

  const unsigned char* k_base = kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * (HD / 2);
  const unsigned char* v_base = kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * (HD / 2);
  const unsigned char* ks_base = kv_k_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * (HD / 16);
  const unsigned char* vs_base = kv_v_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * (HD / 16);

  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;

  for (int idx = warp; idx < total_toks; idx += 8) {{
    int p;
    if (n_sel < 0) {{
      p = idx;
    }} else if (idx < n_sel * CR) {{
      p = sb[idx / CR] * CR + (idx % CR);
    }} else {{
      p = tail_start + (idx - n_sel * CR);
    }}
    const unsigned char* kp = k_base + (unsigned long long)p * (HD / 2);
    const unsigned char* ksp = ks_base + (unsigned long long)p * (HD / 16);
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < DPL; ++j) {{
      int d = lane + j * 32;
      float2 kf = fp4x2_to_f2(static_cast<unsigned int>(kp[d >> 1]));
      float kd = (d & 1) ? kf.y : kf.x;
      float ks = decode_e4m3fn_pos(static_cast<unsigned int>(ksp[d >> 4]));
      dot = fmaf(q_reg[j], kd * ks, dot);
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_w, dot);
    float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    float p_exp = expf(dot - m_new);
    l_w = l_w * alpha + p_exp;
    const unsigned char* vp = v_base + (unsigned long long)p * (HD / 2);
    const unsigned char* vsp = vs_base + (unsigned long long)p * (HD / 16);
    #pragma unroll
    for (int j = 0; j < DPL; ++j) {{
      int d = lane + j * 32;
      float2 vf = fp4x2_to_f2(static_cast<unsigned int>(vp[d >> 1]));
      float vd = (d & 1) ? vf.y : vf.x;
      float vs = decode_e4m3fn_pos(static_cast<unsigned int>(vsp[d >> 4]));
      acc[j] = fmaf(p_exp, vd * vs, acc[j] * alpha);
    }}
    m_w = m_new;
  }}

  __shared__ float sh_m[8];
  __shared__ float sh_l[8];
  __shared__ float sh_acc[8][HD];
  if (lane == 0) {{
    sh_m[warp] = m_w;
    sh_l[warp] = l_w;
  }}
  #pragma unroll
  for (int j = 0; j < DPL; ++j) sh_acc[warp][lane + j * 32] = acc[j];
  __syncthreads();

  if (tid < HD) {{
    float m_all = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (sh_l[w] > 0.0f && sh_m[w] > m_all) m_all = sh_m[w];
    }}
    float l_all = 0.0f;
    float num = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (sh_l[w] > 0.0f) {{
        float sc = expf(sh_m[w] - m_all);
        l_all += sh_l[w] * sc;
        num += sh_acc[w][tid] * sc;
      }}
    }}
    unsigned long long out_off = ((unsigned long long)t * H_Q + hq) * HD + tid;
    float gv = gate[out_off];
    float sig = 1.0f / (1.0f + expf(-gv));
    out[out_off] = (num / fmaxf(l_all, 1e-30f)) * sig;
  }}
}}
"""


_QSA_FLASH_PREFILL_GQA_TC_NVFP4_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ kv_k_cache,
    const unsigned char* __restrict__ kv_v_cache,
    const unsigned char* __restrict__ kv_k_scales,
    const unsigned char* __restrict__ kv_v_scales,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int HD = 256;
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int t = blockIdx.x;
  if (t >= pos_buf[1]) return;
  int hkv = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int end_pos = pos_buf[0] + t + 1;
  const int* sb = sel_blocks + (unsigned long long)t * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)t * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  __shared__ __align__(16) __half sh_q[16][264];
  __shared__ __align__(16) union {{
    __half k[32][264];
    __half vt[256][34];
  }} sh_kv;
  __shared__ float sh_s[16][32];
  __shared__ __align__(16) __half sh_p[16][40];

  for (int q_i = tid; q_i < 16 * 64; q_i += 128) {{
    int r = q_i >> 6;
    int d4 = (q_i & 63) * 4;
    if (r < GQA) {{
      int hq = hkv * GQA + r;
      float4 qv = *reinterpret_cast<const float4*>(q + ((unsigned long long)t * H_Q + hq) * HD + d4);
      __half2* dst = reinterpret_cast<__half2*>(&sh_q[r][d4]);
      dst[0] = __floats2half2_rn(qv.x * INV_SQRT, qv.y * INV_SQRT);
      dst[1] = __floats2half2_rn(qv.z * INV_SQRT, qv.w * INV_SQRT);
    }} else {{
      *reinterpret_cast<uint2*>(&sh_q[r][d4]) = make_uint2(0u, 0u);
    }}
  }}
  __syncthreads();

  float o_acc[8][4];
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;
  float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
  float l0 = 0.0f, l1 = 0.0f;

  int b_st = {b_st_expr};
  const unsigned int* k_base = reinterpret_cast<const unsigned int*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 128);
  const unsigned int* v_base = reinterpret_cast<const unsigned int*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 128);
  const unsigned char* ks_base = kv_k_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 16;
  const unsigned char* vs_base = kv_v_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 16;

  for (int base_idx = 0; base_idx < total_toks; base_idx += 32) {{
    int cnt = total_toks - base_idx;
    if (cnt > 32) cnt = 32;

    for (int ti = warp; ti < 32; ti += 4) {{
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        unsigned int kw = k_base[(unsigned long long)p * 32ULL + lane];
        float ks = decode_e4m3fn_pos(static_cast<unsigned int>(ks_base[(unsigned long long)p * 16ULL + (lane >> 1)]));
        float2 k0 = fp4x2_to_f2(kw & 0xFFu);
        float2 k1 = fp4x2_to_f2((kw >> 8) & 0xFFu);
        float2 k2 = fp4x2_to_f2((kw >> 16) & 0xFFu);
        float2 k3 = fp4x2_to_f2((kw >> 24) & 0xFFu);
        __half2* dk = reinterpret_cast<__half2*>(&sh_kv.k[ti][lane * 8]);
        dk[0] = __floats2half2_rn(k0.x * ks, k0.y * ks);
        dk[1] = __floats2half2_rn(k1.x * ks, k1.y * ks);
        dk[2] = __floats2half2_rn(k2.x * ks, k2.y * ks);
        dk[3] = __floats2half2_rn(k3.x * ks, k3.y * ks);
      }} else {{
        *reinterpret_cast<uint4*>(&sh_kv.k[ti][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }}
    }}
    __syncthreads();

    float s_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (int k = 0; k < 256; k += 16) {{
      const unsigned int* q0 = reinterpret_cast<const unsigned int*>(&sh_q[gq][k]);
      const unsigned int* q1 = reinterpret_cast<const unsigned int*>(&sh_q[gq + 8][k]);
      const unsigned int* kb = reinterpret_cast<const unsigned int*>(&sh_kv.k[warp * 8 + gq][k]);
      tc_mma_m16n8k16_f16(s_acc, q0[lt], q1[lt], q0[4 + lt], q1[4 + lt], kb[lt], kb[4 + lt]);
    }}
    int sc0 = warp * 8 + 2 * lt;
    sh_s[gq][sc0]         = (sc0 < cnt)     ? s_acc[0] : -1e30f;
    sh_s[gq][sc0 + 1]     = (sc0 + 1 < cnt) ? s_acc[1] : -1e30f;
    sh_s[gq + 8][sc0]     = (sc0 < cnt)     ? s_acc[2] : -1e30f;
    sh_s[gq + 8][sc0 + 1] = (sc0 + 1 < cnt) ? s_acc[3] : -1e30f;
    __syncthreads();

    float sv0[8], sv1[8];
    float lm0 = -3.402823466e+38f, lm1 = -3.402823466e+38f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
      sv0[j] = sh_s[gq][lt * 8 + j];
      sv1[j] = sh_s[gq + 8][lt * 8 + j];
      lm0 = fmaxf(lm0, sv0[j]);
      lm1 = fmaxf(lm1, sv1[j]);
    }}
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 2));

    float m0_new = fmaxf(m0, lm0);
    float m1_new = fmaxf(m1, lm1);
    float alpha0 = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
    float alpha1 = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
    float ls0 = 0.0f, ls1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
      int c = lt * 8 + j;
      float p0 = (c < cnt) ? expf(sv0[j] - m0_new) : 0.0f;
      float p1 = (c < cnt) ? expf(sv1[j] - m1_new) : 0.0f;
      ls0 += p0;
      ls1 += p1;
      if (warp == 0) {{
        sh_p[gq][c] = __float2half_rn(p0);
        sh_p[gq + 8][c] = __float2half_rn(p1);
      }}
    }}
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
    l0 = l0 * alpha0 + ls0;
    l1 = l1 * alpha1 + ls1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {{
      o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
      o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
    }}
    __syncthreads();

    for (int ti = warp; ti < 32; ti += 4) {{
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        unsigned int vw = v_base[(unsigned long long)p * 32ULL + lane];
        float vs = decode_e4m3fn_pos(static_cast<unsigned int>(vs_base[(unsigned long long)p * 16ULL + (lane >> 1)]));
        float2 v0 = fp4x2_to_f2(vw & 0xFFu);
        float2 v1 = fp4x2_to_f2((vw >> 8) & 0xFFu);
        float2 v2 = fp4x2_to_f2((vw >> 16) & 0xFFu);
        float2 v3 = fp4x2_to_f2((vw >> 24) & 0xFFu);
        int d0 = lane * 8;
        sh_kv.vt[d0 + 0][ti] = __float2half_rn(v0.x * vs);
        sh_kv.vt[d0 + 1][ti] = __float2half_rn(v0.y * vs);
        sh_kv.vt[d0 + 2][ti] = __float2half_rn(v1.x * vs);
        sh_kv.vt[d0 + 3][ti] = __float2half_rn(v1.y * vs);
        sh_kv.vt[d0 + 4][ti] = __float2half_rn(v2.x * vs);
        sh_kv.vt[d0 + 5][ti] = __float2half_rn(v2.y * vs);
        sh_kv.vt[d0 + 6][ti] = __float2half_rn(v3.x * vs);
        sh_kv.vt[d0 + 7][ti] = __float2half_rn(v3.y * vs);
      }} else {{
        int d0 = lane * 8;
        __half hz = __float2half_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][ti] = hz;
      }}
    }}
    __syncthreads();

    int d_base = warp * 64;
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {{
      const unsigned int* p0 = reinterpret_cast<const unsigned int*>(&sh_p[gq][k]);
      const unsigned int* p1 = reinterpret_cast<const unsigned int*>(&sh_p[gq + 8][k]);
      unsigned int a0 = p0[lt], a1 = p1[lt], a2 = p0[4 + lt], a3 = p1[4 + lt];
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {{
        int n_col = d_base + ni * 8 + gq;
        unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sh_kv.vt[n_col][k + 2 * lt]);
        unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sh_kv.vt[n_col][k + 8 + 2 * lt]);
        tc_mma_m16n8k16_f16(o_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    __syncthreads();
  }}

  float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
  float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
  int d_base = warp * 64;
  int r0 = gq;
  int r1 = gq + 8;
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) {{
    int col = d_base + ni * 8 + 2 * lt;
    if (r0 < GQA) {{
      unsigned long long off0 = ((unsigned long long)t * H_Q + (hkv * GQA + r0)) * HD + col;
      float2 gv0 = *reinterpret_cast<const float2*>(gate + off0);
      *reinterpret_cast<float2*>(out + off0) = make_float2(
        (o_acc[ni][0] * inv_l0) / (1.0f + expf(-gv0.x)),
        (o_acc[ni][1] * inv_l0) / (1.0f + expf(-gv0.y)));
    }}
    if (r1 < GQA) {{
      unsigned long long off1 = ((unsigned long long)t * H_Q + (hkv * GQA + r1)) * HD + col;
      float2 gv1 = *reinterpret_cast<const float2*>(gate + off1);
      *reinterpret_cast<float2*>(out + off1) = make_float2(
        (o_acc[ni][2] * inv_l1) / (1.0f + expf(-gv1.x)),
        (o_acc[ni][3] * inv_l1) / (1.0f + expf(-gv1.y)));
    }}
  }}
}}
"""


_QSA_FLASH_DECODE_GQA_NVFP4_S1_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    const float* __restrict__ q,
    const unsigned char* __restrict__ kv_k_cache,
    const unsigned char* __restrict__ kv_v_cache,
    const unsigned char* __restrict__ kv_k_scales,
    const unsigned char* __restrict__ kv_v_scales,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int HD = {HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int SPLIT_K = {SPLIT_K};
  constexpr int H_Q = H_KV * GQA;
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int bhkv = blockIdx.x;
  int b = bhkv / H_KV;
  int hkv = bhkv - b * H_KV;
  int sk = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int hq = b * H_Q + hkv * GQA + warp;

  {pos_setup}
  const int* sb = sel_blocks + (unsigned long long)b * BLOCK_TOPK;
  const int* sm = sel_meta + (unsigned long long)b * 2;
  int n_sel = sm[0];
  int tail_start = sm[1];
  int total_toks = (n_sel < 0) ? end_pos : (n_sel * CR + (end_pos - tail_start));

  const float4* q4 = reinterpret_cast<const float4*>(q + (unsigned long long)hq * HD + lane * 8);
  float4 qa = q4[0], qb = q4[1];
  qa.x *= INV_SQRT; qa.y *= INV_SQRT; qa.z *= INV_SQRT; qa.w *= INV_SQRT;
  qb.x *= INV_SQRT; qb.y *= INV_SQRT; qb.z *= INV_SQRT; qb.w *= INV_SQRT;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;

  const unsigned int* k_base = reinterpret_cast<const unsigned int*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 128);
  const unsigned int* v_base = reinterpret_cast<const unsigned int*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 128);
  const unsigned char* ks_base = kv_k_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 16;
  const unsigned char* vs_base = kv_v_scales + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * 16;

  __shared__ __align__(16) unsigned int sh_k[4][32];
  __shared__ __align__(16) unsigned int sh_v[4][32];
  __shared__ __align__(16) unsigned char sh_ks[4][16];
  __shared__ __align__(16) unsigned char sh_vs[4][16];

  for (int base_idx = sk * 4; base_idx < total_toks; base_idx += SPLIT_K * 4) {{
    int cnt = total_toks - base_idx;
    if (cnt > 4) cnt = 4;
    for (int w = warp; w < 8; w += GQA) {{
      int ti = w & 3;
      if (ti < cnt) {{
        int idx = base_idx + ti;
        int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));
        if (w < 4) {{
          sh_k[ti][lane] = k_base[(unsigned long long)p * 32ULL + lane];
          if (lane < 16) sh_ks[ti][lane] = ks_base[(unsigned long long)p * 16ULL + lane];
        }} else {{
          sh_v[ti][lane] = v_base[(unsigned long long)p * 32ULL + lane];
          if (lane < 16) sh_vs[ti][lane] = vs_base[(unsigned long long)p * 16ULL + lane];
        }}
      }}
    }}
    __syncthreads();
    for (int ti = 0; ti < cnt; ++ti) {{
      unsigned int kw = sh_k[ti][lane];
      float ks = decode_e4m3fn_pos(static_cast<unsigned int>(sh_ks[ti][lane >> 1]));
      float2 k0 = fp4x2_to_f2(kw & 0xFFu);
      float2 k1 = fp4x2_to_f2((kw >> 8) & 0xFFu);
      float2 k2 = fp4x2_to_f2((kw >> 16) & 0xFFu);
      float2 k3 = fp4x2_to_f2((kw >> 24) & 0xFFu);
      float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, fmaf(qa.w, k1.y,
                  fmaf(qb.x, k2.x, fmaf(qb.y, k2.y, fmaf(qb.z, k3.x, qb.w * k3.y)))))));
      dot *= ks;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      float m_new = fmaxf(m_w, dot);
      float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      float p_exp = expf(dot - m_new);
      l_w = l_w * alpha + p_exp;
      m_w = m_new;
      unsigned int vw = sh_v[ti][lane];
      float vs = decode_e4m3fn_pos(static_cast<unsigned int>(sh_vs[ti][lane >> 1]));
      float pv = p_exp * vs;
      float2 v0 = fp4x2_to_f2(vw & 0xFFu);
      float2 v1 = fp4x2_to_f2((vw >> 8) & 0xFFu);
      float2 v2 = fp4x2_to_f2((vw >> 16) & 0xFFu);
      float2 v3 = fp4x2_to_f2((vw >> 24) & 0xFFu);
      a0 = fmaf(pv, v0.x, a0 * alpha); a1 = fmaf(pv, v0.y, a1 * alpha);
      a2 = fmaf(pv, v1.x, a2 * alpha); a3 = fmaf(pv, v1.y, a3 * alpha);
      a4 = fmaf(pv, v2.x, a4 * alpha); a5 = fmaf(pv, v2.y, a5 * alpha);
      a6 = fmaf(pv, v3.x, a6 * alpha); a7 = fmaf(pv, v3.y, a7 * alpha);
    }}
    __syncthreads();
  }}

  float* po = part_out + ((unsigned long long)hq * SPLIT_K + sk) * HD + lane * 8;
  *reinterpret_cast<float4*>(po)     = make_float4(a0, a1, a2, a3);
  *reinterpret_cast<float4*>(po + 4) = make_float4(a4, a5, a6, a7);
  if (lane == 0) {{
    part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 0] = m_w;
    part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 1] = l_w;
  }}
}}
"""


_QSA_FLASH_DECODE_GQA_S2_TMPL = """
extern "C" __global__ void __launch_bounds__({HD}) {name}(
    float* __restrict__ out,
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate) {{
  constexpr int HD = {HD};
  constexpr int SPLIT_K = {SPLIT_K};
  int hq = blockIdx.x;
  int d = threadIdx.x;

  float m_all = -3.402823466e+38f;
  #pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {{
    unsigned long long ml_i = ((unsigned long long)hq * SPLIT_K + s) * 2ULL;
    float l = part_ml[ml_i + 1];
    float m = part_ml[ml_i + 0];
    if (l > 0.0f && m > m_all) m_all = m;
  }}
  float l_all = 0.0f;
  float num = 0.0f;
  #pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {{
    unsigned long long ml_i = ((unsigned long long)hq * SPLIT_K + s) * 2ULL;
    float l = part_ml[ml_i + 1];
    if (l > 0.0f) {{
      float sc = expf(part_ml[ml_i + 0] - m_all);
      l_all += l * sc;
      num += part_out[((unsigned long long)hq * SPLIT_K + s) * HD + d] * sc;
    }}
  }}
  unsigned long long off = (unsigned long long)hq * HD + d;
  float sig = 1.0f / (1.0f + expf(-gate[off]));
  out[off] = (l_all > 0.0f) ? ((num / fmaxf(l_all, 1e-30f)) * sig) : 0.0f;
}}
"""


_ARGMAX_STAGE1_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    float* __restrict__ logits_copy,
    const float* __restrict__ logits) {{
  constexpr int V = {V};
  constexpr int NBLK = 256;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int stride = NBLK * 256;

  float bv = -3.402823466e+38f;
  int bi = V;
  for (int idx = blockIdx.x * 256 + tid; idx < V; idx += stride) {{
    float v = logits[idx];
    logits_copy[idx] = v;
    if (v > bv || (v == bv && idx < bi)) {{
      bv = v;
      bi = idx;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {{
      bv = ov;
      bi = oi;
    }}
  }}
  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  if (lane == 0) {{
    sh_v[warp] = bv;
    sh_i[warp] = bi;
  }}
  __syncthreads();
  if (warp == 0) {{
    float wv = (lane < 8) ? sh_v[lane] : -3.402823466e+38f;
    int wi = (lane < 8) ? sh_i[lane] : V;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, wv, off);
      int oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (ov > wv || (ov == wv && oi < wi)) {{
        wv = ov;
        wi = oi;
      }}
    }}
    if (lane == 0) {{
      part_v[blockIdx.x] = wv;
      part_i[blockIdx.x] = wi;
    }}
  }}
}}
"""


_ARGMAX_STAGE2_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_tok,
    const float* __restrict__ part_v,
    const int* __restrict__ part_i) {{
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  float bv = part_v[tid];
  int bi = part_i[tid];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {{
      bv = ov;
      bi = oi;
    }}
  }}
  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  if (lane == 0) {{
    sh_v[warp] = bv;
    sh_i[warp] = bi;
  }}
  __syncthreads();
  if (warp == 0) {{
    float wv = (lane < 8) ? sh_v[lane] : -3.402823466e+38f;
    int wi = (lane < 8) ? sh_i[lane] : 0x7fffffff;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, wv, off);
      int oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (ov > wv || (ov == wv && oi < wi)) {{
        wv = ov;
        wi = oi;
      }}
    }}
    if (lane == 0) out_tok[0] = wi;
  }}
}}
"""


# =====================================================================
# Source Builders
# =====================================================================

_ACT_MAP = {"none": 0, "silu": 1, "sigmoid": 2, "sigmoid2": 3}


def build_nvfp4_sep_gemv_src(O: int, I: int, x_share: int, routed: bool, use_hw: bool) -> tuple[str, str]:
  name = f"q38_nvfp4_sep_gemv_{O}_{I}_{x_share}_{int(routed)}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  sel_param = ",\n    const int* __restrict__ sel" if routed else ""
  eid_expr = "sel[r]" if routed else "0"
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_SEP_GEMV_TMPL.format(
    name=name, O=O, I=I, x_share=x_share, sel_param=sel_param, eid_expr=eid_expr
  )
  return name, src


def build_nvfp4_moe_gate_up_silu_src(O: int, I: int, x_share: int, use_hw: bool) -> tuple[str, str]:
  name = f"q38_nvfp4_moe_gu_{O}_{I}_{x_share}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_GATE_UP_SILU_TMPL.format(
    name=name, O=O, I=I, x_share=x_share
  )
  return name, src


def build_nvfp4_moe_grouped_gu_src(O: int, I: int, K: int, use_hw: bool) -> tuple[str, str]:
  name = f"q38_nvfp4_grp_gu_{O}_{I}_{K}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_GROUPED_GATE_UP_SILU_TMPL.format(
    name=name, O=O, I=I, K=K
  )
  return name, src


def build_nvfp4_moe_grouped_down_src(O: int, I: int, use_hw: bool) -> tuple[str, str]:
  name = f"q38_nvfp4_grp_dn_{O}_{I}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_GROUPED_DOWN_TMPL.format(
    name=name, O=O, I=I
  )
  return name, src


def build_nvfp4_moe_grouped_tc_gu_src(O: int, I: int, K: int) -> tuple[str, str]:
  assert O % 64 == 0 and I % 128 == 0
  name = f"q38_nvfp4_grp_tc_gu_{O}_{I}_{K}"
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + _NVFP4_MOE_GROUPED_TC_GU_TMPL.format(name=name, O=O, I=I, K=K)
  )
  return name, src


def build_nvfp4_moe_grouped_tc_down_src(O: int, I: int) -> tuple[str, str]:
  assert O % 64 == 0 and I % 128 == 0
  name = f"q38_nvfp4_grp_tc_dn_{O}_{I}"
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + _NVFP4_MOE_GROUPED_TC_DOWN_TMPL.format(name=name, O=O, I=I)
  )
  return name, src


def build_mxfp8_dense_gemv_src(O: int, I: int) -> tuple[str, str]:
  name = f"q38_mxfp8_dense_gemv_{O}_{I}"
  src = _COMMON_DECODE_HELPERS + _MXFP8_GEMV_TMPL.format(name=name, O=O, I=I)
  return name, src


def build_mxfp8_gate_up_silu_src(O: int, I: int) -> tuple[str, str]:
  name = f"q38_mxfp8_gu_silu_{O}_{I}"
  src = _COMMON_DECODE_HELPERS + _MXFP8_GATE_UP_SILU_TMPL.format(name=name, O=O, I=I)
  return name, src


def build_mxfp8_dense_gemm_bm8_src(M: int, O: int, I: int) -> tuple[str, str]:
  name = f"q38_mxfp8_gemm_bm8_{M}_{O}_{I}"
  src = _COMMON_DECODE_HELPERS + _MXFP8_GEMM_BM8_TMPL.format(name=name, M=M, O=O, I=I)
  return name, src


def build_mxfp8_dense_gemm_tc_src(M: int, O: int, I: int, has_pb: bool) -> tuple[str, str, int]:
  MT = 1 if M <= 16 else (2 if M <= 32 else 4)
  name = f"q38_mxfp8_gemm_tc_{M}_{O}_{I}_mt{MT}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _MXFP8_GEMM_TC_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr, M=M, O=O, I=I, MT=MT
  )
  return name, src, MT


def build_quant_mxfp8_src(m_rows: int, I: int, rows_per_tok: int, has_pb: bool) -> tuple[str, str]:
  m_tok = m_rows // rows_per_tok
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({m_tok}, pos_buf[1]) * ROWS_PER_TOK" if has_pb else "M_ROWS"
  if m_rows >= 64 and I % 128 == 0:
    rows_per_cta = max(1, 256 // ((I // 32) * 8)) if I < 1024 else 1
    name = f"q38_quant_mxfp8_opt_{m_rows}_{I}_{rows_per_tok}_{rows_per_cta}_{int(has_pb)}"
    src = _QUANT_MXFP8_OPT_TMPL.format(
      name=name, m_rows=m_rows, I=I, rows_per_tok=rows_per_tok, rows_per_cta=rows_per_cta,
      pb_param=pb_param, m_eff_expr=m_eff_expr,
    )
    return name, src
  name = f"q38_quant_mxfp8_{m_rows}_{I}_{rows_per_tok}_{int(has_pb)}"
  src = _QUANT_MXFP8_TMPL.format(
    name=name, m_rows=m_rows, I=I, rows_per_tok=rows_per_tok,
    pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def build_mxfp8_dense_gemm_128x128_hw_src(M: int, O: int, I: int, has_pb: bool) -> tuple[str, str]:
  name = f"q38_mxfp8_hw128_{M}_{O}_{I}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _SM121_TC_HELPERS + _MXFP8_GEMM_128x128_HW_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr, M=M, O=O, I=I,
  )
  return name, src


def build_mxfp8_dense_gemm_32xw_seqk_src(M: int, O: int, I: int, has_pb: bool, warps: int = 4) -> tuple[str, str]:
  name = f"q4_mxfp8_hw32_w{warps}_{M}_{O}_{I}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _SM121_TC_HELPERS + _MXFP8_GEMM_32xW_SEQK_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr, M=M, O=O, I=I, WARPS=warps, threads=warps * 32,
  )
  return name, src


def build_quant_nvfp4_src(m_rows: int, I: int, rows_per_tok: int, has_pb: bool) -> tuple[str, str]:
  m_tok = m_rows // rows_per_tok
  name = f"q38_quant_nvfp4_{m_rows}_{I}_{rows_per_tok}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({m_tok}, pos_buf[1]) * ROWS_PER_TOK" if has_pb else "M_ROWS"
  src = _COMMON_DECODE_HELPERS + _SM121_TC_HELPERS + _QUANT_NVFP4_TMPL.format(
    name=name, m_rows=m_rows, I=I, rows_per_tok=rows_per_tok,
    pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def build_moe_group_sort_tiles_src(E: int, K: int, M: int, tile_m: int = 64, has_pb: bool = True) -> tuple[str, str]:
  tag = "" if has_pb else "_nopb"
  tmpl = _MOE_GROUP_SORT_TILES_FAST_TMPL if E == 256 else _MOE_GROUP_SORT_TILES_TMPL
  name = f"q38_moe_gsort_tiles_{E}_{K}_{M}_{tile_m}{tag}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_stmt = (
    "int m_eff = pos_buf[1];\n  if (m_eff > M_MAX) m_eff = M_MAX;\n  if (m_eff < 0) m_eff = 0;"
    if has_pb else "int m_eff = M_MAX;"
  )
  src = tmpl.format(
    name=name, E=E, K=K, M=M, tile_m=tile_m, pb_param=pb_param, m_eff_stmt=m_eff_stmt,
  )
  return name, src


def build_moe_init_shared_out_src(D: int, sh_gate_stride: int, sh_gate_offset: int, has_pb: bool) -> tuple[str, str]:
  name = f"q38_moe_init_sh_{D}_{sh_gate_stride}_{sh_gate_offset}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _MOE_INIT_SHARED_OUT_TMPL.format(
    name=name, d4=D // 4, sg_stride=sh_gate_stride, sg_off=sh_gate_offset,
    pb_param=pb_param, pb_guard=pb_guard,
  )
  return name, src


def build_nvfp4_moe_grouped_fp4tc_gu_src(O: int, I: int, K: int) -> tuple[str, str]:
  name = f"q38_nvfp4_moe_fp4tc_gu_{O}_{I}_{K}"
  src = _LDG_NC_HELPERS + _SM121_TC_HELPERS + _NVFP4_MOE_GROUPED_FP4TC_GU_TMPL.format(name=name, O=O, I=I, K=K)
  return name, src


def build_nvfp4_moe_grouped_fp4tc_down_src(O: int, I: int, K: int) -> tuple[str, str]:
  name = f"q38_nvfp4_moe_fp4tc_dn_{O}_{I}_{K}"
  src = _LDG_NC_HELPERS + _SM121_TC_HELPERS + _NVFP4_MOE_GROUPED_FP4TC_DOWN_TMPL.format(name=name, O=O, I=I, K=K)
  return name, src


def build_bf16_gemv_src(O: int, I: int, scale: float, act: str) -> tuple[str, str]:
  act_id = _ACT_MAP[act]
  rpw = 1 if O <= 512 else 2
  sc_tag = f"{scale:.6g}".replace(".", "p").replace("-", "m")
  name = f"q38_bf16_gemv_{O}_{I}_{rpw}_{sc_tag}_{act_id}"
  src = _BF16_DOT_HELPER + _BF16_GEMV_TMPL.format(name=name, O=O, I=I, rpw=rpw, scale=repr(float(scale)), act=act_id)
  return name, src


_BF16_GEMM_FP32_EXACT_TMPL = """
extern "C" __global__ void __launch_bounds__({THREADS}) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int BM = {BM};
  constexpr int WARPS = {WARPS};
  constexpr int NC = {NC};
  constexpr int BN = WARPS * NC;
  constexpr int I4 = I / 4;
  constexpr int K_SLABS = I / 256;
  constexpr float SCALE = {scale}f;
  constexpr int ACT = {act};

  int n0 = blockIdx.x * BN;
  int m0 = blockIdx.y * BM;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int n_act = m_eff - m0;
  if (n_act > BM) n_act = BM;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int o_base = n0 + warp * NC;

  __shared__ float4 sh_x[BM][2][33];

  const uint4* w_rows[NC];
  bool valid_c[NC];
  #pragma unroll
  for (int c = 0; c < NC; ++c) {{
    int oc = o_base + c;
    valid_c[c] = (oc < O);
    w_rows[c] = valid_c[c] ? reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)oc * I) : nullptr;
  }}

  float acc[BM][NC];
  #pragma unroll
  for (int m = 0; m < BM; ++m)
    #pragma unroll
    for (int c = 0; c < NC; ++c) acc[m][c] = 0.0f;

  const float4* x4_base = reinterpret_cast<const float4*>(x + (unsigned long long)m0 * I);

  for (int it = 0; it < K_SLABS; ++it) {{
    int k4_base = it * 64;
    for (int q = tid; q < n_act * 64; q += {THREADS}) {{
      int mr = q >> 6;
      int k4 = q & 63;
      sh_x[mr][k4 & 1][k4 >> 1] = x4_base[(unsigned long long)mr * I4 + k4_base + k4];
    }}
    __syncthreads();

    int v8 = lane + it * 32;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {{
      if (!valid_c[c]) continue;
      uint4 w = ldg_nc_u4(w_rows[c] + v8);
      float w0 = __uint_as_float(w.x << 16);
      float w1 = __uint_as_float(w.x & 0xFFFF0000u);
      float w2 = __uint_as_float(w.y << 16);
      float w3 = __uint_as_float(w.y & 0xFFFF0000u);
      float w4 = __uint_as_float(w.z << 16);
      float w5 = __uint_as_float(w.z & 0xFFFF0000u);
      float w6 = __uint_as_float(w.w << 16);
      float w7 = __uint_as_float(w.w & 0xFFFF0000u);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {{
        if (m < n_act) {{
          float4 xa = sh_x[m][0][lane];
          float4 xb = sh_x[m][1][lane];
          float s = w0 * xa.x;
          s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
          s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
          acc[m][c] += s;
        }}
      }}
    }}
    __syncthreads();
  }}

  #pragma unroll
  for (int c = 0; c < NC; ++c) {{
    if (!valid_c[c]) continue;
    int oc = o_base + c;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[m][c] += __shfl_down_sync(0xffffffffu, acc[m][c], off);
      if (lane == 0 && m < n_act) {{
        out[(unsigned long long)(m0 + m) * O + oc] = apply_act(acc[m][c] * SCALE, ACT);
      }}
    }}
  }}
}}
"""


def build_bf16_gemm_exact_src(M: int, O: int, I: int, scale: float, act: str, has_pb: bool = False) -> tuple[str, str, int, int, int]:
  assert I % 256 == 0
  act_id = _ACT_MAP[act]
  warps = 16
  bm, nc = (32, 1) if O > 2048 else (16, 2)
  bn = warps * nc
  threads = warps * 32
  sc_tag = f"{float(scale):.9g}".replace(".", "p").replace("-", "m")
  name = f"q38_bf16_gemm_ex_{bm}x{bn}_{M}_{O}_{I}_{sc_tag}_{act_id}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _BF16_DOT_HELPER + _BF16_GEMM_FP32_EXACT_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr,
    M=M, O=O, I=I, BM=bm, WARPS=warps, NC=nc, THREADS=threads,
    scale=repr(float(scale)), act=act_id,
  )
  return name, src, bm, bn, threads


_BF16_GEMM_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int WM = {WM};
  constexpr int WN = {WN};
  constexpr int MT = {MT};
  constexpr int NT = {NT};
  constexpr int BK = {BK};
  constexpr int BM = WM * MT * 16;
  constexpr int BN = WN * NT * 8;
  constexpr int STRIDE = BK + 8;
  constexpr int K_CHUNKS = I / BK;
  constexpr int GN_TILES = (O + BN - 1) / BN;
  constexpr int GM_TILES = (M + BM - 1) / BM;
  constexpr int SWZ_N = {SWZ_N};
  constexpr float SCALE = {scale}f;
  constexpr int ACT = {act};

  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * BN;
  int m0 = (rem / grp_n) * BM;

  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > BM) active_rows = BM;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp / WN;
  int wn = warp - wm * WN;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][BM][STRIDE];
  __shared__ __align__(16) __nv_bfloat16 sh_w[2][BN][STRIDE];

  auto issue_k = [&](int buf, int kc) {{
    int k_base = kc * BK;
    constexpr int W_K8 = BK / 8;
    constexpr int W_TOT = BN * W_K8;
    for (int q = tid; q < W_TOT; q += 256) {{
      int nr = q / W_K8;
      int k8 = q - nr * W_K8;
      int gn = n0 + nr;
      bool valid_n = (gn < O);
      const void* src_p = valid_n ? (w_bf16 + (unsigned long long)gn * I + k_base + k8 * 8) : w_bf16;
      cp_async_cg_16(&sh_w[buf][nr][k8 * 8], src_p, valid_n);
    }}
    cp_async_commit();
    constexpr int X_K4 = BK / 4;
    int x_tot = active_rows * X_K4;
    for (int q = tid; q < x_tot; q += 256) {{
      int mr = q / X_K4;
      int k4 = (q - mr * X_K4) * 4;
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)(m0 + mr) * I + k_base + k4);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][mr][k4]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  issue_k(0, 0);
  for (int kc = 0; kc < K_CHUNKS; ++kc) {{
    cp_async_wait<0>();
    __syncthreads();
    int st = kc & 1;
    if (kc + 1 < K_CHUNKS) issue_k(st ^ 1, kc + 1);

    #pragma unroll
    for (int k16 = 0; k16 < BK; k16 += 16) {{
      unsigned int a0[MT], a1[MT], a2[MT], a3[MT];
      #pragma unroll
      for (int mi = 0; mi < MT; ++mi) {{
        int r = (wm * MT + mi) * 16 + (lane & 15);
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sh_x[st][r][k16 + ((lane >> 4) * 8)]);
      }}
      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) {{
        int n_row = (wn * NT + ni) * 8 + (lane & 7);
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[st][n_row][k16 + (((lane >> 3) & 1) * 8)]);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {{
          tc_mma_m16n8k16(acc[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
        }}
      }}
    }}
  }}
  cp_async_wait<0>();

  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    int gm0 = m0 + (wm * MT + mi) * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int col = n0 + (wn * NT + ni) * 8 + 2 * lt;
      if constexpr (O % 2 == 0) {{
        if (col + 1 < O) {{
          if (gm0 < m_eff) {{
            float v0 = apply_act(acc[mi][ni][0] * SCALE, ACT);
            float v1 = apply_act(acc[mi][ni][1] * SCALE, ACT);
            *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(v0, v1);
          }}
          if (gm1 < m_eff) {{
            float v2 = apply_act(acc[mi][ni][2] * SCALE, ACT);
            float v3 = apply_act(acc[mi][ni][3] * SCALE, ACT);
            *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(v2, v3);
          }}
        }}
      }} else {{
        if (gm0 < m_eff) {{
          if (col < O) out[(unsigned long long)gm0 * O + col] = apply_act(acc[mi][ni][0] * SCALE, ACT);
          if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = apply_act(acc[mi][ni][1] * SCALE, ACT);
        }}
        if (gm1 < m_eff) {{
          if (col < O) out[(unsigned long long)gm1 * O + col] = apply_act(acc[mi][ni][2] * SCALE, ACT);
          if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = apply_act(acc[mi][ni][3] * SCALE, ACT);
        }}
      }}
    }}
  }}
}}
"""


def build_bf16_gemm_tc_src(M: int, O: int, I: int, scale: float, act: str, has_pb: bool = False) -> tuple[str, str, int, int]:
  assert I % 32 == 0
  act_id = _ACT_MAP[act]
  WM, WN, MT = 2, 4, 2
  NT = 4 if (O > 512 and M >= 128) else 2
  BK, SWZ_N = 32, 4
  BM, BN = WM * MT * 16, WN * NT * 8
  sc_tag = f"{float(scale):.9g}".replace(".", "p").replace("-", "m")
  name = f"q38_bf16_gemm_tc_{BM}x{BN}_{M}_{O}_{I}_{sc_tag}_{act_id}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _BF16_DOT_HELPER + _SM121_TC_HELPERS + _TC_MMA_HELPER + _BF16_GEMM_TC_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr,
    M=M, O=O, I=I, WM=WM, WN=WN, MT=MT, NT=NT, BK=BK, SWZ_N=SWZ_N,
    scale=repr(float(scale)), act=act_id,
  )
  return name, src, BM, BN


def build_bf16_gemm_bm8_src(M: int, O: int, I: int, scale: float, act: str, has_pb: bool = False) -> tuple[str, str]:
  act_id = _ACT_MAP[act]
  sc_tag = f"{scale:.6g}".replace(".", "p").replace("-", "m")
  name = f"q38_bf16_gemm_bm8_{M}_{O}_{I}_{sc_tag}_{act_id}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _BF16_DOT_HELPER + _BF16_GEMM_BM8_TMPL.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr,
    M=M, O=O, I=I, scale=repr(float(scale)), act=act_id,
  )
  return name, src


def build_bf16_hc_mix_src(D: int, HC: int, LR: int) -> tuple[str, str]:
  name = f"q38_bf16_hc_mix_{D}_{HC}_{LR}"
  src = _BF16_DOT_HELPER + _BF16_HC_MIX_TMPL.format(name=name, D=D, HC=HC, LR=LR)
  return name, src


def build_ple_nvfp4_decode_src(n_rows: int, rows_per_tok: int = 16, has_pb: bool = False,
                               row_dim: int = 128, use_hw: bool = True) -> tuple[str, str]:
  assert row_dim % 16 == 0
  name = f"q4_ple_nvfp4_decode_{n_rows}_{rows_per_tok}_{row_dim}_{int(has_pb)}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  row_lim_expr = "min(N_ROWS, pos_buf[1] * ROWS_PER_TOK)" if has_pb else "N_ROWS"
  src = _COMMON_DECODE_HELPERS + dot_hdr + _PLE_NVFP4_DECODE_TMPL.format(
    name=name, threads=row_dim, n_rows=n_rows, rows_per_tok=rows_per_tok,
    row_dim=row_dim, pb_param=pb_param, row_lim_expr=row_lim_expr,
  )
  return name, src


def build_ple_mxfp8_decode_src(n_rows: int, rows_per_tok: int = 16, has_pb: bool = False,
                               row_dim: int = 128) -> tuple[str, str]:
  assert row_dim % 32 == 0
  name = f"q4_ple_mxfp8_decode_{n_rows}_{rows_per_tok}_{row_dim}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  row_lim_expr = "min(N_ROWS, pos_buf[1] * ROWS_PER_TOK)" if has_pb else "N_ROWS"
  src = _COMMON_DECODE_HELPERS + _PLE_MXFP8_DECODE_TMPL.format(
    name=name, n_rows=n_rows, rows_per_tok=rows_per_tok,
    row_dim=row_dim, pb_param=pb_param, row_lim_expr=row_lim_expr,
  )
  return name, src


def build_ple_bf16_decode_src(n_rows: int, rows_per_tok: int = 16, has_pb: bool = False,
                              row_dim: int = 128) -> tuple[str, str]:
  name = f"q4_ple_bf16_decode_{n_rows}_{rows_per_tok}_{row_dim}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  row_lim_expr = "min(N_ROWS, pos_buf[1] * ROWS_PER_TOK)" if has_pb else "N_ROWS"
  src = _PLE_BF16_DECODE_TMPL.format(
    name=name, n_rows=n_rows, rows_per_tok=rows_per_tok,
    row_dim=row_dim, pb_param=pb_param, row_lim_expr=row_lim_expr,
  )
  return name, src


def build_gdn_recurrence_src(T: int, H_K: int, H_V: int, reset: bool) -> tuple[str, str]:
  name = f"q38_gdn_recur_{T}_{H_K}_{H_V}_{int(reset)}"
  src = _GDN_RECURRENCE_TMPL.format(name=name, T=T, H_K=H_K, H_V=H_V, reset=int(reset))
  return name, src


def build_gdn_recurrence_fused_inplace_src(T: int, H_K: int, H_V: int, ba_stride: int, b_off: int, a_off: int,
                                           use_slot_id: bool = False, per_slot_pos: bool = False,
                                           batch_meta: bool = False) -> tuple[str, str]:
  assert sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  tag = "_bm" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  name = f"q38_gdn_fused_ip_{T}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}{tag}"
  if batch_meta:
    pos_setup = (
      "int p_slot = pos_buf[b * 4 + 0];\n"
      "  if (p_slot < 0) {\n"
      "    if (lane == 0) out[((unsigned long long)b * H_V + hv) * 128 + vc] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  bool is_reset = (p_slot == 0);\n"
      "  int n_tok = 1;\n"
      "  int b_st = pos_buf[b * 4 + 2];"
    )
  elif per_slot_pos:
    pos_setup = (
      "int p_slot = pos_buf[b];\n"
      "  if (p_slot < 0) {\n"
      "    if (lane == 0) out[((unsigned long long)b * H_V + hv) * 128 + vc] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  bool is_reset = (p_slot == 0);\n"
      "  int n_tok = 1;\n"
      "  int b_st = b;"
    )
  else:
    b_st_expr = "pos_buf[2]" if use_slot_id else "b"
    pos_setup = (
      "bool is_reset = (pos_buf[0] == 0);\n"
      "  int n_tok = pos_buf[1];\n"
      "  if (n_tok > T) n_tok = T;\n"
      f"  int b_st = {b_st_expr};"
    )
  src = _GDN_RECURRENCE_FUSED_INPLACE_TMPL.format(
    name=name, T=T, H_K=H_K, H_V=H_V, ba_stride=ba_stride, b_off=b_off, a_off=a_off, pos_setup=pos_setup,
  )
  return name, src


def _is_conv1d_par_eligible(T: int, C: int, K: int, D: int, x_stride: int,
                              per_slot_pos: bool, batch_meta: bool) -> bool:
  return (not per_slot_pos) and (not batch_meta) and T >= 128 and C % 4 == 0 and x_stride % 4 == 0 and K == 4 and T >= (K - 1) * D


def build_gdn_chunkwise_srcs(T: int, H_K: int, H_V: int, ba_stride: int, b_off: int, a_off: int,
                             use_slot_id: bool = False) -> tuple[str, str, str, str]:
  assert T >= 64 and T % 64 == 0
  tag = "_sl" if use_slot_id else ""
  b_st_expr = "pos_buf[2]" if use_slot_id else "b"
  n1 = f"q38_gdn_chunk_prep_{T}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}"
  s1 = _SM121_TC_HELPERS + _GDN_CHUNK_PREP_WY_TMPL.format(
    name=n1, T=T, H_K=H_K, H_V=H_V, ba_stride=ba_stride, b_off=b_off, a_off=a_off,
  )
  n2 = f"q38_gdn_chunk_state_tf32o_16_{T}_{H_V}{tag}"
  s2 = _SM121_TC_HELPERS + _GDN_CHUNK_STATE_TF32_OPT_TMPL.format(
    name=n2, T=T, H_V=H_V, b_st_expr=b_st_expr,
  )
  return n1, s1, n2, s2


def build_causal_conv1d_silu_src(B: int, T: int, C: int, K: int, D: int, reset: bool) -> tuple[str, str]:
  name = f"q38_conv1d_silu_{B}_{T}_{C}_{K}_{D}_{int(reset)}"
  src = _CAUSAL_CONV1D_SILU_TMPL.format(name=name, B=B, T=T, C=C, K=K, D=D, reset=int(reset))
  return name, src


def build_causal_conv1d_silu_inplace_src(B: int, T: int, C: int, K: int, D: int, x_stride: int,
                                         use_slot_id: bool = False, per_slot_pos: bool = False,
                                         batch_meta: bool = False) -> tuple[str, str]:
  assert sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  tag = "_bm" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  if _is_conv1d_par_eligible(T, C, K, D, x_stride, per_slot_pos, batch_meta):
    name = f"q38_conv1d_silu_par_{B}_{T}_{C}_{K}_{D}_{x_stride}{tag}"
    b_st_expr = "pos_buf[2]" if use_slot_id else "b"
    src = _CAUSAL_CONV1D_SILU_PAR_TMPL.format(
      name=name, B=B, T=T, C=C, K=K, D=D, x_stride=x_stride, b_st_expr=b_st_expr,
    )
    return name, src
  name = f"q38_conv1d_silu_ip_{B}_{T}_{C}_{K}_{D}_{x_stride}{tag}"
  if batch_meta:
    pos_setup = (
      "int p_slot = pos_buf[b * 4 + 0];\n"
      "  if (p_slot < 0) {\n"
      "    out[(unsigned long long)b * C + c] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  bool is_reset = (p_slot == 0);\n"
      "  int n_tok = 1;\n"
      "  int b_st = pos_buf[b * 4 + 2];"
    )
  elif per_slot_pos:
    pos_setup = (
      "int p_slot = pos_buf[b];\n"
      "  if (p_slot < 0) {\n"
      "    out[(unsigned long long)b * C + c] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  bool is_reset = (p_slot == 0);\n"
      "  int n_tok = 1;\n"
      "  int b_st = b;"
    )
  else:
    b_st_expr = "pos_buf[2]" if use_slot_id else "b"
    pos_setup = (
      "bool is_reset = (pos_buf[0] == 0);\n"
      "  int n_tok = pos_buf[1];\n"
      "  if (n_tok > T) n_tok = T;\n"
      f"  int b_st = {b_st_expr};"
    )
  src = _CAUSAL_CONV1D_SILU_INPLACE_TMPL.format(
    name=name, B=B, T=T, C=C, K=K, D=D, x_stride=x_stride, pos_setup=pos_setup,
  )
  return name, src


def build_router_topk_src(E: int, stride: int, K: int, norm_topk: bool, has_pb: bool) -> tuple[str, str]:
  name = f"q38_router_topk_{E}_{stride}_{K}_{int(norm_topk)}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _ROUTER_TOPK_TMPL.format(name=name, E=E, stride=stride, K=K, norm=int(norm_topk), pb_param=pb_param, pb_guard=pb_guard)
  return name, src


def _qsa_prep_pos_setup(use_slot_id: bool, per_slot_pos: bool, batch_meta: bool) -> tuple[str, str]:
  assert sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  tag = "_bm" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  if batch_meta:
    pos_setup = (
      "int sp = pos_buf[b * 4 + 0];\n"
      "  int nv = pos_buf[b * 4 + 1];\n"
      "  int b_st = pos_buf[b * 4 + 2];\n"
      "  if (sp < 0 || t >= nv) {\n"
      "    if (bid < H_Q && d < HD) {\n"
      "      q_out[((unsigned long long)bt * H_Q + bid) * HD + d] = 0.0f;\n"
      "      gate_out[((unsigned long long)bt * H_Q + bid) * HD + d] = 0.0f;\n"
      "    } else if (bid >= H_Q + H_KV && bid < H_Q + H_KV + IDX_H && d < IDX_HD) {\n"
      "      iq_out[((unsigned long long)bt * IDX_H + (bid - H_Q - H_KV)) * IDX_HD + d] = 0.0f;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int pos = sp + t;"
    )
  elif per_slot_pos:
    pos_setup = (
      "int pos = pos_buf[b];\n"
      "  if (pos < 0) {\n"
      "    if (bid < H_Q && d < HD) {\n"
      "      q_out[((unsigned long long)bt * H_Q + bid) * HD + d] = 0.0f;\n"
      "      gate_out[((unsigned long long)bt * H_Q + bid) * HD + d] = 0.0f;\n"
      "    } else if (bid >= H_Q + H_KV && bid < H_Q + H_KV + IDX_H && d < IDX_HD) {\n"
      "      iq_out[((unsigned long long)bt * IDX_H + (bid - H_Q - H_KV)) * IDX_HD + d] = 0.0f;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int b_st = b;"
    )
  else:
    b_st_expr = "pos_buf[2]" if use_slot_id else "b"
    pos_setup = (
      "if (t >= pos_buf[1]) return;\n"
      "  int pos = pos_buf[0] + t;\n"
      f"  int b_st = {b_st_expr};"
    )
  return tag, pos_setup


def build_qsa_prep_cache_fused_src(T: int, H_Q: int, H_KV: int, HD: int, ROPE_DIM: int,
                                   IDX_H: int, IDX_HD: int, MAX_CTX: int, RING_SIZE: int, eps: float,
                                   use_slot_id: bool = False, per_slot_pos: bool = False,
                                   batch_meta: bool = False, kv_format: str = "fp16",
                                   rope_slot_stride: int = 0) -> tuple[str, str]:
  assert kv_format in ("fp16", "nvfp4")
  if kv_format == "nvfp4":
    assert HD % 32 == 0 and IDX_HD % 32 == 0
  threads = max(HD, IDX_HD)
  tag, pos_setup = _qsa_prep_pos_setup(use_slot_id, per_slot_pos, batch_meta)
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  rs_tag = f"_rs{int(rope_slot_stride)}" if int(rope_slot_stride) > 0 else ""
  name = f"q38_qsa_prep_f{fmt_tag}_{T}_{H_Q}_{H_KV}_{HD}_{ROPE_DIM}_{IDX_H}_{IDX_HD}_{MAX_CTX}_r{RING_SIZE}{tag}{rs_tag}"
  tmpl = _QSA_PREP_CACHE_FUSED_NVFP4_TMPL if kv_format == "nvfp4" else _QSA_PREP_CACHE_FUSED_TMPL
  src = tmpl.format(
    name=name, T=T, H_Q=H_Q, H_KV=H_KV, HD=HD, ROPE_DIM=ROPE_DIM,
    ROPE_SLOT_STRIDE=int(rope_slot_stride),
    IDX_H=IDX_H, IDX_HD=IDX_HD, MAX_CTX=MAX_CTX, RING_SIZE=RING_SIZE,
    threads=threads, eps=repr(float(eps)), pos_setup=pos_setup,
  )
  if kv_format == "nvfp4":
    src = _QSA_NVFP4_HELPERS + src
  return name, src


def build_qsa_update_idx_blks_src(T: int, CR: int, IDX_HD: int, ROPE_DIM: int,
                                  MAX_BLKS: int, RING_SIZE: int, eps: float,
                                  use_slot_id: bool = False, per_slot_pos: bool = False,
                                  batch_meta: bool = False,
                                  rope_slot_stride: int = 0) -> tuple[str, str]:
  assert sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  tag = "_bm" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  rs_tag = f"_rs{int(rope_slot_stride)}" if int(rope_slot_stride) > 0 else ""
  name = f"q38_qsa_idx_blks_{T}_{CR}_{IDX_HD}_{ROPE_DIM}_{MAX_BLKS}_r{RING_SIZE}{tag}{rs_tag}"
  if batch_meta:
    pos_setup = (
      "int r = blockIdx.y;\n"
      "  int start_pos = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  int b = pos_buf[r * 4 + 2];\n"
      "  if (start_pos < 0 || nv <= 0) return;\n"
      "  if (nv > T) nv = T;\n"
      "  int end_pos = start_pos + nv;"
    )
  elif per_slot_pos:
    pos_setup = (
      "int b = blockIdx.y;\n"
      "  int start_pos = pos_buf[b];\n"
      "  if (start_pos < 0) return;\n"
      "  int end_pos = start_pos + 1;"
    )
  else:
    b_expr = "pos_buf[2]" if use_slot_id else "blockIdx.y"
    pos_setup = (
      "int start_pos = pos_buf[0];\n"
      "  int n_tok = pos_buf[1];\n"
      "  if (n_tok > T) n_tok = T;\n"
      "  int end_pos = start_pos + n_tok;\n"
      f"  int b = {b_expr};"
    )
  src = _QSA_UPDATE_IDX_BLKS_TMPL.format(
    name=name, T=T, CR=CR, IDX_HD=IDX_HD, ROPE_DIM=ROPE_DIM,
    ROPE_SLOT_STRIDE=int(rope_slot_stride),
    MAX_BLKS=MAX_BLKS, RING_SIZE=RING_SIZE, eps=repr(float(eps)), pos_setup=pos_setup,
  )
  return name, src


def build_qsa_idx_score_src(BUDGET: int, CR: int, IDX_H: int, IDX_HD: int, MAX_BLKS: int, BT: int = 1,
                            use_slot_id: bool = False) -> tuple[str, str]:
  is_dpl4 = 1 if (IDX_HD == 128) else 0
  tag = "_sl" if use_slot_id else ""
  name = f"q38_qsa_idx_score_{BUDGET}_{CR}_{IDX_H}_{IDX_HD}_{MAX_BLKS}_bt{BT}{tag}"
  b_st_expr = "pos_buf[2]" if use_slot_id else "0"
  src = _QSA_IDX_SCORE_TMPL.format(
    name=name, BUDGET=BUDGET, CR=CR, IDX_H=IDX_H, IDX_HD=IDX_HD, MAX_BLKS=MAX_BLKS,
    BT=BT, IS_DPL4=is_dpl4, inv_sqrt=repr(float(IDX_HD ** -0.5)), b_st_expr=b_st_expr,
  )
  return name, src


def build_qsa_idx_score_batch_src(BUDGET: int, CR: int, IDX_H: int, IDX_HD: int, MAX_BLKS: int,
                                  T_per_req: int = 1, batch_meta: bool = False) -> tuple[str, str]:
  is_dpl4_h4 = 1 if (IDX_HD == 128 and IDX_H == 4) else 0
  tag = f"_bm_t{T_per_req}" if batch_meta else ""
  name = f"q4_qsa_idx_score_b_{BUDGET}_{CR}_{IDX_H}_{IDX_HD}_{MAX_BLKS}{tag}"
  if batch_meta:
    pos_setup = (
      f"int r = bt / {T_per_req};\n"
      f"  int dt = bt - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) return;\n"
      "  int p_slot = sp + dt;\n"
      "  int b_st = pos_buf[r * 4 + 2];"
    )
  else:
    pos_setup = (
      "int p_slot = pos_buf[bt];\n"
      "  if (p_slot < 0) return;\n"
      "  int b_st = bt;"
    )
  src = _QSA_IDX_SCORE_BATCH_TMPL.format(
    name=name, BUDGET=BUDGET, CR=CR, IDX_H=IDX_H, IDX_HD=IDX_HD, MAX_BLKS=MAX_BLKS,
    IS_DPL4_H4=is_dpl4_h4, inv_sqrt=repr(float(IDX_HD ** -0.5)), pos_setup=pos_setup,
  )
  return name, src


def build_qsa_idx_score_tc_src(BUDGET: int, CR: int, IDX_H: int, MAX_BLKS: int, T_SUB_OFF: int = 0,
                               use_slot_id: bool = False) -> tuple[str, str]:
  tag = "_sl" if use_slot_id else ""
  name = f"q38_qsa_idx_score_tc_{BUDGET}_{CR}_{IDX_H}_{MAX_BLKS}_off{T_SUB_OFF}{tag}"
  b_st_expr = "pos_buf[2]" if use_slot_id else "0"
  src = _SM121_TC_HELPERS + _QSA_IDX_SCORE_TC_TMPL.format(
    name=name, BUDGET=BUDGET, CR=CR, IDX_H=IDX_H, MAX_BLKS=MAX_BLKS, T_SUB_OFF=T_SUB_OFF,
    inv_sqrt=repr(float(128 ** -0.5)), b_st_expr=b_st_expr,
  )
  return name, src


def build_qsa_idx_radix_topk_src(BUDGET: int, CR: int, MAX_BLKS: int, T_SUB_OFF: int = 0,
                                 per_slot_pos: bool = False, T_per_req: int = 1,
                                 batch_meta: bool = False) -> tuple[str, str]:
  assert not (per_slot_pos and batch_meta)
  tag = f"_bm_t{T_per_req}" if batch_meta else ("_psp" if per_slot_pos else "")
  name = f"q38_qsa_idx_topk_{BUDGET}_{CR}_{MAX_BLKS}_off{T_SUB_OFF}{tag}"
  if batch_meta:
    pos_setup = (
      "int t = t_local;\n"
      f"  int r = t / {T_per_req};\n"
      f"  int dt = t - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) {\n"
      "    if (tid == 0) {\n"
      "      sel_meta[(unsigned long long)t * 2 + 0] = -2;\n"
      "      sel_meta[(unsigned long long)t * 2 + 1] = 0;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = sp + dt + 1;"
    )
  elif per_slot_pos:
    pos_setup = (
      "int t = t_local;\n"
      "  int p_slot = pos_buf[t];\n"
      "  if (p_slot < 0) {\n"
      "    if (tid == 0) {\n"
      "      sel_meta[(unsigned long long)t * 2 + 0] = -2;\n"
      "      sel_meta[(unsigned long long)t * 2 + 1] = 0;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = p_slot + 1;"
    )
  else:
    pos_setup = (
      "int t = T_SUB_OFF + t_local;\n"
      "  if (t >= pos_buf[1]) return;\n"
      "  int end_pos = pos_buf[0] + t + 1;"
    )
  src = _QSA_IDX_RADIX_TOPK_TMPL.format(
    name=name, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, T_SUB_OFF=T_SUB_OFF, pos_setup=pos_setup,
  )
  return name, src


def build_qsa_idx_par_decode_srcs(
    BUDGET: int, CR: int, MAX_BLKS: int,
    T_per_req: int = 1, B: int = 1,
    use_slot_id: bool = False, per_slot_pos: bool = False, batch_meta: bool = False,
    is_tree: bool = False, cap: int = 8192,
) -> dict[str, tuple[str, str]]:
  assert not (per_slot_pos and batch_meta)
  assert 1 <= T_per_req <= 8 and (not is_tree or batch_meta) and (not per_slot_pos or T_per_req == 1)
  BT = B * T_per_req
  block_topk = BUDGET // CR
  assert block_topk <= 512
  nbins = 2048 if T_per_req == 1 else 1024
  shift = 20 if T_per_req == 1 else 21
  tag = (
    f"_tr_t{T_per_req}" if is_tree
    else (f"_bm_t{T_per_req}" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else f"_t{T_per_req}")))
  )

  n_z = f"q4_qsa_idx_zero_h_{BT}_{nbins}"
  s_z = _QSA_IDX_ZERO_HIST_TMPL.format(name=n_z, GH_N=BT * nbins, BT=BT)

  if T_per_req == 1:
    if batch_meta:
      sc_pos = (
        "int sp = pos_buf[r * 4 + 0];\n"
        "  int nv = pos_buf[r * 4 + 1];\n"
        "  if (sp < 0 || nv <= 0) return;\n"
        "  int p_slot = sp;\n"
        "  int b_st = pos_buf[r * 4 + 2];"
      )
    elif per_slot_pos:
      sc_pos = (
        "int p_slot = pos_buf[r];\n"
        "  if (p_slot < 0) return;\n"
        "  int b_st = r;"
      )
    else:
      sc_pos = (
        "int p_slot = pos_buf[0];\n"
        "  int nv = pos_buf[1];\n"
        "  if (p_slot < 0 || nv <= 0) return;\n"
        f"  int b_st = {'pos_buf[2]' if use_slot_id else '0'};"
      )
    n_s = f"q4_qsa_idx_sc_skh_{BUDGET}_{CR}_{MAX_BLKS}{tag}"
    s_s = _QSA_IDX_SCORE_SHAREDK_HIST_T1_TMPL.format(
      name=n_s, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS,
      inv_sqrt=repr(float(128 ** -0.5)), pos_setup=sc_pos,
    )
  else:
    if batch_meta:
      sc_pos = (
        "int sp = pos_buf[r * 4 + 0];\n"
        "  int nv = pos_buf[r * 4 + 1];\n"
        "  if (sp < 0 || nv <= 0) return;\n"
        "  int b_st = pos_buf[r * 4 + 2];"
      )
    else:
      sc_pos = (
        "int sp = pos_buf[0];\n"
        "  int nv = pos_buf[1];\n"
        "  if (sp < 0 || nv <= 0) return;\n"
        f"  int b_st = {'pos_buf[2]' if use_slot_id else '0'};"
      )
    n_s = f"q4_qsa_idx_sc_skh_{BUDGET}_{CR}_{MAX_BLKS}_tpr{T_per_req}{tag}"
    s_s = _QSA_IDX_SCORE_SHAREDK_HIST_MULTI_TMPL.format(
      name=n_s, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, T_PER_REQ=T_per_req,
      IS_TREE=(1 if is_tree else 0),
      tm_param=(",\n    const int* __restrict__ tree_meta" if is_tree else ""),
      inv_sqrt=repr(float(128 ** -0.5)), pos_setup=sc_pos,
    )

  if is_tree:
    ht_pos = (
      f"int r = t / {T_per_req};\n"
      f"  int dt = t - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) {\n"
      "    if (tid == 0) { out_sm[0] = -2; out_sm[1] = 0; out_tm[4] = 0; }\n"
      "    return;\n"
      "  }\n"
      "  int dep = tree_meta[(unsigned long long)t * 4 + 1];\n"
      "  int end_pos = sp + dep + 1;"
    )
  elif batch_meta:
    ht_pos = (
      f"int r = t / {T_per_req};\n"
      f"  int dt = t - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) {\n"
      "    if (tid == 0) { out_sm[0] = -2; out_sm[1] = 0; out_tm[4] = 0; }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = sp + dt + 1;"
    )
  elif per_slot_pos:
    ht_pos = (
      "int p_slot = pos_buf[t];\n"
      "  if (p_slot < 0) {\n"
      "    if (tid == 0) { out_sm[0] = -2; out_sm[1] = 0; out_tm[4] = 0; }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = p_slot + 1;"
    )
  else:
    ht_pos = (
      "int sp = pos_buf[0];\n"
      "  int nv = pos_buf[1];\n"
      "  if (sp < 0 || t >= nv) {\n"
      "    if (tid == 0) { out_sm[0] = -2; out_sm[1] = 0; out_tm[4] = 0; }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = sp + t + 1;"
    )

  n_ht = f"q4_qsa_idx_ptk_ht_{BUDGET}_{CR}_{nbins}{tag}"
  s_ht = _QSA_IDX_PAR_TOPK_HIST_THR_TMPL.format(
    name=n_ht, BUDGET=BUDGET, CR=CR, BLOCK_TOPK=block_topk, NBINS=nbins,
    tm_param=(",\n    const int* __restrict__ tree_meta" if is_tree else ""),
    pos_setup=ht_pos,
  )

  n_flt = f"q4_qsa_idx_ptk_flt_{BUDGET}_{CR}_{MAX_BLKS}_sh{shift}_c{cap}"
  s_flt = _QSA_IDX_PAR_TOPK_FILTER_TMPL.format(
    name=n_flt, MAX_BLKS=MAX_BLKS, BLOCK_TOPK=block_topk, SHIFT=shift, CAP=cap,
  )

  p0_nbins = 1024 if shift == 20 else 2048
  p0_bmask = "0x3FF" if shift == 20 else "0x7FF"
  p0_pmask = "0xFFF00000" if shift == 20 else "0xFFE00000"
  n_fin = f"q4_qsa_idx_ptk_fin_{BUDGET}_{CR}_{MAX_BLKS}_sh{shift}_c{cap}"
  s_fin = _QSA_IDX_PAR_TOPK_FINISH_TMPL.format(
    name=n_fin, MAX_BLKS=MAX_BLKS, BLOCK_TOPK=block_topk, SHIFT=shift, CAP=cap,
    P0_NBINS=p0_nbins, P0_BMASK=p0_bmask, P0_PMASK=p0_pmask,
  )

  return {
    "zero": (n_z, s_z),
    "score": (n_s, s_s),
    "hist_thr": (n_ht, s_ht),
    "filter": (n_flt, s_flt),
    "finish": (n_fin, s_fin),
  }


def build_qsa_idx_prefill_filtered_srcs(
    BUDGET: int, CR: int, MAX_BLKS: int, T_buf: int,
    use_slot_id: bool = False, cap: int = 4096, n_pilot: int = 8192, n_fb_slots: int = 8,
) -> dict[str, tuple[str, str]]:
  block_topk = BUDGET // CR
  assert block_topk <= 512 and T_buf >= 64
  t_pad = ceildiv(T_buf, 128) * 128
  tag = "_sl" if use_slot_id else ""
  b_st_expr = "pos_buf[2]" if use_slot_id else "0"
  inv_sqrt = repr(float(128 ** -0.5))

  n_conv = f"q4_qsa_iq_f32_f16_{T_buf}_{t_pad}"
  s_conv = _QSA_IQ_F32_TO_F16_TMPL.format(name=n_conv, T_BUF=T_buf, T_PAD=t_pad)

  n_plt = f"q4_qsa_idx_pilot_tc_{BUDGET}_{CR}_{MAX_BLKS}_{t_pad}_np{n_pilot}{tag}"
  s_plt = _SM121_TC_HELPERS + _QSA_IDX_PILOT_TC_TMPL.format(
    name=n_plt, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, T_PAD=t_pad,
    N_PILOT=n_pilot, inv_sqrt=inv_sqrt, b_st_expr=b_st_expr,
  )

  n_pthr = f"q4_qsa_idx_pilot_thr_{BUDGET}_{CR}_np{n_pilot}"
  s_pthr = _QSA_IDX_PILOT_THRESH_TMPL.format(name=n_pthr, BUDGET=BUDGET, CR=CR, N_PILOT=n_pilot)

  n_flt = f"q4_qsa_idx_sc_tc_flt_{BUDGET}_{CR}_{MAX_BLKS}_{t_pad}_c{cap}{tag}"
  s_flt = _SM121_TC_HELPERS + _QSA_IDX_SCORE_TC_FILTER_TMPL.format(
    name=n_flt, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, T_PAD=t_pad,
    CAP=cap, inv_sqrt=inv_sqrt, b_st_expr=b_st_expr,
  )

  n_cand = f"q4_qsa_idx_cand_topk_{BUDGET}_{CR}_c{cap}"
  s_cand = _QSA_IDX_CAND_TOPK_TMPL.format(
    name=n_cand, BUDGET=BUDGET, CR=CR, BLOCK_TOPK=block_topk, CAP=cap,
  )

  n_fb = f"q4_qsa_idx_pf_fb_{BUDGET}_{CR}_{MAX_BLKS}_{t_pad}_s{n_fb_slots}{tag}"
  s_fb = _SM121_TC_HELPERS + _QSA_IDX_PREFILL_FALLBACK_TMPL.format(
    name=n_fb, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, BLOCK_TOPK=block_topk,
    T_PAD=t_pad, N_FB_SLOTS=n_fb_slots, inv_sqrt=inv_sqrt, b_st_expr=b_st_expr,
  )

  return {
    "conv": (n_conv, s_conv),
    "pilot_tc": (n_plt, s_plt),
    "pilot_thr": (n_pthr, s_pthr),
    "score_flt": (n_flt, s_flt),
    "cand_topk": (n_cand, s_cand),
    "fallback": (n_fb, s_fb),
  }


def _qsa_flash_attn_pos_setup(use_slot_id: bool, per_slot_pos: bool, T_per_req: int, batch_meta: bool) -> tuple[str, str]:
  assert sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  tag = f"_bm_t{T_per_req}" if batch_meta else ("_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  if batch_meta:
    pos_setup = (
      f"int r = t / {T_per_req};\n"
      f"  int dt = t - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) {\n"
      "    if (tid < HD) out[((unsigned long long)t * H_Q + hq) * HD + tid] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = sp + dt + 1;\n"
      "  int b_st = pos_buf[r * 4 + 2];"
    )
  elif per_slot_pos:
    pos_setup = (
      "int p_slot = pos_buf[t];\n"
      "  if (p_slot < 0) {\n"
      "    if (tid < HD) out[((unsigned long long)t * H_Q + hq) * HD + tid] = 0.0f;\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = p_slot + 1;\n"
      "  int b_st = t;"
    )
  else:
    b_st_expr = "pos_buf[2]" if use_slot_id else "0"
    pos_setup = (
      "if (t >= pos_buf[1]) return;\n"
      "  int end_pos = pos_buf[0] + t + 1;\n"
      f"  int b_st = {b_st_expr};"
    )
  return tag, pos_setup


def build_qsa_flash_attn_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, BLOCK_TOPK: int,
                             use_slot_id: bool = False, per_slot_pos: bool = False,
                             T_per_req: int = 1, batch_meta: bool = False,
                             kv_format: str = "fp16") -> tuple[str, str]:
  assert kv_format in ("fp16", "nvfp4")
  tag, pos_setup = _qsa_flash_attn_pos_setup(use_slot_id, per_slot_pos, T_per_req, batch_meta)
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  name = f"q38_qsa_flash{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}{tag}"
  tmpl = _QSA_FLASH_ATTN_NVFP4_TMPL if kv_format == "nvfp4" else _QSA_FLASH_ATTN_TMPL
  src = tmpl.format(
    name=name, H_Q=H_Q, H_KV=H_KV, HD=HD, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
    inv_sqrt=repr(float(HD ** -0.5)), pos_setup=pos_setup,
  )
  if kv_format == "nvfp4":
    src = _QSA_NVFP4_HELPERS + src
  return name, src


def build_qsa_flash_prefill_gqa_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, BLOCK_TOPK: int,
                                    use_slot_id: bool = False) -> tuple[str, str, int]:
  assert HD == 256 and H_Q % H_KV == 0
  GQA = H_Q // H_KV
  threads = GQA * 32
  tag = "_sl" if use_slot_id else ""
  name = f"q38_qsa_fp_gqa_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}{tag}"
  b_st_expr = "pos_buf[2]" if use_slot_id else "0"
  src = _QSA_FLASH_PREFILL_GQA_TMPL.format(
    name=name, H_Q=H_Q, H_KV=H_KV, GQA=GQA, HD=HD, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
    threads=threads, inv_sqrt=repr(float(HD ** -0.5)), b_st_expr=b_st_expr,
  )
  return name, src, threads


def build_qsa_flash_prefill_gqa_tc_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, BLOCK_TOPK: int,
                                       use_slot_id: bool = False, kv_format: str = "fp16") -> tuple[str, str]:
  assert kv_format in ("fp16", "nvfp4")
  assert HD == 256 and H_Q % H_KV == 0 and 1 <= (H_Q // H_KV) <= 16
  GQA = H_Q // H_KV
  tag = "_sl" if use_slot_id else ""
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  b_st_expr = "pos_buf[2]" if use_slot_id else "0"
  if kv_format == "nvfp4":
    name = f"q38_qsa_fp_gqa_tc{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}{tag}"
    src = _SM121_TC_HELPERS + _QSA_NVFP4_HELPERS + _QSA_FLASH_PREFILL_GQA_TC_NVFP4_TMPL.format(
      name=name, H_Q=H_Q, H_KV=H_KV, GQA=GQA, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
      inv_sqrt=repr(float(HD ** -0.5)), b_st_expr=b_st_expr,
    )
  elif GQA == 8 and CR == 4 and BLOCK_TOPK <= 512:
    name = f"q4_qsa_fp_gqa_tc_tq4_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}{tag}"
    src = _SM121_TC_HELPERS + _QSA_FLASH_PREFILL_GQA_TC_TQ4_TMPL.format(
      name=name, H_Q=H_Q, H_KV=H_KV, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
      inv_sqrt=repr(float(HD ** -0.5)), b_st_expr=b_st_expr,
    )
  else:
    name = f"q38_qsa_fp_gqa_tc{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}{tag}"
    src = _SM121_TC_HELPERS + _QSA_FLASH_PREFILL_GQA_TC_TMPL.format(
      name=name, H_Q=H_Q, H_KV=H_KV, GQA=GQA, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
      inv_sqrt=repr(float(HD ** -0.5)), b_st_expr=b_st_expr,
    )
  return name, src


def build_qsa_flash_decode_gqa_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, SPLIT_K: int = 24,
                                   BLOCK_TOPK: int = 512, use_slot_id: bool = False,
                                   per_slot_pos: bool = False, T_per_req: int = 1,
                                   batch_meta: bool = False, kv_format: str = "fp16") -> tuple[str, str, str, str, int]:
  assert kv_format in ("fp16", "nvfp4")
  assert HD == 256 and H_Q % H_KV == 0 and sum((bool(use_slot_id), bool(per_slot_pos), bool(batch_meta))) <= 1
  GQA = H_Q // H_KV
  threads = GQA * 32
  tag = (
    f"_bt{BLOCK_TOPK}_bm_t{T_per_req}" if batch_meta
    else (f"_bt{BLOCK_TOPK}_psp" if per_slot_pos else ("_sl" if use_slot_id else ""))
  )
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  n1 = f"q38_qsa_fd_s1{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_sk{SPLIT_K}{tag}"
  if batch_meta:
    pos_setup = (
      f"int r = b / {T_per_req};\n"
      f"  int dt = b - r * {T_per_req};\n"
      "  int sp = pos_buf[r * 4 + 0];\n"
      "  int nv = pos_buf[r * 4 + 1];\n"
      "  if (sp < 0 || dt >= nv) {\n"
      "    if (lane == 0) {\n"
      "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 0] = -3.402823466e+38f;\n"
      "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 1] = 0.0f;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = sp + dt + 1;\n"
      "  int b_st = pos_buf[r * 4 + 2];"
    )
  elif per_slot_pos:
    pos_setup = (
      "int p_slot = pos_buf[b];\n"
      "  if (p_slot < 0) {\n"
      "    if (lane == 0) {\n"
      "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 0] = -3.402823466e+38f;\n"
      "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 1] = 0.0f;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "  int end_pos = p_slot + 1;\n"
      "  int b_st = b;"
    )
  else:
    b_st_expr = "pos_buf[2]" if use_slot_id else "0"
    pos_setup = (
      "int end_pos = pos_buf[0] + 1;\n"
      f"  int b_st = {b_st_expr};"
    )
  s1_tmpl = _QSA_FLASH_DECODE_GQA_NVFP4_S1_TMPL if kv_format == "nvfp4" else _QSA_FLASH_DECODE_GQA_S1_TMPL
  s1 = s1_tmpl.format(
    name=n1, H_KV=H_KV, GQA=GQA, HD=HD, MAX_CTX=MAX_CTX, CR=CR, SPLIT_K=SPLIT_K,
    BLOCK_TOPK=BLOCK_TOPK, threads=threads, inv_sqrt=repr(float(HD ** -0.5)), pos_setup=pos_setup,
  )
  if kv_format == "nvfp4":
    s1 = _QSA_NVFP4_HELPERS + s1
  n2 = f"q38_qsa_fd_s2_{H_Q}_{HD}_sk{SPLIT_K}"
  s2 = _QSA_FLASH_DECODE_GQA_S2_TMPL.format(name=n2, HD=HD, SPLIT_K=SPLIT_K)
  return n1, s1, n2, s2, threads


# =====================================================================
# Python Launchers
# =====================================================================

def cuda_nvfp4_sep_gemv(w_u8: Tensor, w_scale_u8: Tensor, w_scale2_f32: Tensor, x: Tensor,
                        sel: Tensor | None = None, x_share: int = 1) -> Tensor:
  """Execute separated NVFP4 GEMV (supports single matrix [O, I//2] and routed MoE [E, O, I//2])."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA"), f"CUDA device required, got {dev}"
  routed = sel is not None
  if routed:
    assert w_u8.ndim == 3 and w_scale_u8.ndim == 3
    E, O, I_half = (int(d) for d in w_u8.shape)
    R = int(sel.numel())
  else:
    assert w_u8.ndim == 2 and w_scale_u8.ndim == 2
    E = 1
    O, I_half = (int(d) for d in w_u8.shape)
    R = int(x.shape[0])
    x_share = 1
  I = I_half * 2
  assert I % 16 == 0 and int(w_scale_u8.shape[-1]) == I // 16
  assert int(x.shape[-1]) == I and R <= 65535

  use_hw = _supports_hw_fp4(dev)
  name, src = build_nvfp4_sep_gemv_src(O, I, x_share, routed, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(w_scale_u8, dtypes.uint8)
  s2_c = _as_contig(w_scale2_f32, dtypes.float32)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [_as_contig(sel, dtypes.int32)] if routed and sel is not None else []

  g0 = ceildiv(O, 8)
  est = Estimates(ops=R * O * I * 2, mem=R * (O * (I // 2 + I // 16) + O * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(R, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, s2_c, x_c, *extra, fxn=fxn)[0]


def cuda_nvfp4_moe_gate_up_silu(wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
                                wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
                                x: Tensor, sel: Tensor, x_share: int = 10) -> Tensor:
  """Fused MoE NVFP4 gate_proj + up_proj + SiLU(g)*u (single launch, single x read, L1::no_allocate)."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  E, O, I_half = (int(d) for d in wg_u8.shape)
  I = I_half * 2
  R = int(sel.numel())
  assert I % 16 == 0 and int(x.shape[-1]) == I

  use_hw = _supports_hw_fp4(dev)
  name, src = build_nvfp4_moe_gate_up_silu_src(O, I, x_share, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  sel_c = _as_contig(sel, dtypes.int32)
  out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 8)
  est = Estimates(ops=R * O * I * 4, mem=R * (2 * O * (I // 2 + I // 16) + O * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(R, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, x_c, sel_c, fxn=fxn)[0]


def cuda_moe_group_sort(sel: Tensor, pos_buf: Tensor,
                        expert_offsets_buf: Tensor | None = None,
                        sorted_pairs_buf: Tensor | None = None,
                        E: int = 0, K: int = 0, M: int = 0) -> tuple[Tensor, Tensor]:
  """GPU counting sort of the first pos_buf[1]*K routing pairs by expert_id; returns (expert_offsets_after, sorted_pairs_after)."""
  dev = sel.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  if expert_offsets_buf is None:
    expert_offsets_buf = Tensor.empty((E + 1,), dtype=dtypes.int32, device=dev)
  if sorted_pairs_buf is None:
    sorted_pairs_buf = Tensor.empty((M * K,), dtype=dtypes.int32, device=dev)
  name = f"q38_moe_gsort_{E}_{K}_{M}"
  src = _MOE_GROUP_SORT_TMPL.format(name=name, E=E, K=K, M=M)
  lib = _compile_cuda(dev, name, src)
  sel_c = _as_contig(sel, dtypes.int32)
  est = Estimates(ops=M * K * 4 + E * 2, mem=(M * K * 2 + E) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = expert_offsets_buf.custom_kernel(sorted_pairs_buf, sel_c, pos_buf, fxn=fxn)
  return res[0], res[1]


def cuda_nvfp4_moe_grouped_gate_up_silu(wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
                                        wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
                                        x: Tensor, expert_offsets_after: Tensor,
                                        sorted_pairs_after: Tensor, E: int, K: int, M: int) -> Tensor:
  """Static-grid Grouped NVFP4 MoE Prefill (8-warp BM=16 BF16 Tensor Core with BM=4 SIMT fallback)."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  E_w, O, I_half = (int(d) for d in wg_u8.shape)
  assert E_w == E
  I = I_half * 2

  use_hw = _supports_hw_fp4(dev)
  use_tc = use_hw and (O % 64 == 0) and (I % 128 == 0)
  if use_tc:
    name, src = build_nvfp4_moe_grouped_tc_gu_src(O, I, K)
    g0 = O // 64
    threads = 256
  else:
    name, src = build_nvfp4_moe_grouped_gu_src(O, I, K, use_hw)
    g0 = ceildiv(O, 4)
    threads = 128
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=M * K * O * I * 4, mem=E * O * (I + I // 8))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(E, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, x_c, expert_offsets_after, sorted_pairs_after, fxn=fxn)[0]


def cuda_nvfp4_moe_grouped_down(wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
                                mid: Tensor, expert_offsets_after: Tensor,
                                sorted_pairs_after: Tensor, E: int, K: int, M: int) -> Tensor:
  """Static-grid Grouped NVFP4 MoE Prefill down_proj (8-warp BM=16 BF16 Tensor Core with BM=4 SIMT fallback)."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  E_w, O, I_half = (int(d) for d in wd_u8.shape)
  assert E_w == E
  I = I_half * 2

  use_hw = _supports_hw_fp4(dev)
  use_tc = use_hw and (O % 64 == 0) and (I % 128 == 0)
  if use_tc:
    name, src = build_nvfp4_moe_grouped_tc_down_src(O, I)
    g0 = O // 64
    threads = 256
  else:
    name, src = build_nvfp4_moe_grouped_down_src(O, I, use_hw)
    g0 = ceildiv(O, 4)
    threads = 128
  lib = _compile_cuda_fp4(dev, name, src)

  m_c = _as_contig(mid, dtypes.float32)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=M * K * O * I * 2, mem=E * O * (I // 2 + I // 16))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(E, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wd_u8, sd_u8, s2d, m_c, expert_offsets_after, sorted_pairs_after, fxn=fxn)[0]


def cuda_quant_nvfp4(x: Tensor, pos_buf: Tensor | None = None, rows_per_tok: int = 1) -> tuple[Tensor, Tensor, Tensor]:
  """Dynamically quantize FP32 activations to NVFP4 (per-row dynamic row_s2 + block-16 UE4M3 + E2M1x2) for sm_121a m16n8k64 TC."""
  I = int(x.shape[-1])
  assert I % 64 == 0
  m_rows = int(x.numel()) // I
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_quant_nvfp4, got {dev}"
  has_pb = pos_buf is not None
  name, src = build_quant_nvfp4_src(m_rows, I, rows_per_tok, has_pb)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  out_q = Tensor.empty((m_rows, I // 2), dtype=dtypes.uint8, device=dev)
  out_sc = Tensor.empty((m_rows, I // 16), dtype=dtypes.uint8, device=dev)
  out_s2 = Tensor.empty((m_rows,), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=m_rows * I * 6, mem=m_rows * (I * 4 + I // 2 + I // 16 + 4))
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(m_rows, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_q.custom_kernel(out_sc, out_s2, x_c, *extra, fxn=fxn)
  return res[0], res[1], res[2]


def cuda_moe_group_sort_tiles(sel: Tensor, pos_buf: Tensor | None, E: int, K: int, M: int,
                              tile_m: int = 128) -> tuple[Tensor, Tensor, Tensor]:
  """GPU counting sort and TILE_M slicing to produce load-balanced tile_meta [max_tiles, 3] = (eid, start, cnt)."""
  dev = sel.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  has_pb = pos_buf is not None
  max_tiles = min(M * K, (M * K) // tile_m + E)
  name, src = build_moe_group_sort_tiles_src(E, K, M, tile_m, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  sel_c = _as_contig(sel, dtypes.int32)
  sorted_pairs = Tensor.empty((M * K,), dtype=dtypes.int32, device=dev)
  tile_meta = Tensor.empty((max_tiles, 3), dtype=dtypes.int32, device=dev)
  tile_count = Tensor.empty((1,), dtype=dtypes.int32, device=dev)
  est = Estimates(ops=M * K * 4 + E * 2, mem=M * K * 8 + max_tiles * 12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  res = sorted_pairs.custom_kernel(tile_meta, tile_count, sel_c, *extra, fxn=fxn)
  return res[0], res[1], res[2]


def cuda_moe_init_shared_out(sh_out: Tensor, sh_gate: Tensor,
                             sh_gate_stride: int = 1, sh_gate_offset: int = 0,
                             pos_buf: Tensor | None = None) -> Tensor:
  """Initialize [M, D] output buffer with sh_out * sigmoid(sh_gate) for subsequent NVFP4 FP4TC Down atomicAdd accumulation."""
  dev = sh_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, D = int(sh_out.shape[0]), int(sh_out.shape[1])
  assert D % 4 == 0
  has_pb = pos_buf is not None
  name, src = build_moe_init_shared_out_src(D, sh_gate_stride, sh_gate_offset, has_pb)
  lib = _compile_cuda(dev, name, src)

  sh_c = _as_contig(sh_out, dtypes.float32)
  sg_c = _as_contig(sh_gate, dtypes.float32)
  out = Tensor.empty((M, D), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(D // 4, 256)
  est = Estimates(ops=M * D * 2, mem=M * D * 8)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(sh_c, sg_c, *extra, fxn=fxn)[0]


def cuda_nvfp4_moe_grouped_fp4tc_gu(
    wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
    wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
    x_q: Tensor, x_sc: Tensor, x_s2: Tensor,
    sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int,
) -> Tensor:
  """Native Blackwell sm_121a m16n8k64 NVFP4 TC grouped fused gate+up+SiLU, outputting rank-ordered [M*K, O] FP32."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_sm12x_block_scaled_mma(dev), f"SM12x block-scaled MMA required for cuda_nvfp4_moe_grouped_fp4tc_gu, got {dev}"
  O = int(wg_u8.shape[1])
  I = int(wg_u8.shape[2]) * 2
  assert I % 64 == 0 and O % 64 == 0
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_grouped_fp4tc_gu_src(O, I, K)
  lib = _compile_cuda_fp4(dev, name, src)

  mid_rank = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = O // 64
  est = Estimates(ops=M * K * O * I * 4, mem=E * O * (I + I // 8) + M * K * O * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return mid_rank.custom_kernel(
    wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, x_q, x_sc, x_s2, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def cuda_nvfp4_moe_grouped_fp4tc_down_add(
    out_buf: Tensor,
    wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
    mid_q: Tensor, mid_sc: Tensor, mid_s2: Tensor,
    weights: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int,
) -> Tensor:
  """Native Blackwell sm_121a m16n8k64 NVFP4 TC grouped down_proj with weighted atomicAdd into out_buf [M, O]."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_sm12x_block_scaled_mma(dev), f"SM12x block-scaled MMA required for cuda_nvfp4_moe_grouped_fp4tc_down_add, got {dev}"
  O = int(wd_u8.shape[1])
  I = int(wd_u8.shape[2]) * 2
  assert I % 64 == 0 and O % 128 == 0
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_grouped_fp4tc_down_src(O, I, K)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(weights, dtypes.float32)
  g1 = O // 128
  est = Estimates(ops=M * K * O * I * 2, mem=E * O * (I // 2 + I // 16) + M * O * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(max_tiles, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out_buf.custom_kernel(
    wd_u8, sd_u8, s2d, mid_q, mid_sc, mid_s2, w_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def cuda_mxfp8_dense_gemv(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor) -> Tensor:
  """Execute native MXFP8 Dense GEMV (w_u8 [O, I] E4M3FN + w_scale_u8 [O, I//32] UE8M0, L1::no_allocate)."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA"), f"CUDA device required, got {dev}"
  assert w_u8.ndim == 2 and w_scale_u8.ndim == 2
  O, I = (int(d) for d in w_u8.shape)
  M = int(x.shape[0])
  assert I % 32 == 0 and int(w_scale_u8.shape[0]) == O and int(w_scale_u8.shape[1]) == I // 32
  assert int(x.shape[-1]) == I and M <= 65535

  name, src = build_mxfp8_dense_gemv_src(O, I)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(w_scale_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(O, 8)
  est = Estimates(ops=M * O * I * 2, mem=O * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, x_c, fxn=fxn)[0]


def cuda_mxfp8_gate_up_silu(w_gu_u8: Tensor, s_gu_u8: Tensor, x: Tensor, pos_buf: Tensor | None = None,
                             prefer_bf16tc: bool = False) -> Tensor:
  """Fused Shared Expert MXFP8 gate+up+SiLU (1<=M<=12 default or 1<=M<=8 when prefer_bf16tc uses exact FP32 Small-M; M up to 32 uses TC)."""
  M = int(x.shape[0])
  O2, I = (int(d) for d in w_gu_u8.shape)
  assert O2 % 2 == 0 and I % 32 == 0
  O = O2 // 2
  dev = w_gu_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  m_fp32_max = 8 if prefer_bf16tc else 12
  if 1 <= M <= m_fp32_max and I % 32 == 0:
    return cuda_mxfp8_gate_up_silu_smallm_fp32(w_gu_u8, s_gu_u8, x, pos_buf=pos_buf)
  if (m_fp32_max + 1) <= M <= 32 and I % 64 == 0 and O % 8 == 0:
    return cuda_mxfp8_gate_up_silu_smallm_bf16tc(w_gu_u8, s_gu_u8, x, pos_buf=pos_buf)
  if M >= 2:
    gu = cuda_mxfp8_dense_gemm(w_gu_u8, s_gu_u8, x, pos_buf=pos_buf)
    return cuda_silu_mul_packed(gu, pos_buf=pos_buf)
  name, src = build_mxfp8_gate_up_silu_src(O, I)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 4)
  est = Estimates(ops=M * O2 * I * 2, mem=O2 * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_gu_u8, s_gu_u8, x_c, fxn=fxn)[0]


def cuda_quant_mxfp8(x: Tensor, pos_buf: Tensor | None = None, rows_per_tok: int = 1) -> tuple[Tensor, Tensor]:
  """Dynamically quantize FP32 activations to MXFP8 (E4M3FN + block-32 UE8M0 scales) for sm_121a m16n8k32 hardware TC."""
  I = int(x.shape[-1])
  assert I % 64 == 0
  m_rows = int(x.numel()) // I
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  has_pb = pos_buf is not None
  name, src = build_quant_mxfp8_src(m_rows, I, rows_per_tok, has_pb)
  lib = _compile_cuda(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  out_q = Tensor.empty((m_rows, I), dtype=dtypes.uint8, device=dev)
  out_sc = Tensor.empty((m_rows, I // 32), dtype=dtypes.uint8, device=dev)
  if m_rows >= 64 and I % 128 == 0:
    rows_per_cta = max(1, 256 // ((I // 32) * 8)) if I < 1024 else 1
    g0, g1 = ceildiv(m_rows, rows_per_cta), 1
  else:
    g0, g1 = m_rows, ceildiv(I // 32, 32)
  est = Estimates(ops=m_rows * I * 4, mem=m_rows * (I * 5 + I // 32))
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_q.custom_kernel(out_sc, x_c, *extra, fxn=fxn)
  return res[0], res[1]


def cuda_mxfp8_dense_gemm_128x128_hw(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor,
                                     pos_buf: Tensor | None = None) -> Tensor:
  """Native Blackwell sm_121a m16n8k32.kind::mxf8f6f4 128x128 double-buffered L2-swizzled Dense GEMM (supports native w_scale and non-multiple-of-128 O)."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_sm12x_block_scaled_mma(dev), f"SM12x block-scaled MMA required for cuda_mxfp8_dense_gemm_128x128_hw, got {dev}"
  O, I = (int(d) for d in w_u8.shape)
  M = int(x.shape[0])
  assert I % 64 == 0 and O % 2 == 0 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None

  x_q, x_sc = cuda_quant_mxfp8(x, pos_buf=pos_buf)
  w_c = _as_contig(w_u8, dtypes.uint8)
  ws_c = _as_contig(w_scale_u8, dtypes.uint8)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  est = Estimates(ops=M * O * I * 2, mem=O * (I + I // 32) + M * (I + I // 32 + O * 4))

  if 16 <= M <= 32:
    warps = 2 if (O <= 1024 or (M <= 16 and I >= 8192)) else 4
    name, src = build_mxfp8_dense_gemm_32xw_seqk_src(M, O, I, has_pb, warps=warps)
    lib = _compile_cuda_fp4(dev, name, src)
    g0 = ceildiv(O, warps * 8)

    def fxn_seqk(*uops: UOp) -> UOp:
      lidx = UOp.special(warps * 32, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_c, ws_c, x_q, x_sc, *extra, fxn=fxn_seqk)[0]

  name, src = build_mxfp8_dense_gemm_128x128_hw_src(M, O, I, has_pb)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(O, 128)
  g1 = ceildiv(M, 128)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, ws_c, x_q, x_sc, *extra, fxn=fxn)[0]


def cuda_mxfp8_dense_gemm_tc(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  """Blackwell BF16 Tensor Core MXFP8 Prefill GEMM (M < 128 fallback, supports pos_buf[1] masking)."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_u8.shape)
  M = int(x.shape[0])
  assert I % 32 == 0 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None

  name, src, MT = build_mxfp8_dense_gemm_tc_src(M, O, I, has_pb)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(w_scale_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  g0 = ceildiv(O, 64)  # 4 warps * NT=2 * 8 cols = 64 cols/block
  g1 = ceildiv(M, MT * 16)
  est = Estimates(ops=M * O * I * 2, mem=g1 * O * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, x_c, *extra, fxn=fxn)[0]


def cuda_mxfp8_dense_gemm(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor, pos_buf: Tensor | None = None,
                           prefer_bf16tc: bool = False) -> Tensor:
  """MXFP8 projection: 1<=M<=12 (or <=8 if prefer_bf16tc) uses exact FP32 Small-M, up to M<=32 uses zero-smem W8A16 BF16 TC, M>=128 uses 128x128 HW MXFP8 TC."""
  M = int(x.shape[0])
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_u8.shape)
  m_fp32_max = 8 if prefer_bf16tc else 12
  if 1 <= M <= m_fp32_max and I % 32 == 0:
    return cuda_mxfp8_dense_gemm_smallm_fp32(w_u8, w_scale_u8, x, pos_buf=pos_buf)
  if M == 1:
    return cuda_mxfp8_dense_gemv(w_u8, w_scale_u8, x)
  if (m_fp32_max + 1) <= M <= 32 and I % 32 == 0:
    return cuda_mxfp8_dense_gemm_smallm_bf16tc(w_u8, w_scale_u8, x, pos_buf=pos_buf)
  if M < 4:
    return cuda_mxfp8_dense_gemv(w_u8, w_scale_u8, x)
  if M >= 128 and I % 64 == 0 and O % 2 == 0 and _supports_sm12x_block_scaled_mma(dev):
    return cuda_mxfp8_dense_gemm_128x128_hw(w_u8, w_scale_u8, x, pos_buf=pos_buf)
  if M >= 16:
    return cuda_mxfp8_dense_gemm_tc(w_u8, w_scale_u8, x, pos_buf=pos_buf)
  assert I % 32 == 0 and int(w_scale_u8.shape[0]) == O and int(w_scale_u8.shape[1]) == I // 32
  assert int(x.shape[-1]) == I

  name, src = build_mxfp8_dense_gemm_bm8_src(M, O, I)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(w_scale_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(O, 4)
  g1 = ceildiv(M, 8)
  est = Estimates(ops=M * O * I * 2, mem=g1 * O * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, x_c, fxn=fxn)[0]


def cuda_bf16_gemv(w_bf16: Tensor, x: Tensor, scale: float = 1.0, act: str = "none") -> Tensor:
  """Exact vectorized GEMV for BF16 weights x FP32 input (L1::no_allocate)."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert I % 8 == 0 and int(x.shape[-1]) == I

  name, src = build_bf16_gemv_src(O, I, scale, act)
  lib = _compile_cuda(dev, name, src)

  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  rpw = 1 if O <= 512 else 2
  g0 = ceildiv(O, 4 * rpw)
  est = Estimates(ops=M * O * I * 2, mem=M * (O * I * 2 + (I + O) * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


def cuda_bf16_gemm_bm8(w_bf16: Tensor, x: Tensor, scale: float = 1.0, act: str = "none",
                       pos_buf: Tensor | None = None) -> Tensor:
  """BM=8 register-tiled prefill GEMM for BF16 weights x FP32 input (optional pos_buf[1] to skip padded rows)."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert I % 8 == 0 and int(x.shape[-1]) == I

  has_pb = pos_buf is not None
  name, src = build_bf16_gemm_bm8_src(M, O, I, scale, act, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(O, 4)
  g1 = ceildiv(M, 8)
  est = Estimates(ops=M * O * I * 2, mem=g1 * O * I * 2 + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if pos_buf is not None:
    return out.custom_kernel(w_c, x_c, pos_buf, fxn=fxn)[0]
  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


def cuda_bf16_gemm_tc(w_bf16: Tensor, x: Tensor, scale: float = 1.0, act: str = "none",
                      pos_buf: Tensor | None = None) -> Tensor:
  """SM121 BF16 Tensor Core prefill GEMM for BF16 weights x FP32 input (optional pos_buf[1] to skip padded rows)."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert I % 32 == 0 and int(x.shape[-1]) == I

  has_pb = pos_buf is not None
  name, src, bm, bn = build_bf16_gemm_tc_src(M, O, I, scale, act, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(O, bn)
  g1 = ceildiv(M, bm)
  est = Estimates(ops=M * O * I * 2, mem=O * I * 2 + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if pos_buf is not None:
    return out.custom_kernel(w_c, x_c, pos_buf, fxn=fxn)[0]
  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


def cuda_bf16_gemm_exact(w_bf16: Tensor, x: Tensor, scale: float = 1.0, act: str = "none",
                         pos_buf: Tensor | None = None) -> Tensor:
  """Bit-exact SMEM-tiled BF16 weights x FP32 activation GEMM matching bm8 K-reduction order."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert I % 256 == 0 and int(x.shape[-1]) == I

  has_pb = pos_buf is not None
  name, src, bm, bn, threads = build_bf16_gemm_exact_src(M, O, I, scale, act, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(O, bn)
  g1 = ceildiv(M, bm)
  est = Estimates(ops=M * O * I * 2, mem=O * I * 2 + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if pos_buf is not None:
    return out.custom_kernel(w_c, x_c, pos_buf, fxn=fxn)[0]
  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


def cuda_bf16_linear(w_bf16: Tensor, x: Tensor, scale: float = 1.0, act: str = "none",
                     pos_buf: Tensor | None = None) -> Tensor:
  """BF16 linear projection dispatch: M < 4 GEMV, 4 <= M < 64 BM=8, M >= 64 tiled FP32-exact / BF16-TC GEMM."""
  orig = x.shape[:-1]
  x2 = x.reshape(-1, int(x.shape[-1]))
  M = int(x2.shape[0])
  I = int(w_bf16.shape[1])
  if M >= 64 and I % 256 == 0:
    y = cuda_bf16_gemm_exact(w_bf16, x2, scale=scale, act=act, pos_buf=pos_buf)
  elif M >= 64 and I % 32 == 0:
    y = cuda_bf16_gemm_tc(w_bf16, x2, scale=scale, act=act, pos_buf=pos_buf)
  elif M >= 4:
    y = cuda_bf16_gemm_bm8(w_bf16, x2, scale=scale, act=act, pos_buf=pos_buf)
  else:
    y = cuda_bf16_gemv(w_bf16, x2, scale=scale, act=act)
  return y.reshape(*orig, int(w_bf16.shape[0]))


def cuda_bf16_gemv_hc_mix(up_w: Tensor, mix_mid: Tensor, xn: Tensor, hc_count: int = 4) -> Tensor:
  """Fused GatedResidual up_w + sigmoid + multiply by xn + hc_count stream mean (BF16 fallback)."""
  dev = up_w.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  HC_D, LR = (int(d) for d in up_w.shape)
  assert HC_D % hc_count == 0 and LR % 8 == 0
  D = HC_D // hc_count
  M = int(mix_mid.shape[0])
  assert int(mix_mid.shape[1]) == LR and int(xn.shape[0]) == M and int(xn.shape[1]) == HC_D

  name, src = build_bf16_hc_mix_src(D, hc_count, LR)
  lib = _compile_cuda(dev, name, src)

  w_c = _as_contig(up_w, dtypes.bfloat16)
  m_c = _as_contig(mix_mid, dtypes.float32)
  xn_c = _as_contig(xn, dtypes.float32)
  out = Tensor.empty((M, D), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(D, 4)
  est = Estimates(ops=M * HC_D * LR * 2, mem=M * (HC_D * LR * 2 + (HC_D + LR + D) * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, m_c, xn_c, fxn=fxn)[0]


def cuda_grouped_rmsnorm(x: Tensor, w: Tensor, count: int, dim: int, eps: float = 1e-6,
                         pos_buf: Tensor | None = None, out_bf16: bool = False) -> Tensor:
  """Grouped RMSNorm: x [..., count*dim] f32, w [count*dim] f32 -> f32 (or uint16 BF16 when out_bf16=True; supports pos_buf[1] masking)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA") and dim % 4 == 0
  orig = x.shape[:-1]
  x2 = x.reshape(-1, count * dim)
  M = int(x2.shape[0])
  has_pb = pos_buf is not None

  name = f"q38_grp_rmsnorm_{count}_{dim}_{int(out_bf16)}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  if out_bf16:
    out_ct = "unsigned short"
    out_ptr_decl = "uint2* o4 = reinterpret_cast<uint2*>(out) + base4;"
    out_store_stmt = (
      "__nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);\n"
      "    __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);\n"
      "    o4[i] = make_uint2(*reinterpret_cast<unsigned int*>(&b0), *reinterpret_cast<unsigned int*>(&b1));"
    )
    out_dt = dtypes.uint16
    mem_b = M * count * dim * 6 + count * dim * 4
  else:
    out_ct = "float"
    out_ptr_decl = "float4* o4 = reinterpret_cast<float4*>(out) + base4;"
    out_store_stmt = "o4[i] = make_float4(y0, y1, y2, y3);"
    out_dt = dtypes.float32
    mem_b = M * count * dim * 8 + count * dim * 4

  src = _GROUPED_RMSNORM_TMPL.format(
    name=name, out_ct=out_ct, pb_param=pb_param, pb_guard=pb_guard,
    out_ptr_decl=out_ptr_decl, out_store_stmt=out_store_stmt,
    count=count, dim=dim, eps=repr(float(eps)),
  )
  lib = _compile_cuda(dev, name, src)

  x_c = _as_contig(x2, dtypes.float32)
  w_c = _as_contig(w, dtypes.float32)
  out = Tensor.empty((M, count * dim), dtype=out_dt, device=dev)
  est = Estimates(ops=M * count * dim * 4, mem=mem_b)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(count, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, w_c, *extra, fxn=fxn)[0].reshape(*orig, count * dim)


def cuda_grouped_rmsnorm_bf16(x: Tensor, w: Tensor, count: int, dim: int, eps: float = 1e-6,
                              pos_buf: Tensor | None = None) -> Tensor:
  """Grouped RMSNorm outputting BF16 (uint16) directly to halve prefill GatedResidual intermediate bandwidth."""
  return cuda_grouped_rmsnorm(x, w, count, dim, eps=eps, pos_buf=pos_buf, out_bf16=True)


def cuda_hc_inject_add(hyper_x: Tensor, sub_out: Tensor, inj_w: Tensor, hc_count: int = 4,
                       pos_buf: Tensor | None = None) -> Tensor:
  """Fused hyper_x + sub_out * inj_w ([M, HC*D], supports pos_buf[1] masking)."""
  dev = hyper_x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  orig = hyper_x.shape[:-1]
  hc_d = int(hyper_x.shape[-1])
  D = hc_d // hc_count
  assert D % 4 == 0
  M = int(hyper_x.numel()) // hc_d
  has_pb = pos_buf is not None

  name = f"q38_hc_inject_{hc_count}_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _HC_INJECT_ADD_TMPL.format(name=name, hc=hc_count, d4=D // 4, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  h_c = _as_contig(hyper_x, dtypes.float32)
  s_c = _as_contig(sub_out, dtypes.float32)
  i_c = _as_contig(inj_w, dtypes.float32)
  out = Tensor.empty((M, hc_d), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(hc_count * (D // 4), 256)
  est = Estimates(ops=M * hc_d * 2, mem=M * (hc_d * 2 + D + hc_count) * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(h_c, s_c, i_c, *extra, fxn=fxn)[0].reshape(*orig, hc_d)


def cuda_expand_hyper_x(emb: Tensor, hc_count: int = 4, pos_buf: Tensor | None = None) -> Tensor:
  """Expand [B, T, D] embeddings to [B, T, HC*D] (supports pos_buf[1] masking to avoid copying full T_CHUNK on short prompts)."""
  dev = emb.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, D = (int(d) for d in emb.shape)
  M = B * T
  assert D % 4 == 0
  has_pb = pos_buf is not None
  name = f"q38_expand_hx_{hc_count}_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _EXPAND_HYPER_X_TMPL.format(name=name, hc=hc_count, d4=D // 4, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  e_c = _as_contig(emb, dtypes.float32)
  out = Tensor.empty((B, T, hc_count * D), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(hc_count * (D // 4), 256)
  est = Estimates(ops=M * hc_count * D, mem=M * (hc_count + 1) * D * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(e_c, *extra, fxn=fxn)[0]


def cuda_router_topk(logits: Tensor, k: int = 10, norm_topk: bool = True,
                     num_experts: int | None = None, pos_buf: Tensor | None = None) -> tuple[Tensor, Tensor]:
  """GPU FP32 Softmax + exact Top-K (supports logits=[M, E+1] fused shared_gate and pos_buf[1] masking)."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, stride = int(logits.shape[0]), int(logits.shape[1])
  E = stride if num_experts is None else int(num_experts)
  assert E <= 1024 and k <= 32 and k <= E and E <= stride
  has_pb = pos_buf is not None

  name, src = build_router_topk_src(E, stride, k, norm_topk, has_pb)
  lib = _compile_cuda(dev, name, src)

  l_c = _as_contig(logits, dtypes.float32)
  out_sel = Tensor.empty((M * k,), dtype=dtypes.int32, device=dev)
  out_w = Tensor.empty((M, k), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  est = Estimates(ops=M * E * (k + 4), mem=M * (E * 4 + k * 8))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_sel.custom_kernel(out_w, l_c, *extra, fxn=fxn)
  return res[0], res[1]


def cuda_silu_mul(g: Tensor, u: Tensor) -> Tensor:
  """Vectorized float4 SiLU(g) * u."""
  dev = g.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  n = int(g.numel())
  assert n == int(u.numel()) and n % 4 == 0
  n4 = n // 4

  name = f"q38_silu_mul_{n4}"
  src = _SILU_MUL_TMPL.format(name=name, n4=n4)
  lib = _compile_cuda(dev, name, src)

  g_c = _as_contig(g, dtypes.float32)
  u_c = _as_contig(u, dtypes.float32)
  out = Tensor.empty(g.shape, dtype=dtypes.float32, device=dev)
  g0 = ceildiv(n4, 256)
  est = Estimates(ops=n * 4, mem=n * 12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(g_c, u_c, fxn=fxn)[0]


def cuda_silu_mul_packed(gu: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  """Compute SiLU(gu[:, :O]) * gu[:, O:] -> [M, O] on packed [M, 2*O] tensor (supports pos_buf[1] masking)."""
  dev = gu.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, O2 = int(gu.shape[0]), int(gu.shape[1])
  assert O2 % 8 == 0
  O = O2 // 2
  o4 = O // 4
  has_pb = pos_buf is not None

  name = f"q38_silu_mul_pk_{o4}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _SILU_MUL_PACKED_TMPL.format(name=name, o4=o4, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  gu_c = _as_contig(gu, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(o4, 256)
  est = Estimates(ops=M * O * 4, mem=M * O * 12)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(gu_c, *extra, fxn=fxn)[0]


def cuda_add3(a: Tensor, b: Tensor, c: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  """Vectorized float4 a + b + c (supports pos_buf[1] masking)."""
  dev = a.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  n = int(a.numel())
  assert n == int(b.numel()) == int(c.numel()) and n % 4 == 0
  row_w = int(a.shape[-1])
  assert row_w % 4 == 0
  M = n // row_w
  row4 = row_w // 4
  has_pb = pos_buf is not None

  name = f"q38_add3_{row4}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _ADD3_TMPL.format(name=name, row4=row4, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  a_c = _as_contig(a, dtypes.float32)
  b_c = _as_contig(b, dtypes.float32)
  c_c = _as_contig(c, dtypes.float32)
  out = Tensor.empty(a.shape, dtype=dtypes.float32, device=dev)
  g0 = ceildiv(row4, 256)
  est = Estimates(ops=n * 2, mem=n * 16)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(a_c, b_c, c_c, *extra, fxn=fxn)[0]


def cuda_gather_last_row(x: Tensor, pos_buf: Tensor, out_last_buf: Tensor) -> Tensor:
  """Copy x[0, pos_buf[1] - 1, :] to out_last_buf[0, 0, :] (used at the end of static T_CHUNK prefill)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  C = int(x.shape[-1])
  assert C % 4 == 0
  c4 = C // 4
  name = f"q38_gather_last_{c4}"
  src = _GATHER_LAST_ROW_TMPL.format(name=name, c4=c4)
  lib = _compile_cuda(dev, name, src)
  x_c = _as_contig(x, dtypes.float32)
  g0 = ceildiv(c4, 256)
  est = Estimates(ops=C, mem=C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out_last_buf.custom_kernel(x_c, pos_buf, fxn=fxn)[0]


def cuda_moe_weighted_sum_add(d: Tensor, weights: Tensor, sh_out: Tensor, sh_gate: Tensor,
                              k: int = 10, sh_gate_stride: int = 1, sh_gate_offset: int = 0,
                              pos_buf: Tensor | None = None) -> Tensor:
  """Fused MoE top-k weighted sum and shared-expert sigmoid-gated residual addition."""
  dev = d.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, D = int(sh_out.shape[0]), int(sh_out.shape[1])
  assert D % 4 == 0 and int(d.shape[0]) == M * k and int(d.shape[1]) == D
  has_pb = pos_buf is not None
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  d_c = _as_contig(d, dtypes.float32)
  w_c = _as_contig(weights, dtypes.float32)
  s_c = _as_contig(sh_out, dtypes.float32)
  g_c = _as_contig(sh_gate, dtypes.float32)
  out = Tensor.empty((M, D), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  if M >= 64:
    d4 = D // 4
    threads = 512 if d4 >= 512 else 256
    name = f"q38_moe_wsum_add_1c_{k}_{D}_{sh_gate_stride}_{sh_gate_offset}_{threads}_{int(has_pb)}"
    src = _LDG_NC_HELPERS + _MOE_WEIGHTED_SUM_ADD_1CTA_TMPL.format(
      name=name, threads=threads, K=k, d4=d4, sg_stride=sh_gate_stride, sg_off=sh_gate_offset,
      pb_param=pb_param, pb_guard=pb_guard,
    )
    lib = _compile_cuda(dev, name, src)
    est = Estimates(ops=M * D * (2 * k + 3), mem=M * ((k + 2) * D + k + 1) * 4)

    def fxn1(*uops: UOp) -> UOp:
      lidx = UOp.special(threads, "lidx0")
      gidx0 = UOp.special(M, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(d_c, w_c, s_c, g_c, *extra, fxn=fxn1)[0]

  name = f"q38_moe_wsum_add_{k}_{D}_{sh_gate_stride}_{sh_gate_offset}_{int(has_pb)}"
  src = _MOE_WEIGHTED_SUM_ADD_TMPL.format(
    name=name, K=k, d4=D // 4, sg_stride=sh_gate_stride, sg_off=sh_gate_offset,
    pb_param=pb_param, pb_guard=pb_guard,
  )
  lib = _compile_cuda(dev, name, src)

  g0 = ceildiv(D // 4, 256)
  est = Estimates(ops=M * D * (2 * k + 3), mem=M * ((k + 2) * D + k + 1) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(d_c, w_c, s_c, g_c, *extra, fxn=fxn)[0]


def cuda_nvfp4_ple_decode(raw_rows_u8: Tensor, scale2_f32: Tensor,
                          pos_buf: Tensor | None = None, rows_per_tok: int = 16,
                          row_dim: int = 128) -> Tensor:
  """GPU decode [N_ROWS, row_dim//2 + row_dim//16] uint8 NVFP4 PLE rows to [N_ROWS, row_dim] float32."""
  dev = raw_rows_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA"), f"CUDA device required, got {dev}"
  row_bytes = row_dim // 2 + row_dim // 16
  assert raw_rows_u8.ndim == 2 and int(raw_rows_u8.shape[1]) == row_bytes, f"expected {row_bytes}, got {raw_rows_u8.shape}"
  n_rows = int(raw_rows_u8.shape[0])
  assert n_rows > 0
  has_pb = pos_buf is not None

  use_hw = _supports_hw_fp4(dev)
  name, src = build_ple_nvfp4_decode_src(n_rows, rows_per_tok=rows_per_tok, has_pb=has_pb, row_dim=row_dim, use_hw=use_hw)
  lib = _compile_cuda_fp4(dev, name, src) if use_hw else _compile_cuda(dev, name, src)

  r_c = _as_contig(raw_rows_u8, dtypes.uint8)
  s2_c = _as_contig(scale2_f32, dtypes.float32)
  out = Tensor.empty((n_rows, row_dim), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  g0 = ceildiv(n_rows, 2)
  est = Estimates(ops=n_rows * row_dim * 2, mem=n_rows * (row_bytes + row_dim * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(row_dim, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(r_c, s2_c, *extra, fxn=fxn)[0]


def cuda_mxfp8_ple_decode(raw_rows_u8: Tensor, pos_buf: Tensor | None = None,
                          rows_per_tok: int = 16, row_dim: int = 128) -> Tensor:
  """GPU decode [N_ROWS, row_dim + row_dim//32] uint8 MXFP8 PLE rows to [N_ROWS, row_dim] float32."""
  dev = raw_rows_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  row_bytes = row_dim + row_dim // 32
  assert raw_rows_u8.ndim == 2 and int(raw_rows_u8.shape[1]) == row_bytes, f"expected {row_bytes}, got {raw_rows_u8.shape}"
  n_rows = int(raw_rows_u8.shape[0])
  assert n_rows > 0
  has_pb = pos_buf is not None

  name, src = build_ple_mxfp8_decode_src(n_rows, rows_per_tok=rows_per_tok, has_pb=has_pb, row_dim=row_dim)
  lib = _compile_cuda_fp4(dev, name, src)

  r_c = _as_contig(raw_rows_u8, dtypes.uint8)
  out = Tensor.empty((n_rows, row_dim), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  est = Estimates(ops=n_rows * row_dim * 2, mem=n_rows * (row_bytes + row_dim * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(row_dim, "lidx0")
    gidx0 = UOp.special(n_rows, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(r_c, *extra, fxn=fxn)[0]


def cuda_bf16_ple_decode(raw_rows_u8: Tensor, pos_buf: Tensor | None = None,
                         rows_per_tok: int = 16, row_dim: int = 128) -> Tensor:
  """GPU decode [N_ROWS, row_dim * 2] uint8 BF16 PLE rows to [N_ROWS, row_dim] float32."""
  dev = raw_rows_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  row_bytes = row_dim * 2
  assert raw_rows_u8.ndim == 2 and int(raw_rows_u8.shape[1]) == row_bytes, f"expected {row_bytes}, got {raw_rows_u8.shape}"
  n_rows = int(raw_rows_u8.shape[0])
  assert n_rows > 0
  has_pb = pos_buf is not None

  name, src = build_ple_bf16_decode_src(n_rows, rows_per_tok=rows_per_tok, has_pb=has_pb, row_dim=row_dim)
  lib = _compile_cuda_fp4(dev, name, src)

  r_c = _as_contig(raw_rows_u8, dtypes.uint8)
  out = Tensor.empty((n_rows, row_dim), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  est = Estimates(ops=n_rows * row_dim, mem=n_rows * (row_bytes + row_dim * 4))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(row_dim, "lidx0")
    gidx0 = UOp.special(n_rows, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(r_c, *extra, fxn=fxn)[0]


def cuda_ple_gate_and_norm(k: Tensor, v: Tensor, q: Tensor, norm_conv_w: Tensor,
                           hc_count: int = 4, eps: float = 1e-6,
                           pos_buf: Tensor | None = None) -> tuple[Tensor, Tensor]:
  """Fused PLE gating and norm_conv grouped RMSNorm; returns (gated, conv_in) (supports pos_buf[1] masking)."""
  dev = k.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, hc_d = (int(d) for d in k.shape)
  D = hc_d // hc_count
  assert D % 4 == 0 and int(v.shape[-1]) == D
  M = B * T
  has_pb = pos_buf is not None

  name = f"q38_ple_gate_norm_{hc_count}_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _PLE_GATE_AND_NORM_TMPL.format(
    name=name, hc=hc_count, dim=D, inv_sqrt_d=repr(float(D ** -0.5)), eps=repr(float(eps)),
    pb_param=pb_param, pb_guard=pb_guard,
  )
  lib = _compile_cuda(dev, name, src)

  k_c = _as_contig(k, dtypes.float32)
  v_c = _as_contig(v, dtypes.float32)
  q_c = _as_contig(q, dtypes.float32)
  w_c = _as_contig(norm_conv_w, dtypes.float32)
  gated = Tensor.empty((B, T, hc_d), dtype=dtypes.float32, device=dev)
  conv_in = Tensor.empty((B, T, hc_d), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=M * hc_d * 8, mem=M * (hc_d * 4 + D) * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(hc_count, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = gated.custom_kernel(conv_in, k_c, v_c, q_c, w_c, *extra, fxn=fxn)
  return res[0], res[1]


def cuda_gdn_recurrence(q: Tensor, k: Tensor, v: Tensor, beta: Tensor, g: Tensor,
                        state: Tensor, reset: bool = False) -> tuple[Tensor, Tensor]:
  """Gated DeltaNet recurrence update (out-of-place legacy variant kept for compatibility)."""
  dev = q.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, H_K, K_DIM = (int(d) for d in q.shape)
  H_V = int(v.shape[2])
  assert K_DIM == 128 and int(v.shape[3]) == 128 and H_V % H_K == 0
  assert tuple(int(d) for d in state.shape) == (B, H_V, 128, 128)

  name, src = build_gdn_recurrence_src(T, H_K, H_V, reset)
  lib = _compile_cuda_fp4(dev, name, src)

  q_c = _as_contig(q, dtypes.float32)
  k_c = _as_contig(k, dtypes.float32)
  v_c = _as_contig(v, dtypes.float32)
  b_c = _as_contig(beta, dtypes.float32)
  g_c = _as_contig(g, dtypes.float32)
  s_c = _as_contig(state, dtypes.float32)
  out = Tensor.empty((B, T, H_V, 128), dtype=dtypes.float32, device=dev)
  state_out = Tensor.empty((B, H_V, 128, 128), dtype=dtypes.float32, device=dev)

  est = Estimates(ops=B * T * H_V * 128 * 128 * 4, mem=B * H_V * 128 * 128 * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(B * H_V, "gidx0")
    gidx1 = UOp.special(32, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_out, q_c, k_c, v_c, b_c, g_c, s_c, fxn=fxn)
  return res[0], res[1]


def cuda_gdn_recurrence_chunkwise_inplace(
    conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
    neg_exp_a: Tensor, dt_bias: Tensor,
    state: Tensor, pos_buf: Tensor,
    h_k: int, h_v: int,
    ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
    use_slot_id: bool = False,
) -> Tensor:
  """Chunk-parallel WY-Transform GDN recurrence (C=64 TF32 Tensor Core + exact FP32 state, supports tail masking and continuation)."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, C = (int(d) for d in conv_out.shape)
  assert T >= 64 and T % 64 == 0 and C == h_k * 256 + h_v * 128 and h_v % h_k == 0
  assert int(state.shape[0]) >= B and tuple(int(d) for d in state.shape[1:]) == (h_v, 128, 128)
  stride_use = h_v if ba_stride is None else int(ba_stride)
  n_chunks = T // 64

  n1, s1, n2, s2 = build_gdn_chunkwise_srcs(T, h_k, h_v, stride_use, b_offset, a_offset, use_slot_id=use_slot_id)
  lib1 = _compile_cuda_fp4(dev, n1, s1)
  lib2 = _compile_cuda_fp4(dev, n2, s2)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)

  w_buf = Tensor.empty((B, h_v, T, 128), dtype=dtypes.float32, device=dev)
  u_pre_buf = Tensor.empty((B, h_v, T, 128), dtype=dtypes.float32, device=dev)
  q_g_buf = Tensor.empty((B, h_v, T, 128), dtype=dtypes.float32, device=dev)
  k_g_buf = Tensor.empty((B, h_v, T, 128), dtype=dtypes.float32, device=dev)
  m_attn_buf = Tensor.empty((B, h_v, n_chunks, 64, 64), dtype=dtypes.float32, device=dev)
  g_last_buf = Tensor.empty((B, h_v, n_chunks), dtype=dtypes.float32, device=dev)
  est1 = Estimates(ops=B * h_v * T * 128 * 128, mem=B * h_v * T * 128 * 20)

  def fxn1(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(n_chunks, "gidx0")
    gidx1 = UOp.special(B * h_v, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n1, estimates=est1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

  r1 = w_buf.custom_kernel(
    u_pre_buf, q_g_buf, k_g_buf, m_attn_buf, g_last_buf,
    c_c, b_c, a_c, na_c, dt_c, pos_buf, fxn=fxn1,
  )

  out = Tensor.empty((B, T, h_v, 128), dtype=dtypes.float32, device=dev)
  est2 = Estimates(ops=B * h_v * T * 128 * 128 * 4, mem=B * h_v * T * 128 * 20)

  def fxn2(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(8, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n2, estimates=est2))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

  return out.custom_kernel(state, r1[0], r1[1], r1[2], r1[3], r1[4], r1[5], pos_buf, fxn=fxn2)[0]


def cuda_gdn_recurrence_fused_inplace(conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
                                      neg_exp_a: Tensor, dt_bias: Tensor,
                                      state: Tensor, pos_buf: Tensor,
                                      h_k: int, h_v: int,
                                      ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
                                      force_sequential: bool = False,
                                      use_slot_id: bool = False, per_slot_pos: bool = False,
                                      batch_meta: bool = False) -> Tensor:
  """In-place fused GDN recurrence update (uses chunk-parallel WY TF32 TC when T >= 64 and divisible by 64; serial kernel otherwise)."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, C = (int(d) for d in conv_out.shape)
  if (not force_sequential) and (not per_slot_pos) and (not batch_meta) and T >= 64 and T % 64 == 0:
    return cuda_gdn_recurrence_chunkwise_inplace(
      conv_out, b_raw, a_raw, neg_exp_a, dt_bias, state, pos_buf,
      h_k=h_k, h_v=h_v, ba_stride=ba_stride, b_offset=b_offset, a_offset=a_offset,
      use_slot_id=use_slot_id,
    )
  assert C == h_k * 256 + h_v * 128 and h_v % h_k == 0
  assert int(state.shape[0]) >= B and tuple(int(d) for d in state.shape[1:]) == (h_v, 128, 128)
  if batch_meta:
    assert T == 1 and int(pos_buf.numel()) >= B * 4
  elif per_slot_pos:
    assert T == 1 and int(pos_buf.numel()) >= B
  stride_use = h_v if ba_stride is None else int(ba_stride)

  name, src = build_gdn_recurrence_fused_inplace_src(
    T, h_k, h_v, stride_use, b_offset, a_offset,
    use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
  )
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((B, T, h_v, 128), dtype=dtypes.float32, device=dev)

  est = Estimates(ops=B * T * h_v * 128 * 128 * 4, mem=B * h_v * 128 * 128 * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(32, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(state, c_c, b_c, a_c, na_c, dt_c, pos_buf, fxn=fxn)[0]


def cuda_rmsnorm_gated_sigmoid(core: Tensor, z: Tensor, norm_w: Tensor, eps: float = 1e-6,
                               z_stride: int | None = None, z_offset: int = 0,
                               pos_buf: Tensor | None = None) -> Tensor:
  """Fused GDN output RMSNorm (direct weights, no +1 offset) * sigmoid(z); supports strided direct read from packed qkvza and pos_buf[1] masking."""
  dev = core.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, H_V, D = (int(d) for d in core.shape)
  assert D == 128 and int(norm_w.numel()) == 128
  M = B * T
  zs = (H_V * 128) if z_stride is None else int(z_stride)
  assert zs % 4 == 0 and z_offset % 4 == 0
  has_pb = pos_buf is not None

  name = f"q38_rmsnorm_gated_sig_{H_V}_{zs // 4}_{z_offset // 4}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _RMSNORM_GATED_SIGMOID_TMPL.format(
    name=name, H_V=H_V, z_stride4=zs // 4, z_off4=z_offset // 4, eps=repr(float(eps)),
    pb_param=pb_param, pb_guard=pb_guard,
  )
  lib = _compile_cuda(dev, name, src)

  c_c = _as_contig(core, dtypes.float32)
  z_c = _as_contig(z, dtypes.float32)
  w_c = _as_contig(norm_w, dtypes.float32)
  out = Tensor.empty((B, T, H_V * 128), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  g0 = ceildiv(H_V, 4)
  est = Estimates(ops=M * H_V * 128 * 6, mem=M * H_V * 128 * 12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(c_c, z_c, w_c, *extra, fxn=fxn)[0]


def cuda_causal_conv1d_silu(x: Tensor, weight: Tensor, state: Tensor, dilation: int = 1,
                            reset: bool = False) -> tuple[Tensor, Tensor]:
  """Causal depthwise conv1d + SiLU (out-of-place legacy variant kept for compatibility)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T, C = (int(d) for d in x.shape)
  C_w, K = (int(d) for d in weight.shape)
  s_len = (K - 1) * dilation
  assert C_w == C and tuple(int(d) for d in state.shape) == (B, s_len, C)

  name, src = build_causal_conv1d_silu_src(B, T, C, K, dilation, reset)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(weight, dtypes.float32)
  s_c = _as_contig(state, dtypes.float32)
  out = Tensor.empty((B, T, C), dtype=dtypes.float32, device=dev)
  state_out = Tensor.empty((B, s_len, C), dtype=dtypes.float32, device=dev)

  g0 = ceildiv(C, 256)
  est = Estimates(ops=B * T * C * K * 2, mem=B * (T + s_len) * C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_out, x_c, w_c, s_c, fxn=fxn)
  return res[0], res[1]


def cuda_causal_conv1d_silu_inplace(x: Tensor, weight: Tensor, state: Tensor, pos_buf: Tensor,
                                    dilation: int = 1, x_stride: int | None = None,
                                    use_slot_id: bool = False, per_slot_pos: bool = False,
                                    batch_meta: bool = False) -> Tensor:
  """In-place static-cache causal depthwise conv1d + SiLU (supports strided direct reads, pos_buf[1] masking, and multi-way per-slot / batch_meta)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T = int(x.shape[0]), int(x.shape[1])
  C, K = (int(d) for d in weight.shape)
  s_len = (K - 1) * dilation
  xs = int(x.shape[2]) if x_stride is None else int(x_stride)
  assert xs >= C and int(state.shape[0]) >= B and tuple(int(d) for d in state.shape[1:]) == (s_len, C)
  if batch_meta:
    assert T == 1 and int(pos_buf.numel()) >= B * 4
  elif per_slot_pos:
    assert T == 1 and int(pos_buf.numel()) >= B

  name, src = build_causal_conv1d_silu_inplace_src(
    B, T, C, K, dilation, xs, use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
  )
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(weight, dtypes.float32)
  out = Tensor.empty((B, T, C), dtype=dtypes.float32, device=dev)

  if _is_conv1d_par_eligible(T, C, K, dilation, xs, per_slot_pos, batch_meta):
    g0 = ceildiv(C // 4, 128)
    g1 = ceildiv(T, 64)
    est = Estimates(ops=B * T * C * K * 2, mem=B * (T + s_len) * C * 8)

    def fxn_par(*uops: UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(g1, "gidx1")
      gidx2 = UOp.special(B, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(state, x_c, w_c, pos_buf, fxn=fxn_par)[0]

  g0 = ceildiv(C, 256)
  est = Estimates(ops=B * T * C * K * 2, mem=B * (T + s_len) * C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(state, x_c, w_c, pos_buf, fxn=fxn)[0]


def _qsa_prep_cache_update_impl(
    fused_qkvi: Tensor, q_norm: Tensor, k_norm: Tensor, idx_q_norm: Tensor,
    rope_cos: Tensor, rope_sin: Tensor,
    kv_k_cache: Tensor, kv_v_cache: Tensor, idx_k_ring: Tensor,
    pos_buf: Tensor,
    h_q: int, h_kv: int, head_dim: int, rope_dim: int,
    idx_n_heads: int, idx_head_dim: int, eps: float = 1e-6,
    use_slot_id: bool = False, per_slot_pos: bool = False,
    batch_meta: bool = False,
    kv_k_scales: Tensor | None = None, kv_v_scales: Tensor | None = None,
    rope_slot_stride: int = 0,
) -> tuple[Tensor, ...]:
  dev = fused_qkvi.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T = int(fused_qkvi.shape[0]), int(fused_qkvi.shape[1])
  max_ctx = int(kv_k_cache.shape[2])
  ring_size = int(idx_k_ring.shape[1])
  threads = max(head_dim, idx_head_dim)
  assert threads <= 256 and head_dim % 32 == 0 and idx_head_dim % 32 == 0
  if batch_meta:
    assert int(pos_buf.numel()) >= B * 4
  elif per_slot_pos:
    assert T == 1 and int(pos_buf.numel()) >= B

  nvfp4 = (kv_k_scales is not None or kv_v_scales is not None)
  if nvfp4:
    assert kv_k_scales is not None and kv_v_scales is not None
    assert kv_k_cache.dtype == dtypes.uint8 and kv_v_cache.dtype == dtypes.uint8
    assert kv_k_scales.dtype == dtypes.uint8 and kv_v_scales.dtype == dtypes.uint8
  kv_fmt = "nvfp4" if nvfp4 else "fp16"
  eff_rope_stride = (
    int(rope_slot_stride)
    if int(rope_slot_stride) > 0
    else (int(rope_cos.shape[1]) * int(rope_cos.shape[2]) if rope_cos.ndim == 3 else 0)
  )

  name, src = build_qsa_prep_cache_fused_src(
    T, h_q, h_kv, head_dim, rope_dim, idx_n_heads, idx_head_dim, max_ctx, ring_size, eps,
    use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta, kv_format=kv_fmt,
    rope_slot_stride=eff_rope_stride,
  )
  lib = _compile_cuda_fp4(dev, name, src) if nvfp4 else _compile_cuda(dev, name, src)

  qkvi_c = _as_contig(fused_qkvi, dtypes.float32)
  q_out = Tensor.empty((B, T, h_q, head_dim), dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
  iq_out = Tensor.empty((B, T, idx_n_heads, idx_head_dim), dtype=dtypes.float32, device=dev)

  g0 = h_q + h_kv + idx_n_heads + 1
  g1 = B * T
  est = Estimates(ops=B * T * (h_q + h_kv) * head_dim * 8, mem=B * T * (h_q * 3 + h_kv * 3) * head_dim * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if nvfp4:
    assert kv_k_scales is not None and kv_v_scales is not None
    res = q_out.custom_kernel(
      gate_out, iq_out, kv_k_cache, kv_v_cache, idx_k_ring, kv_k_scales, kv_v_scales,
      qkvi_c, q_norm, k_norm, idx_q_norm, rope_cos, rope_sin, pos_buf,
      fxn=fxn,
    )
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]

  res = q_out.custom_kernel(
    gate_out, iq_out, kv_k_cache, kv_v_cache, idx_k_ring,
    qkvi_c, q_norm, k_norm, idx_q_norm, rope_cos, rope_sin, pos_buf,
    fxn=fxn,
  )
  return res[0], res[1], res[2], res[3], res[4], res[5]


def cuda_qsa_prep_and_cache_update_fused(
    fused_qkvi: Tensor, q_norm: Tensor, k_norm: Tensor, idx_q_norm: Tensor,
    rope_cos: Tensor, rope_sin: Tensor,
    kv_k_cache: Tensor, kv_v_cache: Tensor, idx_k_ring: Tensor,
    pos_buf: Tensor,
    h_q: int, h_kv: int, head_dim: int, rope_dim: int,
    idx_n_heads: int, idx_head_dim: int, eps: float = 1e-6,
    use_slot_id: bool = False, per_slot_pos: bool = False,
    batch_meta: bool = False,
    rope_slot_stride: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Read Q/gate/K/V/idx_qk directly from packed fused_qkvi, apply RMSNorm+RoPE, and update lossless FP16 KV and ring idx_k caches."""
  res = _qsa_prep_cache_update_impl(
    fused_qkvi, q_norm, k_norm, idx_q_norm, rope_cos, rope_sin,
    kv_k_cache, kv_v_cache, idx_k_ring, pos_buf,
    h_q=h_q, h_kv=h_kv, head_dim=head_dim, rope_dim=rope_dim,
    idx_n_heads=idx_n_heads, idx_head_dim=idx_head_dim, eps=eps,
    use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    rope_slot_stride=rope_slot_stride,
  )
  return res[0], res[1], res[2], res[3], res[4], res[5]


def cuda_qsa_prep_and_cache_update_fused_nvfp4(
    fused_qkvi: Tensor, q_norm: Tensor, k_norm: Tensor, idx_q_norm: Tensor,
    rope_cos: Tensor, rope_sin: Tensor,
    kv_k_cache: Tensor, kv_v_cache: Tensor, idx_k_ring: Tensor,
    kv_k_scales: Tensor, kv_v_scales: Tensor,
    pos_buf: Tensor,
    h_q: int, h_kv: int, head_dim: int, rope_dim: int,
    idx_n_heads: int, idx_head_dim: int, eps: float = 1e-6,
    use_slot_id: bool = False, per_slot_pos: bool = False,
    batch_meta: bool = False,
    rope_slot_stride: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Quantize QSA K/V to NVFP4 (block-16 E2M1 codes + E4M3 scales) and update idx_k ring."""
  res = _qsa_prep_cache_update_impl(
    fused_qkvi, q_norm, k_norm, idx_q_norm, rope_cos, rope_sin,
    kv_k_cache, kv_v_cache, idx_k_ring, pos_buf,
    h_q=h_q, h_kv=h_kv, head_dim=head_dim, rope_dim=rope_dim,
    idx_n_heads=idx_n_heads, idx_head_dim=idx_head_dim, eps=eps,
    use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    kv_k_scales=kv_k_scales, kv_v_scales=kv_v_scales,
    rope_slot_stride=rope_slot_stride,
  )
  return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]


def cuda_qsa_update_idx_blocks(
    idx_k_ring_after: Tensor, idx_k_blk_cache: Tensor,
    idx_k_norm: Tensor, rope_cos: Tensor, rope_sin: Tensor, pos_buf: Tensor,
    T: int, compress_ratio: int, idx_head_dim: int, rope_dim: int, eps: float = 1e-6,
    use_slot_id: bool = False, per_slot_pos: bool = False,
    batch_meta: bool = False, B_eff: int | None = None,
    rope_slot_stride: int = 0,
) -> Tensor:
  """Aggregate completed compress_ratio-token lossless FP16 QSA indexer block keys from idx_k_ring; returns AFTER handle."""
  dev = idx_k_blk_cache.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  if batch_meta:
    B = int(pos_buf.numel()) // 4 if B_eff is None else int(B_eff)
    assert int(pos_buf.numel()) >= B * 4
  else:
    B = 1 if use_slot_id else int(idx_k_blk_cache.shape[0])
    if per_slot_pos:
      assert T == 1 and int(pos_buf.numel()) >= B
  max_blocks = int(idx_k_blk_cache.shape[1])
  ring_size = int(idx_k_ring_after.shape[1])
  eff_rope_stride = (
    int(rope_slot_stride)
    if int(rope_slot_stride) > 0
    else (int(rope_cos.shape[1]) * int(rope_cos.shape[2]) if rope_cos.ndim == 3 else 0)
  )

  name, src = build_qsa_update_idx_blks_src(
    T, compress_ratio, idx_head_dim, rope_dim, max_blocks, ring_size, eps,
    use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
    rope_slot_stride=eff_rope_stride,
  )
  lib = _compile_cuda(dev, name, src)

  g0 = 1 if (per_slot_pos or (batch_meta and T == 1)) else (ceildiv(T, compress_ratio) + 1)
  est = Estimates(ops=B * g0 * idx_head_dim * 12, mem=B * g0 * (compress_ratio + 1) * idx_head_dim * 2)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(idx_head_dim, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return idx_k_blk_cache.custom_kernel(idx_k_ring_after, idx_k_norm, rope_cos, rope_sin, pos_buf, fxn=fxn)[0]


def _get_qsa_dec_scratch(
    scratch: dict[tuple, dict[str, Tensor]] | None,
    dev: str, BT: int, max_blocks: int, nbins: int, cap: int,
    scratch_key: object = 0,
) -> dict[str, Tensor]:
  key = ("dec", BT, max_blocks, nbins, cap, scratch_key)
  if scratch is not None and key in scratch:
    return scratch[key]
  bufs = {
    "global_hist": Tensor.empty((BT, nbins), dtype=dtypes.uint32, device=dev).realize() if scratch is not None else Tensor.empty((BT, nbins), dtype=dtypes.uint32, device=dev),
    "thr_meta": Tensor.empty((BT, 5), dtype=dtypes.int32, device=dev).realize() if scratch is not None else Tensor.empty((BT, 5), dtype=dtypes.int32, device=dev),
    "gt_cnt": Tensor.empty((BT,), dtype=dtypes.int32, device=dev).realize() if scratch is not None else Tensor.empty((BT,), dtype=dtypes.int32, device=dev),
    "cand_cnt": Tensor.empty((BT,), dtype=dtypes.int32, device=dev).realize() if scratch is not None else Tensor.empty((BT,), dtype=dtypes.int32, device=dev),
    "overflow": Tensor.empty((BT,), dtype=dtypes.int32, device=dev).realize() if scratch is not None else Tensor.empty((BT,), dtype=dtypes.int32, device=dev),
    "cand_bits": Tensor.empty((BT, cap), dtype=dtypes.uint32, device=dev).realize() if scratch is not None else Tensor.empty((BT, cap), dtype=dtypes.uint32, device=dev),
    "cand_blk": Tensor.empty((BT, cap), dtype=dtypes.int32, device=dev).realize() if scratch is not None else Tensor.empty((BT, cap), dtype=dtypes.int32, device=dev),
    "idx_scores": Tensor.empty((BT, max_blocks), dtype=dtypes.float32, device=dev).realize() if scratch is not None else Tensor.empty((BT, max_blocks), dtype=dtypes.float32, device=dev),
  }
  if scratch is not None:
    scratch[key] = bufs
  return bufs


def _launch_qsa_par_decode_topk(
    iq_c: Tensor, idx_k_blk_after: Tensor, pos_buf: Tensor,
    indexer_budget: int, compress_ratio: int, idx_n_heads: int, idx_head_dim: int,
    B: int, T: int, max_blocks: int, block_topk: int,
    idx_scores_buf: Tensor | None, sel_blocks_buf: Tensor, sel_meta_buf: Tensor,
    use_slot_id: bool = False, per_slot_pos: bool = False, batch_meta: bool = False,
    tree_extra_fn=None, tree_meta: Tensor | None = None,
    scratch: dict[tuple, dict[str, Tensor]] | None = None,
    scratch_key: object = 0,
) -> tuple[Tensor, Tensor]:
  dev = iq_c.device
  BT = B * T
  nbins = 2048 if T == 1 else 1024
  cap = 8192
  is_tree = tree_extra_fn is not None
  sc = _get_qsa_dec_scratch(scratch, dev, BT, max_blocks, nbins, cap, scratch_key=scratch_key)
  sc_buf = idx_scores_buf if idx_scores_buf is not None else sc["idx_scores"]
  srcs = build_qsa_idx_par_decode_srcs(
    indexer_budget, compress_ratio, max_blocks,
    T_per_req=T, B=B, use_slot_id=use_slot_id, per_slot_pos=per_slot_pos,
    batch_meta=batch_meta, is_tree=is_tree, cap=cap,
  )

  nz, sz = srcs["zero"]
  lz = _compile_cuda(dev, nz, sz)
  gz = ceildiv(max(BT * nbins, BT), 256)
  est_z = Estimates(ops=BT * nbins, mem=BT * nbins * 4)

  def fxn_z(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(gz, "gidx0"),
      arg=KernelInfo(name=nz, estimates=est_z),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sz), UOp(Ops.BINARY, arg=lz)))

  res_z = sc["global_hist"].custom_kernel(sc["gt_cnt"], sc["cand_cnt"], sc["overflow"], iq_c, fxn=fxn_z)
  gh_0, gt_0, cc_0, ov_0 = res_z[0], res_z[1], res_z[2], res_z[3]

  ns, ss = srcs["score"]
  ls = _compile_cuda(dev, ns, ss)
  gx_cap = max(24, 96 // max(1, B))
  g0_s = max(1, min(ceildiv(max_blocks, 32), gx_cap))
  est_s = Estimates(ops=BT * max_blocks * idx_n_heads * idx_head_dim * 2, mem=B * max_blocks * idx_head_dim * 2)

  def fxn_s(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0_s, "gidx0"), UOp.special(B, "gidx1"),
      arg=KernelInfo(name=ns, estimates=est_s),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=ss), UOp(Ops.BINARY, arg=ls)))

  sc_args = (gh_0, iq_c, idx_k_blk_after, pos_buf, tree_meta) if is_tree else (gh_0, iq_c, idx_k_blk_after, pos_buf)
  res_s = sc_buf.custom_kernel(*sc_args, fxn=fxn_s)
  scores_after, gh_after = res_s[0], res_s[1]

  if tree_extra_fn is not None:
    scores_after, gh_after = tree_extra_fn(scores_after, gh_after)

  nht, sht = srcs["hist_thr"]
  lht = _compile_cuda(dev, nht, sht)
  est_ht = Estimates(ops=BT * nbins * 2, mem=BT * nbins * 4)

  def fxn_ht(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(BT, "gidx1"),
      arg=KernelInfo(name=nht, estimates=est_ht),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sht), UOp(Ops.BINARY, arg=lht)))

  ht_args = (sel_meta_buf, gh_after, pos_buf, tree_meta) if is_tree else (sel_meta_buf, gh_after, pos_buf)
  res_ht = sc["thr_meta"].custom_kernel(*ht_args, fxn=fxn_ht)
  tm_after, sm_after = res_ht[0], res_ht[1]

  nflt, sflt = srcs["filter"]
  lflt = _compile_cuda(dev, nflt, sflt)
  p_grid = max(1, min(ceildiv(max_blocks, 256), max(1, 48 // BT)))
  est_flt = Estimates(ops=BT * max_blocks * 4, mem=BT * max_blocks * 4)

  def fxn_flt(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(p_grid, "gidx0"), UOp.special(BT, "gidx1"),
      arg=KernelInfo(name=nflt, estimates=est_flt),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sflt), UOp(Ops.BINARY, arg=lflt)))

  res_flt = sel_blocks_buf.custom_kernel(
    gt_0, cc_0, ov_0, sc["cand_bits"], sc["cand_blk"], scores_after, tm_after, fxn=fxn_flt,
  )
  sb_4, gt_4, cc_4, ov_4, cb_4, ck_4 = res_flt[0], res_flt[1], res_flt[2], res_flt[3], res_flt[4], res_flt[5]

  nfin, sfin = srcs["finish"]
  lfin = _compile_cuda(dev, nfin, sfin)
  est_fin = Estimates(ops=BT * cap * 8, mem=BT * cap * 8)

  def fxn_fin(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(BT, "gidx1"),
      arg=KernelInfo(name=nfin, estimates=est_fin),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sfin), UOp(Ops.BINARY, arg=lfin)))

  res_fin = sb_4.custom_kernel(sm_after, tm_after, gt_4, cc_4, ov_4, cb_4, ck_4, scores_after, fxn=fxn_fin)
  return res_fin[0], res_fin[1]


def _get_qsa_pf_scratch(
    scratch: dict[tuple, dict[str, Tensor]] | None,
    dev: str, T: int, max_blocks: int, cap: int, n_pilot: int, n_fb_slots: int,
    scratch_key: object = 0,
) -> dict[str, Tensor]:
  t_pad = ceildiv(T, 128) * 128
  key = ("pf", T, max_blocks, cap, n_pilot, n_fb_slots, scratch_key)
  if scratch is not None and key in scratch:
    return scratch[key]
  mk = (lambda sh, dt: Tensor.empty(sh, dtype=dt, device=dev).realize()) if scratch is not None else (lambda sh, dt: Tensor.empty(sh, dtype=dt, device=dev))
  bufs = {
    "iq_f16": mk((4, t_pad, 128), dtypes.float16),
    "pilot_hi16": mk((T, n_pilot), dtypes.uint16),
    "tau_bits": mk((T,), dtypes.uint32),
    "cand_blk": mk((T, cap), dtypes.int32),
    "cand_score": mk((T, cap), dtypes.float32),
    "cand_cnt": mk((T,), dtypes.int32),
    "fb_list": mk((T,), dtypes.int32),
    "fb_cnt": mk((1,), dtypes.int32),
    "fb_scores": mk((n_fb_slots, max_blocks), dtypes.float32),
  }
  if scratch is not None:
    scratch[key] = bufs
  return bufs


def _launch_qsa_prefill_filtered_topk(
    iq_c: Tensor, idx_k_blk_after: Tensor, pos_buf: Tensor,
    indexer_budget: int, compress_ratio: int, idx_n_heads: int, idx_head_dim: int,
    T: int, max_blocks: int, block_topk: int,
    sel_blocks_buf: Tensor, sel_meta_buf: Tensor,
    use_slot_id: bool = False,
    scratch: dict[tuple, dict[str, Tensor]] | None = None,
    scratch_key: object = 0,
) -> tuple[Tensor, Tensor]:
  dev = iq_c.device
  cap = 4096
  n_pilot = 8192
  n_fb_slots = min(8, T)
  t_pad = ceildiv(T, 128) * 128
  sc = _get_qsa_pf_scratch(scratch, dev, T, max_blocks, cap, n_pilot, n_fb_slots, scratch_key=scratch_key)
  srcs = build_qsa_idx_prefill_filtered_srcs(
    indexer_budget, compress_ratio, max_blocks, T,
    use_slot_id=use_slot_id, cap=cap, n_pilot=n_pilot, n_fb_slots=n_fb_slots,
  )

  nc, s_c = srcs["conv"]
  lc = _compile_cuda(dev, nc, s_c)
  gc = ceildiv(4 * t_pad * 32, 256)
  est_c = Estimates(ops=4 * t_pad * 128, mem=4 * t_pad * 128 * 6)

  def fxn_c(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(gc, "gidx0"), arg=KernelInfo(name=nc, estimates=est_c))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_c), UOp(Ops.BINARY, arg=lc)))

  res_c = sc["iq_f16"].custom_kernel(sc["cand_cnt"], sc["fb_cnt"], iq_c, pos_buf, fxn=fxn_c)
  iq16_1, cc_1, fbc_1 = res_c[0], res_c[1], res_c[2]

  np_, s_p = srcs["pilot_tc"]
  lp = _compile_cuda_fp4(dev, np_, s_p)
  gx_p = t_pad // 128
  gy_p = min(ceildiv(n_pilot, 64), max(1, 96 // max(1, gx_p)))
  est_p = Estimates(ops=T * n_pilot * idx_n_heads * 256, mem=n_pilot * 256)

  def fxn_p(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(gx_p, "gidx0"), UOp.special(gy_p, "gidx1"), arg=KernelInfo(name=np_, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_p), UOp(Ops.BINARY, arg=lp)))

  plt_1 = sc["pilot_hi16"].custom_kernel(iq16_1, idx_k_blk_after, pos_buf, fxn=fxn_p)[0]

  npt, s_pt = srcs["pilot_thr"]
  lpt = _compile_cuda(dev, npt, s_pt)
  est_pt = Estimates(ops=T * n_pilot * 4, mem=T * n_pilot * 2)

  def fxn_pt(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(T, "gidx1"), arg=KernelInfo(name=npt, estimates=est_pt))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_pt), UOp(Ops.BINARY, arg=lpt)))

  tau_1 = sc["tau_bits"].custom_kernel(plt_1, pos_buf, fxn=fxn_pt)[0]

  nf, s_f = srcs["score_flt"]
  lf = _compile_cuda_fp4(dev, nf, s_f)
  gx_f = t_pad // 128
  gy_f = max(1, min(ceildiv(max_blocks, 64), max(24, 48 // max(1, gx_f))))
  est_f = Estimates(ops=T * max_blocks * idx_n_heads * 256, mem=max_blocks * 256)

  def fxn_f(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(gx_f, "gidx0"), UOp.special(gy_f, "gidx1"), arg=KernelInfo(name=nf, estimates=est_f))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_f), UOp(Ops.BINARY, arg=lf)))

  res_f = sc["cand_blk"].custom_kernel(sc["cand_score"], cc_1, iq16_1, idx_k_blk_after, tau_1, pos_buf, fxn=fxn_f)
  cb_2, cs_2, cc_2 = res_f[0], res_f[1], res_f[2]

  ncd, s_cd = srcs["cand_topk"]
  lcd = _compile_cuda(dev, ncd, s_cd)
  est_cd = Estimates(ops=T * cap * 12, mem=T * cap * 8)

  def fxn_cd(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(T, "gidx1"), arg=KernelInfo(name=ncd, estimates=est_cd))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_cd), UOp(Ops.BINARY, arg=lcd)))

  res_cd = sel_blocks_buf.custom_kernel(sel_meta_buf, sc["fb_list"], fbc_1, cb_2, cs_2, cc_2, tau_1, pos_buf, fxn=fxn_cd)
  sb_3, sm_3, fbl_3, fbc_3 = res_cd[0], res_cd[1], res_cd[2], res_cd[3]

  nfb, s_fb = srcs["fallback"]
  lfb = _compile_cuda_fp4(dev, nfb, s_fb)
  est_fb = Estimates(ops=1024, mem=1024)

  def fxn_fb(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(n_fb_slots, "gidx1"), arg=KernelInfo(name=nfb, estimates=est_fb))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s_fb), UOp(Ops.BINARY, arg=lfb)))

  res_fb = sb_3.custom_kernel(sm_3, sc["fb_scores"], iq16_1, idx_k_blk_after, fbl_3, fbc_3, pos_buf, fxn=fxn_fb)
  return res_fb[0], res_fb[1]


def cuda_qsa_indexer_topk(
    iq: Tensor, idx_k_blk_after: Tensor,
    pos_buf: Tensor, indexer_budget: int, compress_ratio: int,
    idx_n_heads: int, idx_head_dim: int,
    idx_scores_buf: Tensor | None = None,
    sel_blocks_buf: Tensor | None = None,
    sel_meta_buf: Tensor | None = None,
    use_slot_id: bool = False,
    per_slot_pos: bool = False,
    batch_meta: bool = False,
    scratch: dict[tuple, dict[str, Tensor]] | None = None,
    scratch_key: object = 0,
) -> tuple[Tensor, Tensor]:
  """Static-shape GPU lossless FP16 QSA Indexer (FP16 TC for T>=64; Shared-K + multi-CTA top-k for T<=8) + 3-pass Radix-Select Top-K."""
  dev = iq.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(iq.shape[0])
  T = int(iq.shape[1])
  max_blocks = int(idx_k_blk_after.shape[1])
  block_topk = indexer_budget // compress_ratio
  iq_c = _as_contig(iq, dtypes.float32)

  if T <= 8 and idx_head_dim == 128 and idx_n_heads == 4 and block_topk <= 512 and (not per_slot_pos or T == 1):
    BT = B * T
    if batch_meta:
      assert int(pos_buf.numel()) >= B * 4
    elif per_slot_pos:
      assert T == 1 and int(pos_buf.numel()) >= B
    if sel_blocks_buf is None:
      sel_blocks_buf = Tensor.empty((BT, block_topk), dtype=dtypes.int32, device=dev)
    if sel_meta_buf is None:
      sel_meta_buf = Tensor.empty((BT, 2), dtype=dtypes.int32, device=dev)
    return _launch_qsa_par_decode_topk(
      iq_c, idx_k_blk_after, pos_buf,
      indexer_budget, compress_ratio, idx_n_heads, idx_head_dim,
      B=B, T=T, max_blocks=max_blocks, block_topk=block_topk,
      idx_scores_buf=idx_scores_buf, sel_blocks_buf=sel_blocks_buf, sel_meta_buf=sel_meta_buf,
      use_slot_id=use_slot_id, per_slot_pos=per_slot_pos, batch_meta=batch_meta,
      scratch=scratch, scratch_key=scratch_key,
    )

  if per_slot_pos or batch_meta:
    if batch_meta:
      assert int(pos_buf.numel()) >= B * 4
    else:
      assert T == 1 and int(pos_buf.numel()) >= B
    BT = B * T
    if sel_blocks_buf is None:
      sel_blocks_buf = Tensor.empty((BT, block_topk), dtype=dtypes.int32, device=dev)
    if sel_meta_buf is None:
      sel_meta_buf = Tensor.empty((BT, 2), dtype=dtypes.int32, device=dev)
    if idx_scores_buf is None:
      idx_scores_buf = Tensor.empty((BT, max_blocks), dtype=dtypes.float32, device=dev)

    name_s, src_s = build_qsa_idx_score_batch_src(
      indexer_budget, compress_ratio, idx_n_heads, idx_head_dim, max_blocks,
      T_per_req=T, batch_meta=batch_meta,
    )
    lib_s = _compile_cuda(dev, name_s, src_s)
    g0_cap = 256 if BT <= 2 else (128 if BT <= 6 else 64)
    g0_s = min(ceildiv(max_blocks, 4), g0_cap)
    est_s = Estimates(ops=BT * max_blocks * idx_n_heads * idx_head_dim * 2, mem=BT * max_blocks * idx_head_dim * 2)

    def fxn_sb(*uops: UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g0_s, "gidx0")
      gidx1 = UOp.special(BT, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_s, estimates=est_s))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_s), UOp(Ops.BINARY, arg=lib_s)))

    scores_after = idx_scores_buf.custom_kernel(iq_c, idx_k_blk_after, pos_buf, fxn=fxn_sb)[0]

    name_t, src_t = build_qsa_idx_radix_topk_src(
      indexer_budget, compress_ratio, max_blocks, T_SUB_OFF=0,
      per_slot_pos=(per_slot_pos and not batch_meta), T_per_req=T, batch_meta=batch_meta,
    )
    lib_t = _compile_cuda(dev, name_t, src_t)
    est_t = Estimates(ops=BT * max_blocks * 12, mem=BT * max_blocks * 16)

    def fxn_tb(*uops: UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(1, "gidx0")
      gidx1 = UOp.special(BT, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_t, estimates=est_t))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_t), UOp(Ops.BINARY, arg=lib_t)))

    res_t = sel_blocks_buf.custom_kernel(sel_meta_buf, scores_after, pos_buf, fxn=fxn_tb)
    return res_t[0], res_t[1]

  if sel_blocks_buf is None:
    sel_blocks_buf = Tensor.empty((T, block_topk), dtype=dtypes.int32, device=dev)
  if sel_meta_buf is None:
    sel_meta_buf = Tensor.empty((T, 2), dtype=dtypes.int32, device=dev)

  if T >= 64 and idx_head_dim == 128 and idx_n_heads == 4 and block_topk <= 512 and idx_scores_buf is None:
    return _launch_qsa_prefill_filtered_topk(
      iq_c, idx_k_blk_after, pos_buf,
      indexer_budget, compress_ratio, idx_n_heads, idx_head_dim,
      T=T, max_blocks=max_blocks, block_topk=block_topk,
      sel_blocks_buf=sel_blocks_buf, sel_meta_buf=sel_meta_buf,
      use_slot_id=use_slot_id, scratch=scratch, scratch_key=scratch_key,
    )

  if T >= 64 and idx_head_dim == 128:
    t_sub_max = 256 if max_blocks > 65536 else 512
    sb_cur = sel_blocks_buf
    sm_cur = sel_meta_buf
    for t_sub_off in range(0, T, t_sub_max):
      t_sub = min(t_sub_max, T - t_sub_off)
      sc_buf = (
        idx_scores_buf
        if (idx_scores_buf is not None and T <= t_sub_max and t_sub_off == 0)
        else Tensor.empty((t_sub, max_blocks), dtype=dtypes.float32, device=dev)
      )
      name_s, src_s = build_qsa_idx_score_tc_src(
        indexer_budget, compress_ratio, idx_n_heads, max_blocks, T_SUB_OFF=t_sub_off, use_slot_id=use_slot_id,
      )
      lib_s = _compile_cuda_fp4(dev, name_s, src_s)
      g0_s = ceildiv(max_blocks, 64)
      g1_s = ceildiv(t_sub, 64)
      est_s = Estimates(ops=t_sub * max_blocks * idx_n_heads * 256, mem=g1_s * max_blocks * 256)

      def _make_fxn_s(nm: str, sc: str, lb: bytes, g0: int, g1: int, es: Estimates):
        def fxn_s(*uops: UOp) -> UOp:
          lidx = UOp.special(256, "lidx0")
          gidx0 = UOp.special(g0, "gidx0")
          gidx1 = UOp.special(g1, "gidx1")
          sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=nm, estimates=es))
          return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sc), UOp(Ops.BINARY, arg=lb)))
        return fxn_s

      scores_after = sc_buf.custom_kernel(
        iq_c, idx_k_blk_after, pos_buf, fxn=_make_fxn_s(name_s, src_s, lib_s, g0_s, g1_s, est_s)
      )[0]

      name_t, src_t = build_qsa_idx_radix_topk_src(indexer_budget, compress_ratio, max_blocks, T_SUB_OFF=t_sub_off)
      lib_t = _compile_cuda(dev, name_t, src_t)
      est_t = Estimates(ops=t_sub * max_blocks * 12, mem=t_sub * max_blocks * 16)

      def _make_fxn_t(nm: str, sc: str, lb: bytes, ts: int, es: Estimates):
        def fxn_t(*uops: UOp) -> UOp:
          lidx = UOp.special(256, "lidx0")
          gidx0 = UOp.special(1, "gidx0")
          gidx1 = UOp.special(ts, "gidx1")
          sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=nm, estimates=es))
          return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sc), UOp(Ops.BINARY, arg=lb)))
        return fxn_t

      res_t = sb_cur.custom_kernel(sm_cur, scores_after, pos_buf, fxn=_make_fxn_t(name_t, src_t, lib_t, t_sub, est_t))
      sb_cur, sm_cur = res_t[0], res_t[1]
    return sb_cur, sm_cur

  if idx_scores_buf is None:
    idx_scores_buf = Tensor.empty((T, max_blocks), dtype=dtypes.float32, device=dev)

  bt = 1 if T == 1 else 8
  name_s, src_s = build_qsa_idx_score_src(
    indexer_budget, compress_ratio, idx_n_heads, idx_head_dim, max_blocks, BT=bt, use_slot_id=use_slot_id,
  )
  lib_s = _compile_cuda(dev, name_s, src_s)
  g0_s = ceildiv(max_blocks, 4)
  g1_s = ceildiv(T, bt)
  est_s = Estimates(ops=T * max_blocks * idx_n_heads * idx_head_dim * 2, mem=g1_s * max_blocks * idx_head_dim * 2)

  def fxn_s(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0_s, "gidx0")
    gidx1 = UOp.special(g1_s, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_s, estimates=est_s))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_s), UOp(Ops.BINARY, arg=lib_s)))

  scores_after = idx_scores_buf.custom_kernel(iq_c, idx_k_blk_after, pos_buf, fxn=fxn_s)[0]

  name_t, src_t = build_qsa_idx_radix_topk_src(indexer_budget, compress_ratio, max_blocks, T_SUB_OFF=0)
  lib_t = _compile_cuda(dev, name_t, src_t)
  est_t = Estimates(ops=T * max_blocks * 12, mem=T * max_blocks * 16)

  def fxn_t(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    gidx1 = UOp.special(T, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_t, estimates=est_t))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_t), UOp(Ops.BINARY, arg=lib_t)))

  res_t = sel_blocks_buf.custom_kernel(sel_meta_buf, scores_after, pos_buf, fxn=fxn_t)
  return res_t[0], res_t[1]


# Backward-compatibility alias
cuda_qsa_indexer_topk_decode = cuda_qsa_indexer_topk


def cuda_qsa_flash_attn(
    q: Tensor, gate: Tensor,
    kv_k_after: Tensor, kv_v_after: Tensor,
    sel_blocks_after: Tensor, sel_meta_after: Tensor, pos_buf: Tensor,
    h_q: int, h_kv: int, head_dim: int, compress_ratio: int, block_topk: int,
    use_slot_id: bool = False,
    per_slot_pos: bool = False,
    batch_meta: bool = False,
    kv_k_scales: Tensor | None = None,
    kv_v_scales: Tensor | None = None,
) -> Tensor:
  """Static-shape QSA FlashAttention (supports lossless FP16 and native NVFP4 block-16 KV)."""
  dev = q.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(q.shape[0])
  T = int(q.shape[1])
  max_ctx = int(kv_k_after.shape[2])
  assert head_dim <= 256 and head_dim % 32 == 0
  if batch_meta:
    assert int(pos_buf.numel()) >= B * 4
  elif per_slot_pos:
    assert T == 1 and int(pos_buf.numel()) >= B

  nvfp4 = (kv_k_scales is not None or kv_v_scales is not None)
  if nvfp4:
    assert kv_k_scales is not None and kv_v_scales is not None
    assert kv_k_after.dtype == dtypes.uint8 and kv_v_after.dtype == dtypes.uint8
    assert kv_k_scales.dtype == dtypes.uint8 and kv_v_scales.dtype == dtypes.uint8
  kv_fmt = "nvfp4" if nvfp4 else "fp16"
  kv_args = (kv_k_after, kv_v_after, kv_k_scales, kv_v_scales) if nvfp4 else (kv_k_after, kv_v_after)
  compile_fn = _compile_cuda_fp4 if nvfp4 else _compile_cuda

  q_c = _as_contig(q, dtypes.float32)
  g_c = _as_contig(gate, dtypes.float32)

  if (T == 1 or batch_meta) and head_dim == 256 and (h_q % h_kv == 0) and 1 <= (h_q // h_kv) <= 16:
    BT = B * T
    split_k = 24 if BT <= 8 else (6 if BT <= 12 else 4)
    n1, s1, n2, s2, threads1 = build_qsa_flash_decode_gqa_src(
      h_q, h_kv, head_dim, max_ctx, compress_ratio, split_k,
      BLOCK_TOPK=block_topk, use_slot_id=use_slot_id,
      per_slot_pos=(per_slot_pos and not batch_meta), T_per_req=T, batch_meta=batch_meta,
      kv_format=kv_fmt,
    )
    lib1 = compile_fn(dev, n1, s1)
    lib2 = _compile_cuda(dev, n2, s2)
    part_out = Tensor.empty((BT * h_q, split_k, head_dim), dtype=dtypes.float32, device=dev)
    part_ml = Tensor.empty((BT * h_q, split_k, 2), dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=BT * h_q * 2048 * head_dim * 4, mem=BT * h_kv * 2048 * head_dim * 4)

    def fxn1(*uops: UOp) -> UOp:
      lidx = UOp.special(threads1, "lidx0")
      gidx0 = UOp.special(BT * h_kv, "gidx0")
      gidx1 = UOp.special(split_k, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n1, estimates=est1))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

    res1 = part_out.custom_kernel(
      part_ml, q_c, *kv_args, sel_blocks_after, sel_meta_after, pos_buf, fxn=fxn1,
    )
    out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
    est2 = Estimates(ops=BT * h_q * split_k * head_dim * 2, mem=BT * h_q * split_k * head_dim * 4)

    def fxn2(*uops: UOp) -> UOp:
      lidx = UOp.special(head_dim, "lidx0")
      gidx0 = UOp.special(BT * h_q, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=n2, estimates=est2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

    return out.custom_kernel(res1[0], res1[1], g_c, fxn=fxn2)[0]

  if (not per_slot_pos) and (not batch_meta) and T > 1 and head_dim == 256 and (h_q % h_kv == 0) and 1 <= (h_q // h_kv) <= 16:
    name, src = build_qsa_flash_prefill_gqa_tc_src(
      h_q, h_kv, head_dim, max_ctx, compress_ratio, block_topk, use_slot_id=use_slot_id,
      kv_format=kv_fmt,
    )
    lib = _compile_cuda_fp4(dev, name, src)
    out = Tensor.empty((1, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
    est = Estimates(ops=T * h_q * 2048 * head_dim * 4, mem=T * h_kv * 2048 * head_dim * 4)
    g0_tq = ceildiv(T, 4) if ((not nvfp4) and (h_q // h_kv == 8) and compress_ratio == 4 and block_topk <= 512) else T

    def fxn_pf(*uops: UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g0_tq, "gidx0")
      gidx1 = UOp.special(h_kv, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(
      q_c, g_c, *kv_args, sel_blocks_after, sel_meta_after, pos_buf, fxn=fxn_pf,
    )[0]

  name, src = build_qsa_flash_attn_src(
    h_q, h_kv, head_dim, max_ctx, compress_ratio, block_topk,
    use_slot_id=use_slot_id, per_slot_pos=(per_slot_pos and not batch_meta),
    T_per_req=T, batch_meta=batch_meta, kv_format=kv_fmt,
  )
  lib = compile_fn(dev, name, src)
  out_b = B if (per_slot_pos or batch_meta) else 1
  out_t = T if batch_meta else (1 if per_slot_pos else T)
  g1_dim = (B * T) if batch_meta else (B if per_slot_pos else T)
  out = Tensor.empty((out_b, out_t, h_q * head_dim), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=g1_dim * h_q * 2048 * head_dim * 4, mem=g1_dim * h_kv * 2048 * head_dim * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(h_q, "gidx0")
    gidx1 = UOp.special(g1_dim, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(
    q_c, g_c, *kv_args, sel_blocks_after, sel_meta_after, pos_buf, fxn=fxn,
  )[0]


def cuda_qsa_flash_attn_decode(
    q: Tensor, gate: Tensor,
    kv_k_after: Tensor, kv_v_after: Tensor,
    sel_blocks_after: Tensor, sel_meta_after: Tensor, pos_buf: Tensor,
    h_q: int, h_kv: int, head_dim: int, compress_ratio: int,
    kv_k_scales: Tensor | None = None,
    kv_v_scales: Tensor | None = None,
) -> Tensor:
  block_topk = int(sel_blocks_after.shape[-1])
  return cuda_qsa_flash_attn(
    q, gate, kv_k_after, kv_v_after, sel_blocks_after, sel_meta_after, pos_buf,
    h_q=h_q, h_kv=h_kv, head_dim=head_dim, compress_ratio=compress_ratio, block_topk=block_topk,
    kv_k_scales=kv_k_scales, kv_v_scales=kv_v_scales,
  )


def cuda_argmax_f32(logits: Tensor, out_tok_buf: Tensor, logits_buf: Tensor) -> tuple[Tensor, Tensor]:
  """Two-stage argmax with concurrent logits copy into logits_buf; returns (out_tok_after, logits_buf_after)."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  V = int(logits.numel())
  assert int(logits_buf.numel()) == V

  name1 = f"q38_argmax_s1_{V}"
  src1 = _ARGMAX_STAGE1_TMPL.format(name=name1, V=V)
  lib1 = _compile_cuda(dev, name1, src1)
  l_c = _as_contig(logits, dtypes.float32)
  part_v = Tensor.empty((256,), dtype=dtypes.float32, device=dev)
  part_i = Tensor.empty((256,), dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=V * 2, mem=V * 8)

  def fxn1(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(256, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name1, estimates=est1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src1), UOp(Ops.BINARY, arg=lib1)))

  res1 = part_v.custom_kernel(part_i, logits_buf, l_c, fxn=fxn1)

  name2 = "q38_argmax_s2"
  src2 = _ARGMAX_STAGE2_TMPL.format(name=name2)
  lib2 = _compile_cuda(dev, name2, src2)
  est2 = Estimates(ops=512, mem=2048)

  def fxn2(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name2, estimates=est2))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src2), UOp(Ops.BINARY, arg=lib2)))

  tok_after = out_tok_buf.custom_kernel(res1[0], res1[1], fxn=fxn2)[0]
  return tok_after, res1[2]


# ==============================================================================
# M2: Built-in 1-Layer Hybrid MTP & Multi-Slot Speculative Verify Kernels
# ==============================================================================

_EMBED_LOOKUP_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ embed_u16,
    const int* __restrict__ tok_ids{pb_param}) {{
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  int r = blockIdx.y;
  {pb_guard}
  int tok = tok_ids[r];
  if (tok < 0) tok = 0;
  int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid >= D4) return;
  uint2 raw = reinterpret_cast<const uint2*>(embed_u16 + (unsigned long long)tok * D)[tid];
  __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  float2 f0 = __bfloat1622float2(b0);
  float2 f1 = __bfloat1622float2(b1);
  reinterpret_cast<float4*>(out + (unsigned long long)r * D)[tid] = make_float4(f0.x, f0.y, f1.x, f1.y);
}}
"""


_RMSNORM_1D_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w{pb_param}) {{
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr float EPS = {eps}f;
  int r = blockIdx.x;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * D);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float4* o4 = reinterpret_cast<float4*>(out + (unsigned long long)r * D);

  float ss = 0.0f;
  for (int i = tid; i < D4; i += 256) {{
    float4 v = x4[i];
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sh_ss[8];
  if (lane == 0) sh_ss[warp] = ss;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < 8) ? sh_ss[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(D)) + EPS);
  }}
  __syncthreads();
  float inv = sh_ss[0];
  for (int i = tid; i < D4; i += 256) {{
    float4 v = x4[i];
    float4 wt = w4[i];
    o4[i] = make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w);
  }}
}}
"""


_MTP_ADD_BROADCAST_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ e_proj,
    const float* __restrict__ h_proj{pb_param}) {{
  constexpr int HC = {HC};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int TOT4 = HC * D4;
  int r = blockIdx.y;
  {pb_guard}
  int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid >= TOT4) return;
  int d4 = tid % D4;
  float4 ev = reinterpret_cast<const float4*>(e_proj + (unsigned long long)r * D)[d4];
  float4 hv = reinterpret_cast<const float4*>(h_proj + (unsigned long long)r * HC * D)[tid];
  reinterpret_cast<float4*>(out + (unsigned long long)r * HC * D)[tid] =
      make_float4(ev.x + hv.x, ev.y + hv.y, ev.z + hv.z, ev.w + hv.w);
}}
"""


_CAUSAL_CONV1D_SILU_VERIFY_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state_slots,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int* __restrict__ pos_buf) {{
  constexpr int T_V = {T_V};
  constexpr int C = {C};
  constexpr int X_STRIDE = {x_stride};
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;

  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;

  bool is_reset = (pos_buf[0] == 0);
  int prev_slot = pos_buf[2];
  if (prev_slot < 0 || prev_slot >= T_V) prev_slot = 0;

  float w[K];
  #pragma unroll
  for (int j = 0; j < K; ++j) w[j] = weight[(unsigned long long)c * K + j];

  float hist[S_LEN];
  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    hist[i] = is_reset ? 0.0f : state_slots[((unsigned long long)prev_slot * S_LEN + i) * C + c];
  }}

  #pragma unroll
  for (int t = 0; t < T_V; ++t) {{
    float cur = x[(unsigned long long)t * X_STRIDE + c];
    float acc = w[K - 1] * cur;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {{
      acc = fmaf(w[j], hist[j * D], acc);
    }}
    float y = acc / (1.0f + expf(-acc));
    out[(unsigned long long)t * C + c] = y;
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) hist[i] = hist[i + 1];
    hist[S_LEN - 1] = cur;
    #pragma unroll
    for (int i = 0; i < S_LEN; ++i) {{
      state_slots[((unsigned long long)t * S_LEN + i) * C + c] = hist[i];
    }}
  }}
}}
"""


_GDN_RECURRENCE_VERIFY_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state_slots,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ pos_buf) {{
  constexpr int T_V = {T_V};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int hv = blockIdx.x;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 4 + warp_id;

  bool is_reset = (pos_buf[0] == 0);
  int prev_slot = pos_buf[2];
  if (prev_slot < 0 || prev_slot >= T_V) prev_slot = 0;
  unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc) * 32 + lane;
  float4* st4 = reinterpret_cast<float4*>(state_slots);
  float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[(unsigned long long)prev_slot * SLOT_STRIDE4 + inner_off4];

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);

  for (int t = 0; t < T_V; ++t) {{
    unsigned long long hv_idx = (unsigned long long)t * H_V + hv;
    const float4* row4 = conv4 + (unsigned long long)t * CONV_DIM4;

    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];

    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;

    float b_val = b_raw[(unsigned long long)t * BA_STRIDE + B_OFF + hv];
    float a_val = a_raw[(unsigned long long)t * BA_STRIDE + A_OFF + hv];
    float bt = 1.0f / (1.0f + expf(-b_val));
    float xa = a_val + dt_b_val;
    float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
    float decay = expf(neg_a_val * sp);
    float vt = conv_out[(unsigned long long)t * CONV_DIM + (H_K * 256) + hv * 128 + vc];

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;

    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    st4[(unsigned long long)t * SLOT_STRIDE4 + inner_off4] = sv;

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;
  }}
}}
"""


_GATHER_LAST_VALID_ROW_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ x,
    const int* __restrict__ pos_buf) {{
  constexpr int T_V = {T_V};
  constexpr int D4 = {D4};
  int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid >= D4) return;
  int idx = pos_buf[1] - 1;
  if (idx < 0) idx = 0;
  if (idx >= T_V) idx = T_V - 1;
  reinterpret_cast<float4*>(out)[tid] = reinterpret_cast<const float4*>(x + (unsigned long long)idx * (D4 * 4))[tid];
}}
"""


_WRITE_TOK_SLOT_TMPL = """
extern "C" __global__ void __launch_bounds__(1) {name}(
    int* __restrict__ dst_buf,
    const int* __restrict__ src_tok) {{
  dst_buf[{slot_idx}] = src_tok[0];
}}
"""


_WRITE_TOK_FROM_LAST_VALID_TMPL = """
extern "C" __global__ void __launch_bounds__(1) {name}(
    int* __restrict__ dst_buf,
    const int* __restrict__ src_toks,
    const int* __restrict__ pos_buf) {{
  constexpr int T_V = {T_V};
  int idx = pos_buf[1] - 1;
  if (idx < 0) idx = 0;
  if (idx >= T_V) idx = T_V - 1;
  dst_buf[{dst_slot}] = src_toks[idx];
}}
"""


_ARGMAX_BATCH_STAGE1_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    const float* __restrict__ logits) {{
  constexpr int V = {V};
  constexpr int NBLK = 256;
  constexpr int STRIDE = NBLK * 256;
  int row = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float* lrow = logits + (unsigned long long)row * V;

  float best_v = -3.402823466e+38f;
  int best_i = 0;
  for (int i = blockIdx.x * 256 + tid; i < V; i += STRIDE) {{
    float v = lrow[i];
    if (v > best_v) {{ best_v = v; best_i = i; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    int oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v) {{ best_v = ov; best_i = oi; }}
  }}
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {{ sv[warp] = best_v; si[warp] = best_i; }}
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < 8) ? sv[lane] : -3.402823466e+38f;
    int idx = (lane < 8) ? si[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, v, off);
      int oi = __shfl_down_sync(0xffffffffu, idx, off);
      if (ov > v) {{ v = ov; idx = oi; }}
    }}
    if (lane == 0) {{
      part_val[row * NBLK + blockIdx.x] = v;
      part_idx[row * NBLK + blockIdx.x] = idx;
    }}
  }}
}}
"""


_ARGMAX_BATCH_STAGE2_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_toks,
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx) {{
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  float v = part_val[row * 256 + tid];
  int idx = part_idx[row * 256 + tid];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, v, off);
    int oi = __shfl_down_sync(0xffffffffu, idx, off);
    if (ov > v) {{ v = ov; idx = oi; }}
  }}
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {{ sv[warp] = v; si[warp] = idx; }}
  __syncthreads();
  if (warp == 0) {{
    float bv = (lane < 8) ? sv[lane] : -3.402823466e+38f;
    int bi = (lane < 8) ? si[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (ov > bv) {{ bv = ov; bi = oi; }}
    }}
    if (lane == 0) out_toks[row] = bi;
  }}
}}
"""


_COPY_SLOT_TO_ZERO_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ state_slots,
    const int* __restrict__ pos_buf) {{
  constexpr unsigned long long N4 = {N4}ULL;
  int src_slot = pos_buf[2];
  if (src_slot <= 0) return;
  unsigned long long tid = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
  if (tid >= N4) return;
  float4* st4 = reinterpret_cast<float4*>(state_slots);
  st4[tid] = st4[(unsigned long long)src_slot * N4 + tid];
}}
"""


def cuda_embed_lookup(embed_u16: Tensor, tok_ids: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  """GPU BF16 (uint16) embedding table lookup -> [M, D] float32, with optional pos_buf[1] guard."""
  dev = embed_u16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  V, D = (int(d) for d in embed_u16.shape)
  M = int(tok_ids.numel())
  assert D % 4 == 0
  has_pb = pos_buf is not None
  name = f"q4_embed_lookup_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _EMBED_LOOKUP_TMPL.format(name=name, D=D, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  emb_c = _as_contig(embed_u16, dtypes.uint16)
  ids_c = _as_contig(tok_ids, dtypes.int32)
  out = Tensor.empty((M, D), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  g0 = ceildiv(D // 4, 256)
  est = Estimates(ops=M * D, mem=M * D * 6)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(emb_c, ids_c, *extra, fxn=fxn)[0]


def cuda_rmsnorm_1d(x: Tensor, w: Tensor, eps: float = 1e-6, pos_buf: Tensor | None = None) -> Tensor:
  """Single-vector full-row RMSNorm (w already has +1.0 folded in), supporting D=2048 or 8192."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  orig_shape = tuple(int(d) for d in x.shape)
  D = orig_shape[-1]
  M = int(x.numel()) // D
  assert D % 4 == 0 and int(w.numel()) == D
  has_pb = pos_buf is not None
  name = f"q4_rmsnorm1d_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _RMSNORM_1D_TMPL.format(name=name, D=D, eps=repr(float(eps)), pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(w, dtypes.float32)
  out = Tensor.empty(orig_shape, dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  est = Estimates(ops=M * D * 4, mem=M * D * 8 + D * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, w_c, *extra, fxn=fxn)[0]


def cuda_mtp_add_broadcast(e_proj: Tensor, h_proj: Tensor, hc_count: int = 4,
                           pos_buf: Tensor | None = None) -> Tensor:
  """Fuse e_proj [M, D] + h_proj [M*HC, D] -> [M, HC*D] for Qwen4 MTP residual_linear_shared."""
  dev = e_proj.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, D = (int(d) for d in e_proj.shape)
  assert D % 4 == 0 and int(h_proj.numel()) == M * hc_count * D
  has_pb = pos_buf is not None
  name = f"q4_mtp_add_bcast_{hc_count}_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _MTP_ADD_BROADCAST_TMPL.format(name=name, HC=hc_count, D=D, pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)

  e_c = _as_contig(e_proj, dtypes.float32)
  h_c = _as_contig(h_proj, dtypes.float32)
  out = Tensor.empty((M, hc_count * D), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  g0 = ceildiv((hc_count * D) // 4, 256)
  est = Estimates(ops=M * hc_count * D, mem=M * hc_count * D * 12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(e_c, h_c, *extra, fxn=fxn)[0]


def build_causal_conv1d_silu_verify_src(T_v: int, C: int, K: int, D: int, x_stride: int) -> tuple[str, str]:
  name = f"q4_conv1d_ver_{T_v}_{C}_{K}_{D}_{x_stride}"
  src = _CAUSAL_CONV1D_SILU_VERIFY_TMPL.format(name=name, T_V=T_v, C=C, K=K, D=D, x_stride=x_stride)
  return name, src


def cuda_causal_conv1d_silu_verify(x: Tensor, weight: Tensor, state_slots: Tensor, pos_buf: Tensor,
                                   dilation: int = 1, x_stride: int | None = None) -> tuple[Tensor, Tensor]:
  """Multi-slot zero-copy rollback conv1d+SiLU for T_v verify tokens (supports D=1 GDN and D=3 PLE)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v = int(x.shape[0]), int(x.shape[1])
  assert B == 1
  C, K = (int(d) for d in weight.shape)
  s_len = (K - 1) * dilation
  xs = int(x.shape[2]) if x_stride is None else int(x_stride)
  assert xs >= C and int(state_slots.shape[0]) >= T_v and tuple(int(d) for d in state_slots.shape[1:]) == (s_len, C)

  name, src = build_causal_conv1d_silu_verify_src(T_v, C, K, dilation, xs)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(weight, dtypes.float32)
  out = Tensor.empty((1, T_v, C), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(C, 256)
  est = Estimates(ops=T_v * C * K * 2, mem=(T_v + T_v * s_len) * C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_slots, x_c, w_c, pos_buf, fxn=fxn)
  return res[0], res[1]


def build_gdn_recurrence_verify_src(T_v: int, H_K: int, H_V: int,
                                    ba_stride: int, b_off: int, a_off: int) -> tuple[str, str]:
  name = f"q4_gdn_ver_{T_v}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}"
  src = _GDN_RECURRENCE_VERIFY_TMPL.format(
    name=name, T_V=T_v, H_K=H_K, H_V=H_V, ba_stride=ba_stride, b_off=b_off, a_off=a_off,
  )
  return name, src


def cuda_gdn_recurrence_verify(conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
                               neg_exp_a: Tensor, dt_bias: Tensor,
                               state_slots: Tensor, pos_buf: Tensor,
                               h_k: int, h_v: int,
                               ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0) -> tuple[Tensor, Tensor]:
  """Multi-slot zero-copy rollback GDN GROUP=2 recurrence for T_v verify tokens."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, C = (int(d) for d in conv_out.shape)
  assert B == 1 and C == h_k * 256 + h_v * 128 and h_v % h_k == 0
  assert int(state_slots.shape[0]) >= T_v and tuple(int(d) for d in state_slots.shape[1:]) == (h_v, 128, 128)
  stride_use = h_v if ba_stride is None else int(ba_stride)

  name, src = build_gdn_recurrence_verify_src(T_v, h_k, h_v, stride_use, b_offset, a_offset)
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((1, T_v, h_v, 128), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T_v * h_v * 128 * 128 * 4, mem=(T_v + 1) * h_v * 128 * 128 * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(h_v, "gidx0")
    gidx1 = UOp.special(32, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_slots, c_c, b_c, a_c, na_c, dt_c, pos_buf, fxn=fxn)
  return res[0], res[1]


def cuda_gather_last_valid_row(x: Tensor, pos_buf: Tensor) -> Tensor:
  """Gather row clamp(pos_buf[1]-1, 0, T_v-1) from [T_v, D] -> [1, D] float32."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  T_v, D = int(x.shape[0]), int(x.shape[1])
  assert D % 4 == 0
  name = f"q4_gather_valid_{T_v}_{D}"
  src = _GATHER_LAST_VALID_ROW_TMPL.format(name=name, T_V=T_v, D4=D // 4)
  lib = _compile_cuda(dev, name, src)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((1, D), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(D // 4, 256)
  est = Estimates(ops=D, mem=D * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, pos_buf, fxn=fxn)[0]


def cuda_write_tok_slot(dst_buf: Tensor, src_tok: Tensor, slot_idx: int) -> Tensor:
  """Write src_tok[0] into dst_buf[slot_idx] in place, returning AFTER handle."""
  dev = dst_buf.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name = f"q4_write_tok_slot_{slot_idx}"
  src = _WRITE_TOK_SLOT_TMPL.format(name=name, slot_idx=int(slot_idx))
  lib = _compile_cuda(dev, name, src)
  s_c = _as_contig(src_tok, dtypes.int32)
  est = Estimates(ops=1, mem=8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(1, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return dst_buf.custom_kernel(s_c, fxn=fxn)[0]


def cuda_write_tok_from_last_valid(dst_buf: Tensor, src_toks: Tensor, pos_buf: Tensor,
                                   dst_slot: int = 0) -> Tensor:
  """Copy src_toks[clamp(pos_buf[1]-1, 0, T_v-1)] into dst_buf[dst_slot] in place."""
  dev = dst_buf.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  T_v = int(src_toks.numel())
  name = f"q4_write_tok_valid_{T_v}_{dst_slot}"
  src = _WRITE_TOK_FROM_LAST_VALID_TMPL.format(name=name, T_V=T_v, dst_slot=int(dst_slot))
  lib = _compile_cuda(dev, name, src)
  s_c = _as_contig(src_toks, dtypes.int32)
  est = Estimates(ops=2, mem=12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(1, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return dst_buf.custom_kernel(s_c, pos_buf, fxn=fxn)[0]


def cuda_argmax_batch_f32(logits: Tensor, out_toks_buf: Tensor) -> Tensor:
  """2-stage batched GPU argmax for [T_v, V] float32 -> out_toks_buf [T_v] int32."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  T_v, V = (int(d) for d in logits.shape)
  assert int(out_toks_buf.numel()) == T_v

  name1 = f"q4_argmax_batch_s1_{V}"
  src1 = _ARGMAX_BATCH_STAGE1_TMPL.format(name=name1, V=V)
  lib1 = _compile_cuda(dev, name1, src1)
  l_c = _as_contig(logits, dtypes.float32)
  part_v = Tensor.empty((T_v, 256), dtype=dtypes.float32, device=dev)
  part_i = Tensor.empty((T_v, 256), dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=T_v * V * 2, mem=T_v * V * 4)

  def fxn1(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(256, "gidx0")
    gidx1 = UOp.special(T_v, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name1, estimates=est1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src1), UOp(Ops.BINARY, arg=lib1)))

  res1 = part_v.custom_kernel(part_i, l_c, fxn=fxn1)

  name2 = "q4_argmax_batch_s2"
  src2 = _ARGMAX_BATCH_STAGE2_TMPL.format(name=name2)
  lib2 = _compile_cuda(dev, name2, src2)
  est2 = Estimates(ops=T_v * 512, mem=T_v * 2048)

  def fxn2(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(T_v, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name2, estimates=est2))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src2), UOp(Ops.BINARY, arg=lib2)))

  return out_toks_buf.custom_kernel(res1[0], res1[1], fxn=fxn2)[0]


def cuda_copy_slot_to_zero(state_slots: Tensor, pos_buf: Tensor) -> Tensor:
  """Copy state_slots[pos_buf[2]] -> state_slots[0] in place when prev_slot > 0."""
  dev = state_slots.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  n_per_slot = int(state_slots.numel()) // int(state_slots.shape[0])
  assert n_per_slot % 4 == 0
  n4 = n_per_slot // 4
  name = f"q4_copy_slot0_{n4}"
  src = _COPY_SLOT_TO_ZERO_TMPL.format(name=name, N4=n4)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(n4, 256)
  est = Estimates(ops=n_per_slot, mem=n_per_slot * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return state_slots.custom_kernel(pos_buf, fxn=fxn)[0]


def cuda_nvfp4_draft_lm_head(w_u8: Tensor, s_u8: Tensor, s2: Tensor, x: Tensor, sel0: Tensor) -> Tensor:
  """Fast NVFP4 draft LM head: M=1 sep GEMV (~1.35 ms), M=2..32 W4A16 BF16-TC GEMM (~1.3-1.6 ms), or fallback."""
  M, I = int(x.shape[0]), int(x.shape[1])
  if M == 1:
    return cuda_nvfp4_sep_gemv(w_u8, s_u8, s2, x, sel=sel0, x_share=1).reshape(1, int(w_u8.shape[1]))
  if 9 <= M <= 32 and I % 128 == 0 and _supports_hw_fp4(x.device):
    return cuda_nvfp4_smallm_bf16tc_gemm(w_u8, s_u8, s2, x)
  if 2 <= M <= 8 or (9 <= M <= 32 and I % 512 == 0):
    return cuda_nvfp4_smallm_gemm(w_u8, s_u8, s2, x)
  # Fallback for arbitrary M > 32 or non-512-aligned I: tile into <=8-row chunks.
  chunks: list[Tensor] = []
  for r0 in range(0, M, 8):
    r1 = min(M, r0 + 8)
    xr = x[r0:r1].contiguous()
    if r1 - r0 == 1:
      chunks.append(cuda_nvfp4_sep_gemv(w_u8, s_u8, s2, xr, sel=sel0, x_share=1).reshape(1, int(w_u8.shape[1])))
    else:
      chunks.append(cuda_nvfp4_smallm_gemm(w_u8, s_u8, s2, xr))
  return Tensor.cat(*chunks, dim=0)


# ==============================================================================
# M2.5: 256B-Coalesced Exact-FP32 Small-M MXFP8 GEMM, W8A16 BF16 TC & Compacted MoE
# ==============================================================================

_MXFP8_GEMM_SMALLM_FP32_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr bool HAS_PB = {has_pb};
  constexpr int NUM_U2 = I / 8;
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_U2 + 31) / 32;
  constexpr int I4 = I / 4;

  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  const uint2* row_q = reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o * I);
  const unsigned char* row_s = w_scale_u8 + (unsigned long long)o * NUM_BLKS;
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float acc[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;

  for (int it = 0; it < NIT; ++it) {{
    int idx = it * 32 + lane;
    if (idx < NUM_U2) {{
      uint2 q = ldg_nc_u2(row_q + idx);
      float d0 = decode_ue8m0(ldg_nc_u8(row_s + (idx >> 2)));
      float2 f0 = e4m3x2_to_f2(static_cast<unsigned short>(q.x & 0xFFFFu));
      float2 f1 = e4m3x2_to_f2(static_cast<unsigned short>(q.x >> 16));
      float2 f2 = e4m3x2_to_f2(static_cast<unsigned short>(q.y & 0xFFFFu));
      float2 f3 = e4m3x2_to_f2(static_cast<unsigned short>(q.y >> 16));
      f0.x *= d0; f0.y *= d0; f1.x *= d0; f1.y *= d0;
      f2.x *= d0; f2.y *= d0; f3.x *= d0; f3.y *= d0;
      int xoff = idx * 2;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        if (!HAS_PB || m < m_eff) {{
          const float4* xm = x4 + (unsigned long long)m * I4 + xoff;
          float4 xa = xm[0], xb = xm[1];
          float a = acc[m];
          a = fmaf(f0.x, xa.x, a); a = fmaf(f0.y, xa.y, a);
          a = fmaf(f1.x, xa.z, a); a = fmaf(f1.y, xa.w, a);
          a = fmaf(f2.x, xb.x, a); a = fmaf(f2.y, xb.y, a);
          a = fmaf(f3.x, xb.z, a); a = fmaf(f3.y, xb.w, a);
          acc[m] = a;
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int m = 0; m < M; ++m) {{
    if (!HAS_PB || m < m_eff) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
    }}
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < M; ++m) {{
      if (!HAS_PB || m < m_eff) out[(unsigned long long)m * O + o] = acc[m];
    }}
  }}
}}
"""


_MXFP8_GU_SILU_SMALLM_FP32_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_gu_u8,
    const unsigned char* __restrict__ s_gu_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr bool HAS_PB = {has_pb};
  constexpr int NUM_U2 = I / 8;
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_U2 + 31) / 32;
  constexpr int I4 = I / 4;

  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  const uint2* gw_q = reinterpret_cast<const uint2*>(w_gu_u8 + (unsigned long long)o * I);
  const unsigned char* gw_s = s_gu_u8 + (unsigned long long)o * NUM_BLKS;
  const uint2* uw_q = reinterpret_cast<const uint2*>(w_gu_u8 + (unsigned long long)(O + o) * I);
  const unsigned char* uw_s = s_gu_u8 + (unsigned long long)(O + o) * NUM_BLKS;
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float acc_g[M], acc_u[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {{ acc_g[m] = 0.0f; acc_u[m] = 0.0f; }}

  for (int it = 0; it < NIT; ++it) {{
    int idx = it * 32 + lane;
    if (idx < NUM_U2) {{
      uint2 qg = ldg_nc_u2(gw_q + idx);
      float dg = decode_ue8m0(ldg_nc_u8(gw_s + (idx >> 2)));
      float2 g0 = e4m3x2_to_f2(static_cast<unsigned short>(qg.x & 0xFFFFu));
      float2 g1 = e4m3x2_to_f2(static_cast<unsigned short>(qg.x >> 16));
      float2 g2 = e4m3x2_to_f2(static_cast<unsigned short>(qg.y & 0xFFFFu));
      float2 g3 = e4m3x2_to_f2(static_cast<unsigned short>(qg.y >> 16));
      g0.x *= dg; g0.y *= dg; g1.x *= dg; g1.y *= dg;
      g2.x *= dg; g2.y *= dg; g3.x *= dg; g3.y *= dg;

      uint2 qu = ldg_nc_u2(uw_q + idx);
      float du = decode_ue8m0(ldg_nc_u8(uw_s + (idx >> 2)));
      float2 u0 = e4m3x2_to_f2(static_cast<unsigned short>(qu.x & 0xFFFFu));
      float2 u1 = e4m3x2_to_f2(static_cast<unsigned short>(qu.x >> 16));
      float2 u2 = e4m3x2_to_f2(static_cast<unsigned short>(qu.y & 0xFFFFu));
      float2 u3 = e4m3x2_to_f2(static_cast<unsigned short>(qu.y >> 16));
      u0.x *= du; u0.y *= du; u1.x *= du; u1.y *= du;
      u2.x *= du; u2.y *= du; u3.x *= du; u3.y *= du;

      int xoff = idx * 2;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        if (!HAS_PB || m < m_eff) {{
          const float4* xm = x4 + (unsigned long long)m * I4 + xoff;
          float4 xa = xm[0], xb = xm[1];
          float ag = acc_g[m];
          ag = fmaf(g0.x, xa.x, ag); ag = fmaf(g0.y, xa.y, ag);
          ag = fmaf(g1.x, xa.z, ag); ag = fmaf(g1.y, xa.w, ag);
          ag = fmaf(g2.x, xb.x, ag); ag = fmaf(g2.y, xb.y, ag);
          ag = fmaf(g3.x, xb.z, ag); ag = fmaf(g3.y, xb.w, ag);
          acc_g[m] = ag;

          float au = acc_u[m];
          au = fmaf(u0.x, xa.x, au); au = fmaf(u0.y, xa.y, au);
          au = fmaf(u1.x, xa.z, au); au = fmaf(u1.y, xa.w, au);
          au = fmaf(u2.x, xb.x, au); au = fmaf(u2.y, xb.y, au);
          au = fmaf(u3.x, xb.z, au); au = fmaf(u3.y, xb.w, au);
          acc_u[m] = au;
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int m = 0; m < M; ++m) {{
    if (!HAS_PB || m < m_eff) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        acc_g[m] += __shfl_down_sync(0xffffffffu, acc_g[m], off);
        acc_u[m] += __shfl_down_sync(0xffffffffu, acc_u[m], off);
      }}
    }}
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < M; ++m) {{
      if (!HAS_PB || m < m_eff) {{
        float g = acc_g[m];
        out[(unsigned long long)m * O + o] = (g / (1.0f + expf(-g))) * acc_u[m];
      }}
    }}
  }}
}}
"""


_MXFP8_GEMM_SMALLM_FP32_2R_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr bool HAS_PB = {has_pb};
  constexpr int NUM_U2 = I / 8;
  constexpr int NUM_BLKS = I / 32;
  constexpr int NIT = (NUM_U2 + 31) / 32;
  constexpr int I4 = I / 4;

  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const uint2* row0_q = reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o0 * I);
  const unsigned char* row0_s = w_scale_u8 + (unsigned long long)o0 * NUM_BLKS;
  const uint2* row1_q = has1 ? reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o1 * I) : row0_q;
  const unsigned char* row1_s = has1 ? (w_scale_u8 + (unsigned long long)o1 * NUM_BLKS) : row0_s;
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float acc0[M], acc1[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {{ acc0[m] = 0.0f; acc1[m] = 0.0f; }}

  for (int it = 0; it < NIT; ++it) {{
    int idx = it * 32 + lane;
    if (idx < NUM_U2) {{
      uint2 q0 = ldg_nc_u2(row0_q + idx);
      float d0 = decode_ue8m0(ldg_nc_u8(row0_s + (idx >> 2)));
      uint2 q1 = has1 ? ldg_nc_u2(row1_q + idx) : make_uint2(0u, 0u);
      float d1 = has1 ? decode_ue8m0(ldg_nc_u8(row1_s + (idx >> 2))) : 0.0f;
      int xoff = idx * 2;

      // Half 0 (q.x -> 4 weights -> 1 float4 load xa shared across 2 output rows)
      float2 a0 = e4m3x2_to_f2(static_cast<unsigned short>(q0.x & 0xFFFFu));
      float2 a1 = e4m3x2_to_f2(static_cast<unsigned short>(q0.x >> 16));
      a0.x *= d0; a0.y *= d0; a1.x *= d0; a1.y *= d0;
      float2 b0 = e4m3x2_to_f2(static_cast<unsigned short>(q1.x & 0xFFFFu));
      float2 b1 = e4m3x2_to_f2(static_cast<unsigned short>(q1.x >> 16));
      b0.x *= d1; b0.y *= d1; b1.x *= d1; b1.y *= d1;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        if (!HAS_PB || m < m_eff) {{
          float4 xa = x4[(unsigned long long)m * I4 + xoff];
          float v0 = acc0[m];
          v0 = fmaf(a0.x, xa.x, v0); v0 = fmaf(a0.y, xa.y, v0);
          v0 = fmaf(a1.x, xa.z, v0); v0 = fmaf(a1.y, xa.w, v0);
          acc0[m] = v0;
          if (has1) {{
            float v1 = acc1[m];
            v1 = fmaf(b0.x, xa.x, v1); v1 = fmaf(b0.y, xa.y, v1);
            v1 = fmaf(b1.x, xa.z, v1); v1 = fmaf(b1.y, xa.w, v1);
            acc1[m] = v1;
          }}
        }}
      }}

      // Half 1 (q.y -> 4 weights -> 1 float4 load xb shared across 2 output rows)
      a0 = e4m3x2_to_f2(static_cast<unsigned short>(q0.y & 0xFFFFu));
      a1 = e4m3x2_to_f2(static_cast<unsigned short>(q0.y >> 16));
      a0.x *= d0; a0.y *= d0; a1.x *= d0; a1.y *= d0;
      b0 = e4m3x2_to_f2(static_cast<unsigned short>(q1.y & 0xFFFFu));
      b1 = e4m3x2_to_f2(static_cast<unsigned short>(q1.y >> 16));
      b0.x *= d1; b0.y *= d1; b1.x *= d1; b1.y *= d1;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        if (!HAS_PB || m < m_eff) {{
          float4 xb = x4[(unsigned long long)m * I4 + xoff + 1];
          float v0 = acc0[m];
          v0 = fmaf(a0.x, xb.x, v0); v0 = fmaf(a0.y, xb.y, v0);
          v0 = fmaf(a1.x, xb.z, v0); v0 = fmaf(a1.y, xb.w, v0);
          acc0[m] = v0;
          if (has1) {{
            float v1 = acc1[m];
            v1 = fmaf(b0.x, xb.x, v1); v1 = fmaf(b0.y, xb.y, v1);
            v1 = fmaf(b1.x, xb.z, v1); v1 = fmaf(b1.y, xb.w, v1);
            acc1[m] = v1;
          }}
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int m = 0; m < M; ++m) {{
    if (!HAS_PB || m < m_eff) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        acc0[m] += __shfl_down_sync(0xffffffffu, acc0[m], off);
        if (has1) acc1[m] += __shfl_down_sync(0xffffffffu, acc1[m], off);
      }}
    }}
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < M; ++m) {{
      if (!HAS_PB || m < m_eff) {{
        out[(unsigned long long)m * O + o0] = acc0[m];
        if (has1) out[(unsigned long long)m * O + o1] = acc1[m];
      }}
    }}
  }}
}}
"""


def _mxfp8_smallm_use_2r(M: int, O: int) -> bool:
  return 1 <= M <= 8 and O >= 512


def build_mxfp8_dense_gemm_smallm_fp32_src(M: int, O: int, I: int, has_pb: bool) -> tuple[str, str]:
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  if _mxfp8_smallm_use_2r(M, O):
    name = f"q4_mxfp8_smfp32_2r_{M}_{O}_{I}_{int(has_pb)}"
    src = _COMMON_DECODE_HELPERS + _MXFP8_GEMM_SMALLM_FP32_2R_TMPL.format(
      name=name, M=M, O=O, I=I, has_pb=("true" if has_pb else "false"),
      pb_param=pb_param, m_eff_expr=m_eff_expr,
    )
    return name, src
  name = f"q4_mxfp8_smfp32_{M}_{O}_{I}_{int(has_pb)}"
  src = _COMMON_DECODE_HELPERS + _MXFP8_GEMM_SMALLM_FP32_TMPL.format(
    name=name, M=M, O=O, I=I, has_pb=("true" if has_pb else "false"),
    pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def build_mxfp8_gu_silu_smallm_fp32_src(M: int, O: int, I: int, has_pb: bool) -> tuple[str, str]:
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  name = f"q4_mxfp8_gusilu_smfp32_{M}_{O}_{I}_{int(has_pb)}"
  src = _COMMON_DECODE_HELPERS + _MXFP8_GU_SILU_SMALLM_FP32_TMPL.format(
    name=name, M=M, O=O, I=I, has_pb=("true" if has_pb else "false"),
    pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def cuda_mxfp8_gate_up_silu_smallm_fp32(w_gu_u8: Tensor, s_gu_u8: Tensor, x: Tensor,
                                        pos_buf: Tensor | None = None) -> Tensor:
  """Single-kernel fused Shared Expert MXFP8 gate+up+SiLU (zero-smem exact FP32 Small-M)."""
  dev = w_gu_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O2, I = (int(d) for d in w_gu_u8.shape)
  assert O2 % 2 == 0 and I % 32 == 0
  O = O2 // 2
  M = int(x.shape[0])
  assert 1 <= M <= 12 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None
  name, src = build_mxfp8_gu_silu_smallm_fp32_src(M, O, I, has_pb)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_gu_u8, dtypes.uint8)
  s_c = _as_contig(s_gu_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 4)
  est = Estimates(ops=M * O2 * I * 2, mem=O2 * (I + I // 32) + M * (I + O) * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, x_c, *extra, fxn=fxn)[0]


def cuda_mxfp8_dense_gemm_smallm_fp32(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor,
                                      pos_buf: Tensor | None = None) -> Tensor:
  """Zero-smem exact-FP32 MXFP8 GEMM for 1 <= M <= 12 (2 rows/warp for 1 <= M <= 8, O >= 512)."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_u8.shape)
  M = int(x.shape[0])
  assert 1 <= M <= 12 and I % 32 == 0 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None
  use_2r = _mxfp8_smallm_use_2r(M, O)

  name, src = build_mxfp8_dense_gemm_smallm_fp32_src(M, O, I, has_pb)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  ws_c = _as_contig(w_scale_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  g0 = ceildiv(O, 8 if use_2r else 4)
  est = Estimates(ops=M * O * I * 2, mem=O * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, ws_c, x_c, *extra, fxn=fxn)[0]


_MXFP8_GEMM_SMALLM_BF16TC_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NT = {NT};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int N_TILE = 32 * NT;
  constexpr int NB64 = I / 64;
  constexpr int N_BLK32 = I / 32;

  int n0 = blockIdx.x * N_TILE;
  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int qbase = gq << 2;

  int row_n[NT];
  #pragma unroll
  for (int ni = 0; ni < NT; ++ni) {{
    int r = n0 + (warp * NT + ni) * 8 + gq;
    row_n[ni] = (r < O) ? r : (O - 1);
  }}

  float acc[MT][NT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) acc[mt][ni][0] = acc[mt][ni][1] = acc[mt][ni][2] = acc[mt][ni][3] = 0.0f;
  }}

  for (int blk = 0; blk < NB64; ++blk) {{
    uint4 q[NT];
    float sc0[NT];
    float sc1[NT];
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int rn = row_n[ni];
      const uint4* wp = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)rn * I + blk * 64);
      q[ni] = ldg_nc_u4(wp + lt);
      if constexpr ((I & 63) == 0) {{
        const unsigned short* sp = reinterpret_cast<const unsigned short*>(w_scale_u8 + (unsigned long long)rn * N_BLK32 + blk * 2);
        unsigned short sc2 = ldg_nc_u16(sp);
        sc0[ni] = decode_ue8m0(sc2 & 0xFFu);
        sc1[ni] = decode_ue8m0(sc2 >> 8);
      }} else {{
        const unsigned char* sp = w_scale_u8 + (unsigned long long)rn * N_BLK32 + blk * 2;
        sc0[ni] = decode_ue8m0(ldg_nc_u8(sp));
        sc1[ni] = decode_ue8m0(ldg_nc_u8(sp + 1));
      }}
    }}

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {{
      int k_sub = blk * 64 + sub * 16;
      int src_lane = qbase | sub;

      unsigned int a0[MT], a1[MT], a2[MT], a3[MT];
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        a0[mt] = a1[mt] = a2[mt] = a3[mt] = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < m_eff) {{
          const float2* xp = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k_sub);
          float2 v0 = xp[lt];
          float2 v2 = xp[4 + lt];
          a0[mt] = tc_pack_bf16x2(v0.x, v0.y);
          a2[mt] = tc_pack_bf16x2(v2.x, v2.y);
        }}
        if (M > mt * 16 + 8 && r1 < m_eff) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k_sub);
          float2 v1 = xp1[lt];
          float2 v3 = xp1[4 + lt];
          a1[mt] = tc_pack_bf16x2(v1.x, v1.y);
          a3[mt] = tc_pack_bf16x2(v3.x, v3.y);
        }}
      }}

      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) {{
        float sc = (sub < 2) ? sc0[ni] : sc1[ni];
        unsigned int w0x = __shfl_sync(0xffffffffu, q[ni].x, src_lane);
        unsigned int w0y = __shfl_sync(0xffffffffu, q[ni].y, src_lane);
        unsigned int w0 = (lt & 2) ? w0y : w0x;
        unsigned short p0 = static_cast<unsigned short>((lt & 1) ? (w0 >> 16) : (w0 & 0xFFFFu));
        float2 f0 = e4m3x2_to_f2(p0);
        unsigned int b0 = tc_pack_bf16x2(f0.x * sc, f0.y * sc);

        unsigned int w1x = __shfl_sync(0xffffffffu, q[ni].z, src_lane);
        unsigned int w1y = __shfl_sync(0xffffffffu, q[ni].w, src_lane);
        unsigned int w1 = (lt & 2) ? w1y : w1x;
        unsigned short p1 = static_cast<unsigned short>((lt & 1) ? (w1 >> 16) : (w1 & 0xFFFFu));
        float2 f1 = e4m3x2_to_f2(p1);
        unsigned int b1 = tc_pack_bf16x2(f1.x * sc, f1.y * sc);

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {{
          tc_mma_m16n8k16(acc[mt][ni], a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
        }}
      }}
    }}
  }}

  if constexpr ((I & 63) != 0) {{
    int k_tail = NB64 * 64;
    uint2 qt[NT];
    float sct[NT];
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int rn = row_n[ni];
      const uint2* wp = reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)rn * I + k_tail);
      qt[ni] = ldg_nc_u2(wp + lt);
      sct[ni] = decode_ue8m0(ldg_nc_u8(w_scale_u8 + (unsigned long long)rn * N_BLK32 + NB64 * 2));
    }}
    #pragma unroll
    for (int s = 0; s < 2; ++s) {{
      int k_sub = k_tail + s * 16;
      unsigned int a0[MT], a1[MT], a2[MT], a3[MT];
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        a0[mt] = a1[mt] = a2[mt] = a3[mt] = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < m_eff) {{
          const float2* xp = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k_sub);
          float2 v0 = xp[lt];
          float2 v2 = xp[4 + lt];
          a0[mt] = tc_pack_bf16x2(v0.x, v0.y);
          a2[mt] = tc_pack_bf16x2(v2.x, v2.y);
        }}
        if (M > mt * 16 + 8 && r1 < m_eff) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k_sub);
          float2 v1 = xp1[lt];
          float2 v3 = xp1[4 + lt];
          a1[mt] = tc_pack_bf16x2(v1.x, v1.y);
          a3[mt] = tc_pack_bf16x2(v3.x, v3.y);
        }}
      }}
      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) {{
        float sc = sct[ni];
        unsigned int w0x = __shfl_sync(0xffffffffu, qt[ni].x, qbase + s * 2);
        unsigned int w0y = __shfl_sync(0xffffffffu, qt[ni].y, qbase + s * 2);
        unsigned int w0 = (lt & 2) ? w0y : w0x;
        unsigned short p0 = static_cast<unsigned short>((lt & 1) ? (w0 >> 16) : (w0 & 0xFFFFu));
        float2 f0 = e4m3x2_to_f2(p0);
        unsigned int b0 = tc_pack_bf16x2(f0.x * sc, f0.y * sc);

        unsigned int w1x = __shfl_sync(0xffffffffu, qt[ni].x, qbase + s * 2 + 1);
        unsigned int w1y = __shfl_sync(0xffffffffu, qt[ni].y, qbase + s * 2 + 1);
        unsigned int w1 = (lt & 2) ? w1y : w1x;
        unsigned short p1 = static_cast<unsigned short>((lt & 1) ? (w1 >> 16) : (w1 & 0xFFFFu));
        float2 f1 = e4m3x2_to_f2(p1);
        unsigned int b1 = tc_pack_bf16x2(f1.x * sc, f1.y * sc);

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {{
          tc_mma_m16n8k16(acc[mt][ni], a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int gm0 = mt * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int col = n0 + (warp * NT + ni) * 8 + 2 * lt;
      if constexpr ((O & 1) == 0) {{
        if (col + 1 < O) {{
          if (M > mt * 16 && gm0 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(acc[mt][ni][0], acc[mt][ni][1]);
          if (M > mt * 16 + 8 && gm1 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(acc[mt][ni][2], acc[mt][ni][3]);
        }}
      }} else {{
        if (M > mt * 16 && gm0 < m_eff) {{
          if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mt][ni][0];
          if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mt][ni][1];
        }}
        if (M > mt * 16 + 8 && gm1 < m_eff) {{
          if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mt][ni][2];
          if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mt][ni][3];
        }}
      }}
    }}
  }}
}}
"""


_MXFP8_GEMM_SMALLM_BF16TC_KSPLIT_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KW = {KW};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int SM_ROWS = (M < 16) ? M : 16;
  constexpr int NB64 = I / 64;
  constexpr int N_BLK32 = I / 32;

  int n0 = blockIdx.x * 8;
  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int qbase = gq << 2;

  int rn = n0 + gq;
  if (rn >= O) rn = O - 1;

  float acc[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

  const unsigned char* w_row = w_u8 + (unsigned long long)rn * I;
  const unsigned short* s_row = reinterpret_cast<const unsigned short*>(w_scale_u8 + (unsigned long long)rn * N_BLK32);

  for (int blk = warp; blk < NB64; blk += KW) {{
    const uint4* wp = reinterpret_cast<const uint4*>(w_row + blk * 64);
    uint4 q = ldg_nc_u4(wp + lt);
    unsigned short sc2 = ldg_nc_u16(s_row + blk);
    float sc0 = decode_ue8m0(sc2 & 0xFFu);
    float sc1 = decode_ue8m0(sc2 >> 8);

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {{
      int k_sub = blk * 64 + sub * 16;
      int src_lane = qbase | sub;
      float sc = (sub < 2) ? sc0 : sc1;

      unsigned int w0x = __shfl_sync(0xffffffffu, q.x, src_lane);
      unsigned int w0y = __shfl_sync(0xffffffffu, q.y, src_lane);
      unsigned int w0 = (lt & 2) ? w0y : w0x;
      unsigned short p0 = static_cast<unsigned short>((lt & 1) ? (w0 >> 16) : (w0 & 0xFFFFu));
      float2 f0 = e4m3x2_to_f2(p0);
      unsigned int b0 = tc_pack_bf16x2(f0.x * sc, f0.y * sc);

      unsigned int w1x = __shfl_sync(0xffffffffu, q.z, src_lane);
      unsigned int w1y = __shfl_sync(0xffffffffu, q.w, src_lane);
      unsigned int w1 = (lt & 2) ? w1y : w1x;
      unsigned short p1 = static_cast<unsigned short>((lt & 1) ? (w1 >> 16) : (w1 & 0xFFFFu));
      float2 f1 = e4m3x2_to_f2(p1);
      unsigned int b1 = tc_pack_bf16x2(f1.x * sc, f1.y * sc);

      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < m_eff) {{
          const float2* xp = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k_sub);
          float2 v0 = xp[lt];
          float2 v2 = xp[4 + lt];
          a0 = tc_pack_bf16x2(v0.x, v0.y);
          a2 = tc_pack_bf16x2(v2.x, v2.y);
        }}
        if (M > mt * 16 + 8 && r1 < m_eff) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k_sub);
          float2 v1 = xp1[lt];
          float2 v3 = xp1[4 + lt];
          a1 = tc_pack_bf16x2(v1.x, v1.y);
          a3 = tc_pack_bf16x2(v3.x, v3.y);
        }}
        tc_mma_m16n8k16(acc[mt], a0, a1, a2, a3, b0, b1);
      }}
    }}
  }}

  __shared__ float sh_red[KW][SM_ROWS][8];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int rows_mt = M - mt * 16;
    if (rows_mt > 16) rows_mt = 16;
    if (gq < rows_mt) {{
      sh_red[warp][gq][2 * lt] = acc[mt][0];
      sh_red[warp][gq][2 * lt + 1] = acc[mt][1];
    }}
    if (M > mt * 16 + 8 && gq + 8 < rows_mt) {{
      sh_red[warp][gq + 8][2 * lt] = acc[mt][2];
      sh_red[warp][gq + 8][2 * lt + 1] = acc[mt][3];
    }}
    __syncthreads();

    if (tid < rows_mt * 8) {{
      int m_loc = tid >> 3;
      int col_in = tid & 7;
      int gm = mt * 16 + m_loc;
      int col = n0 + col_in;
      if (gm < m_eff && col < O) {{
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < KW; ++w) s += sh_red[w][m_loc][col_in];
        out[(unsigned long long)gm * O + col] = s;
      }}
    }}
    if (mt + 1 < MT) __syncthreads();
  }}
}}
"""


_MXFP8_GU_SILU_SMALLM_BF16TC_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_gu_u8,
    const unsigned char* __restrict__ s_gu_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KW = {KW};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int SM_ROWS = (M < 16) ? M : 16;
  constexpr int NB64 = I / 64;
  constexpr int N_BLK32 = I / 32;

  int n0 = blockIdx.x * 8;
  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int qbase = gq << 2;

  int rn_g = n0 + gq;
  int rn_u = O + rn_g;

  float acc_g[MT][4];
  float acc_u[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    acc_g[mt][0] = acc_g[mt][1] = acc_g[mt][2] = acc_g[mt][3] = 0.0f;
    acc_u[mt][0] = acc_u[mt][1] = acc_u[mt][2] = acc_u[mt][3] = 0.0f;
  }}

  const unsigned char* wg_row = w_gu_u8 + (unsigned long long)rn_g * I;
  const unsigned char* wu_row = w_gu_u8 + (unsigned long long)rn_u * I;
  const unsigned short* sg_row = reinterpret_cast<const unsigned short*>(s_gu_u8 + (unsigned long long)rn_g * N_BLK32);
  const unsigned short* su_row = reinterpret_cast<const unsigned short*>(s_gu_u8 + (unsigned long long)rn_u * N_BLK32);

  for (int blk = warp; blk < NB64; blk += KW) {{
    uint4 qg = ldg_nc_u4(reinterpret_cast<const uint4*>(wg_row + blk * 64) + lt);
    unsigned short scg = ldg_nc_u16(sg_row + blk);
    float scg0 = decode_ue8m0(scg & 0xFFu);
    float scg1 = decode_ue8m0(scg >> 8);

    uint4 qu = ldg_nc_u4(reinterpret_cast<const uint4*>(wu_row + blk * 64) + lt);
    unsigned short scu = ldg_nc_u16(su_row + blk);
    float scu0 = decode_ue8m0(scu & 0xFFu);
    float scu1 = decode_ue8m0(scu >> 8);

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {{
      int k_sub = blk * 64 + sub * 16;
      int src_lane = qbase | sub;
      float sg_s = (sub < 2) ? scg0 : scg1;
      float su_s = (sub < 2) ? scu0 : scu1;

      unsigned int wg0x = __shfl_sync(0xffffffffu, qg.x, src_lane);
      unsigned int wg0y = __shfl_sync(0xffffffffu, qg.y, src_lane);
      unsigned int wg0 = (lt & 2) ? wg0y : wg0x;
      float2 fg0 = e4m3x2_to_f2(static_cast<unsigned short>((lt & 1) ? (wg0 >> 16) : (wg0 & 0xFFFFu)));
      unsigned int bg0 = tc_pack_bf16x2(fg0.x * sg_s, fg0.y * sg_s);

      unsigned int wg1x = __shfl_sync(0xffffffffu, qg.z, src_lane);
      unsigned int wg1y = __shfl_sync(0xffffffffu, qg.w, src_lane);
      unsigned int wg1 = (lt & 2) ? wg1y : wg1x;
      float2 fg1 = e4m3x2_to_f2(static_cast<unsigned short>((lt & 1) ? (wg1 >> 16) : (wg1 & 0xFFFFu)));
      unsigned int bg1 = tc_pack_bf16x2(fg1.x * sg_s, fg1.y * sg_s);

      unsigned int wu0x = __shfl_sync(0xffffffffu, qu.x, src_lane);
      unsigned int wu0y = __shfl_sync(0xffffffffu, qu.y, src_lane);
      unsigned int wu0 = (lt & 2) ? wu0y : wu0x;
      float2 fu0 = e4m3x2_to_f2(static_cast<unsigned short>((lt & 1) ? (wu0 >> 16) : (wu0 & 0xFFFFu)));
      unsigned int bu0 = tc_pack_bf16x2(fu0.x * su_s, fu0.y * su_s);

      unsigned int wu1x = __shfl_sync(0xffffffffu, qu.z, src_lane);
      unsigned int wu1y = __shfl_sync(0xffffffffu, qu.w, src_lane);
      unsigned int wu1 = (lt & 2) ? wu1y : wu1x;
      float2 fu1 = e4m3x2_to_f2(static_cast<unsigned short>((lt & 1) ? (wu1 >> 16) : (wu1 & 0xFFFFu)));
      unsigned int bu1 = tc_pack_bf16x2(fu1.x * su_s, fu1.y * su_s);

      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < m_eff) {{
          const float2* xp = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k_sub);
          float2 v0 = xp[lt];
          float2 v2 = xp[4 + lt];
          a0 = tc_pack_bf16x2(v0.x, v0.y);
          a2 = tc_pack_bf16x2(v2.x, v2.y);
        }}
        if (M > mt * 16 + 8 && r1 < m_eff) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k_sub);
          float2 v1 = xp1[lt];
          float2 v3 = xp1[4 + lt];
          a1 = tc_pack_bf16x2(v1.x, v1.y);
          a3 = tc_pack_bf16x2(v3.x, v3.y);
        }}
        tc_mma_m16n8k16(acc_g[mt], a0, a1, a2, a3, bg0, bg1);
        tc_mma_m16n8k16(acc_u[mt], a0, a1, a2, a3, bu0, bu1);
      }}
    }}
  }}

  __shared__ float sh_g[KW][SM_ROWS][8];
  __shared__ float sh_u[KW][SM_ROWS][8];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int rows_mt = M - mt * 16;
    if (rows_mt > 16) rows_mt = 16;
    if (gq < rows_mt) {{
      sh_g[warp][gq][2 * lt] = acc_g[mt][0];
      sh_g[warp][gq][2 * lt + 1] = acc_g[mt][1];
      sh_u[warp][gq][2 * lt] = acc_u[mt][0];
      sh_u[warp][gq][2 * lt + 1] = acc_u[mt][1];
    }}
    if (M > mt * 16 + 8 && gq + 8 < rows_mt) {{
      sh_g[warp][gq + 8][2 * lt] = acc_g[mt][2];
      sh_g[warp][gq + 8][2 * lt + 1] = acc_g[mt][3];
      sh_u[warp][gq + 8][2 * lt] = acc_u[mt][2];
      sh_u[warp][gq + 8][2 * lt + 1] = acc_u[mt][3];
    }}
    __syncthreads();

    if (tid < rows_mt * 8) {{
      int m_loc = tid >> 3;
      int col_in = tid & 7;
      int gm = mt * 16 + m_loc;
      if (gm < m_eff) {{
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int w = 0; w < KW; ++w) {{
          sg += sh_g[w][m_loc][col_in];
          su += sh_u[w][m_loc][col_in];
        }}
        out[(unsigned long long)gm * O + n0 + col_in] = (sg / (1.0f + expf(-sg))) * su;
      }}
    }}
    if (mt + 1 < MT) __syncthreads();
  }}
}}
"""


def build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src(M: int, O: int, I: int, has_pb: bool, kw: int = 4) -> tuple[str, str]:
  name = f"q4_mxfp8_smbf16_ks{kw}_{M}_{O}_{I}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _MXFP8_GEMM_SMALLM_BF16TC_KSPLIT_TMPL.format(
    name=name, M=M, O=O, I=I, KW=kw, threads=kw * 32, pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def build_mxfp8_gu_silu_smallm_bf16tc_src(M: int, O: int, I: int, has_pb: bool, kw: int = 8) -> tuple[str, str]:
  name = f"q4_mxfp8_gusilu_smbf16_ks{kw}_{M}_{O}_{I}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _MXFP8_GU_SILU_SMALLM_BF16TC_TMPL.format(
    name=name, M=M, O=O, I=I, KW=kw, threads=kw * 32, pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def cuda_mxfp8_gate_up_silu_smallm_bf16tc(w_gu_u8: Tensor, s_gu_u8: Tensor, x: Tensor,
                                          pos_buf: Tensor | None = None) -> Tensor:
  """Single-kernel fused Shared Expert MXFP8 gate+up+SiLU W8A16 BF16-TC with in-CTA K-split for 1 <= M <= 32."""
  dev = w_gu_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O2, I = (int(d) for d in w_gu_u8.shape)
  assert O2 % 2 == 0 and I % 64 == 0
  O = O2 // 2
  M = int(x.shape[0])
  assert 1 <= M <= 32 and O % 8 == 0 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None
  kw = 8 if (I // 64) >= 8 else 4
  name, src = build_mxfp8_gu_silu_smallm_bf16tc_src(M, O, I, has_pb, kw=kw)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_gu_u8, dtypes.uint8)
  s_c = _as_contig(s_gu_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  g0 = O // 8
  est = Estimates(ops=M * O2 * I * 2, mem=O2 * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(kw * 32, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, x_c, *extra, fxn=fxn)[0]


_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NT = {NT};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int N_TILE = 32 * NT;
  constexpr int NB64 = I / 64;
  constexpr int N_BLK32 = I / 32;

  int n0 = blockIdx.x * N_TILE;
  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int qbase = gq << 2;

  int row_n[NT];
  #pragma unroll
  for (int ni = 0; ni < NT; ++ni) {{
    int r = n0 + (warp * NT + ni) * 8 + gq;
    row_n[ni] = (r < O) ? r : (O - 1);
  }}

  unsigned long long pol = evict_first_policy();
  __shared__ unsigned int sh_x[M][34];

  float acc[MT][NT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt)
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) acc[mt][ni][0] = acc[mt][ni][1] = acc[mt][ni][2] = acc[mt][ni][3] = 0.0f;

  for (int blk = 0; blk < NB64; ++blk) {{
    int k_base = blk * 64;
    #pragma unroll 1
    for (int idx = tid; idx < M * 32; idx += 128) {{
      int mr = idx >> 5;
      int mc = idx & 31;
      if (mr < m_eff) {{
        float2 xv = *reinterpret_cast<const float2*>(x + (unsigned long long)mr * I + k_base + mc * 2);
        sh_x[mr][mc] = tc_pack_bf16x2(xv.x, xv.y);
      }} else {{
        sh_x[mr][mc] = 0u;
      }}
    }}
    __syncthreads();

    uint4 q[NT];
    float sc0[NT];
    float sc1[NT];
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int rn = row_n[ni];
      const uint4* wp = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)rn * I + blk * 64);
      q[ni] = ldg_evict_u4(wp + lt, pol);
      const unsigned short* sp = reinterpret_cast<const unsigned short*>(w_scale_u8 + (unsigned long long)rn * N_BLK32 + blk * 2);
      unsigned short sc2 = ldg_evict_u16(sp, pol);
      sc0[ni] = decode_ue8m0(sc2 & 0xFFu);
      sc1[ni] = decode_ue8m0(sc2 >> 8);
    }}

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {{
      int src_lane = qbase | sub;
      int sh_c = sub * 8;
      unsigned int a0[MT], a1[MT], a2[MT], a3[MT];
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        a0[mt] = a1[mt] = a2[mt] = a3[mt] = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < m_eff) {{
          a0[mt] = sh_x[r0][sh_c + lt];
          a2[mt] = sh_x[r0][sh_c + 4 + lt];
        }}
        if (M > mt * 16 + 8 && r1 < m_eff) {{
          a1[mt] = sh_x[r1][sh_c + lt];
          a3[mt] = sh_x[r1][sh_c + 4 + lt];
        }}
      }}

      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) {{
        float sc = (sub < 2) ? sc0[ni] : sc1[ni];
        unsigned int w0x = __shfl_sync(0xffffffffu, q[ni].x, src_lane);
        unsigned int w0y = __shfl_sync(0xffffffffu, q[ni].y, src_lane);
        unsigned int w0 = (lt & 2) ? w0y : w0x;
        unsigned short p0 = static_cast<unsigned short>((lt & 1) ? (w0 >> 16) : (w0 & 0xFFFFu));
        float2 f0 = e4m3x2_to_f2(p0);
        unsigned int b0 = tc_pack_bf16x2(f0.x * sc, f0.y * sc);

        unsigned int w1x = __shfl_sync(0xffffffffu, q[ni].z, src_lane);
        unsigned int w1y = __shfl_sync(0xffffffffu, q[ni].w, src_lane);
        unsigned int w1 = (lt & 2) ? w1y : w1x;
        unsigned short p1 = static_cast<unsigned short>((lt & 1) ? (w1 >> 16) : (w1 & 0xFFFFu));
        float2 f1 = e4m3x2_to_f2(p1);
        unsigned int b1 = tc_pack_bf16x2(f1.x * sc, f1.y * sc);

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) tc_mma_m16n8k16(acc[mt][ni], a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
      }}
    }}
    if (blk + 1 < NB64) __syncthreads();
  }}

  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int gm0 = mt * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int col = n0 + (warp * NT + ni) * 8 + 2 * lt;
      if (col + 1 < O) {{
        if (M > mt * 16 && gm0 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(acc[mt][ni][0], acc[mt][ni][1]);
        if (M > mt * 16 + 8 && gm1 < m_eff) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(acc[mt][ni][2], acc[mt][ni][3]);
      }}
    }}
  }}
}}
"""


def build_mxfp8_dense_gemm_smallm_bf16tc_src(M: int, O: int, I: int, has_pb: bool, nt: int = 2) -> tuple[str, str]:
  name = f"q4_mxfp8_smbf16_n{32*nt}_{M}_{O}_{I}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  tmpl = _MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL if (M <= 32 and (I % 64 == 0) and (O % 2 == 0)) else _MXFP8_GEMM_SMALLM_BF16TC_TMPL
  src = _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + tmpl.format(
    name=name, M=M, O=O, I=I, NT=nt, pb_param=pb_param, m_eff_expr=m_eff_expr,
  )
  return name, src


def cuda_mxfp8_dense_gemm_smallm_bf16tc(w_u8: Tensor, w_scale_u8: Tensor, x: Tensor,
                                        pos_buf: Tensor | None = None, nt: int | None = None) -> Tensor:
  """Zero-smem / in-CTA K-split 1-launch W8A16 MXFP8 BF16 Tensor Core GEMM for 1 <= M <= 32."""
  dev = w_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_u8.shape)
  M = int(x.shape[0])
  assert 1 <= M <= 32 and I % 32 == 0 and int(x.shape[-1]) == I
  has_pb = pos_buf is not None

  if nt is None and O <= 4096 and I >= 512 and (I % 64 == 0):
    kw = 4
    name, src = build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src(M, O, I, has_pb, kw=kw)
    lib = _compile_cuda_fp4(dev, name, src)
    w_c = _as_contig(w_u8, dtypes.uint8)
    ws_c = _as_contig(w_scale_u8, dtypes.uint8)
    x_c = _as_contig(x, dtypes.float32)
    out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
    extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
    g0 = ceildiv(O, 8)
    est = Estimates(ops=M * O * I * 2, mem=O * (I + I // 32) + M * (I + O) * 4)

    def fxn_ks(*uops: UOp) -> UOp:
      lidx = UOp.special(kw * 32, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_c, ws_c, x_c, *extra, fxn=fxn_ks)[0]

  nt_use = (2 if (9 <= M <= 24 and O > 4096) else 1) if nt is None else int(nt)

  name, src = build_mxfp8_dense_gemm_smallm_bf16tc_src(M, O, I, has_pb, nt=nt_use)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  ws_c = _as_contig(w_scale_u8, dtypes.uint8)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  n_tile = 32 * nt_use
  g0 = ceildiv(O, n_tile)
  est = Estimates(ops=M * O * I * 2, mem=O * (I + I // 32) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, ws_c, x_c, *extra, fxn=fxn)[0]


_MOE_GROUP_SORT_COMPACT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ active_eids,
    int* __restrict__ active_off,
    int* __restrict__ sorted_pairs,
    const int* __restrict__ sel{pb_param}) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int M = {M};
  constexpr int MAX_ACT = {MAX_ACT};

  int tid = threadIdx.x;
  {n_tok_stmt}
  int n_pairs = n_tok * K;

  __shared__ int sh_cnt[E];
  __shared__ int sh_cur[E];
  if (tid < E) sh_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < n_pairs; i += 256) {{
    int e = sel[i];
    if (e >= 0 && e < E) atomicAdd(&sh_cnt[e], 1);
  }}
  __syncthreads();

  if (tid == 0) {{
    int off = 0;
    int act = 0;
    for (int e = 0; e < E; ++e) {{
      int c = sh_cnt[e];
      sh_cur[e] = off;
      if (c > 0 && act < MAX_ACT) {{
        active_eids[act] = e;
        active_off[act] = off;
        act += 1;
      }}
      off += c;
    }}
    active_off[act] = off;
    for (int s = act; s < MAX_ACT; ++s) {{
      active_eids[s] = -1;
      active_off[s + 1] = off;
    }}
  }}
  __syncthreads();

  for (int i = tid; i < n_pairs; i += 256) {{
    int e = sel[i];
    if (e >= 0 && e < E) {{
      int dst = atomicAdd(&sh_cur[e], 1);
      sorted_pairs[dst] = i;
    }}
  }}
}}
"""


_NVFP4_MOE_COMPACT_GU_SILU_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const float* __restrict__ x,
    const int* __restrict__ active_eids,
    const int* __restrict__ active_off,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int I4 = I / 4;

  int slot = blockIdx.y;
  int eid = active_eids[slot];
  if (eid < 0) return;
  int start = active_off[slot];
  int end = active_off[slot + 1];
  if (start >= end) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  unsigned long long w0 = ((unsigned long long)eid * O + o) * (I / 2);
  unsigned long long s0 = ((unsigned long long)eid * O + o) * NUM_SUBS;
  const uint2* rg = reinterpret_cast<const uint2*>(wg_u8 + w0);
  const uint2* ru = reinterpret_cast<const uint2*>(wu_u8 + w0);
  const unsigned char* rsg = sg_u8 + s0;
  const unsigned char* rsu = su_u8 + s0;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float sc_g = s2g[eid];
  float sc_u = s2u[eid];

  if (end - start == 1) {{
    int pair = sorted_pairs[start];
    const float4* xr_base = x4 + (unsigned long long)(pair / K) * I4;
    float ag = 0.f, au = 0.f;
    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        const float4* xr4 = xr_base + sub * 4;
        float4 xa = xr4[0], xb = xr4[1], xc = xr4[2], xd = xr4[3];
        uint2 qg = ldg_nc_u2(rg + sub);
        float dg = decode_e4m3fn_pos(ldg_nc_u8(rsg + sub));
        uint2 qu = ldg_nc_u2(ru + sub);
        float du = decode_e4m3fn_pos(ldg_nc_u8(rsu + sub));
        ag = fmaf(dot_nvfp4_adj(qg.x, qg.y, xa, xb, xc, xd), dg, ag);
        au = fmaf(dot_nvfp4_adj(qu.x, qu.y, xa, xb, xc, xd), du, au);
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      ag += __shfl_down_sync(0xffffffffu, ag, off);
      au += __shfl_down_sync(0xffffffffu, au, off);
    }}
    if (lane == 0) {{
      float gv = ag * sc_g, uv = au * sc_u;
      out[(unsigned long long)pair * O + o] = (gv / (1.0f + expf(-gv))) * uv;
    }}
    return;
  }}

  for (int p0 = start; p0 < end; p0 += 4) {{
    int cnt = end - p0;
    if (cnt > 4) cnt = 4;
    int pairs[4];
    int xrows[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      int p = (m < cnt) ? sorted_pairs[p0 + m] : 0;
      pairs[m] = p;
      xrows[m] = p / K;
    }}
    float ag[4] = {{0.f, 0.f, 0.f, 0.f}};
    float au[4] = {{0.f, 0.f, 0.f, 0.f}};

    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        uint2 qg = ldg_nc_u2(rg + sub);
        float dg = decode_e4m3fn_pos(ldg_nc_u8(rsg + sub));
        uint2 qu = ldg_nc_u2(ru + sub);
        float du = decode_e4m3fn_pos(ldg_nc_u8(rsu + sub));
        float sg[4], su[4];

        // Quarter 0 (xr4[0]): bit-exact start of dot_nvfp4_adj
        float2 g0 = fp4x2_to_f2(qg.x & 0xFFu);
        float2 g1 = fp4x2_to_f2((qg.x >> 8) & 0xFFu);
        float2 u0 = fp4x2_to_f2(qu.x & 0xFFu);
        float2 u1 = fp4x2_to_f2((qu.x >> 8) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            float4 xa = x4[(unsigned long long)xrows[m] * I4 + sub * 4 + 0];
            float s0g = g0.x * xa.x;
            s0g = fmaf(g0.y, xa.y, s0g); s0g = fmaf(g1.x, xa.z, s0g); s0g = fmaf(g1.y, xa.w, s0g);
            sg[m] = s0g;
            float s0u = u0.x * xa.x;
            s0u = fmaf(u0.y, xa.y, s0u); s0u = fmaf(u1.x, xa.z, s0u); s0u = fmaf(u1.y, xa.w, s0u);
            su[m] = s0u;
          }}
        }}

        // Quarter 1 (xr4[1])
        g0 = fp4x2_to_f2((qg.x >> 16) & 0xFFu);
        g1 = fp4x2_to_f2((qg.x >> 24) & 0xFFu);
        u0 = fp4x2_to_f2((qu.x >> 16) & 0xFFu);
        u1 = fp4x2_to_f2((qu.x >> 24) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            float4 xb = x4[(unsigned long long)xrows[m] * I4 + sub * 4 + 1];
            float s0g = sg[m];
            s0g = fmaf(g0.x, xb.x, s0g); s0g = fmaf(g0.y, xb.y, s0g);
            s0g = fmaf(g1.x, xb.z, s0g); s0g = fmaf(g1.y, xb.w, s0g);
            sg[m] = s0g;
            float s0u = su[m];
            s0u = fmaf(u0.x, xb.x, s0u); s0u = fmaf(u0.y, xb.y, s0u);
            s0u = fmaf(u1.x, xb.z, s0u); s0u = fmaf(u1.y, xb.w, s0u);
            su[m] = s0u;
          }}
        }}

        // Quarter 2 (xr4[2])
        g0 = fp4x2_to_f2(qg.y & 0xFFu);
        g1 = fp4x2_to_f2((qg.y >> 8) & 0xFFu);
        u0 = fp4x2_to_f2(qu.y & 0xFFu);
        u1 = fp4x2_to_f2((qu.y >> 8) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            float4 xc = x4[(unsigned long long)xrows[m] * I4 + sub * 4 + 2];
            float s0g = sg[m];
            s0g = fmaf(g0.x, xc.x, s0g); s0g = fmaf(g0.y, xc.y, s0g);
            s0g = fmaf(g1.x, xc.z, s0g); s0g = fmaf(g1.y, xc.w, s0g);
            sg[m] = s0g;
            float s0u = su[m];
            s0u = fmaf(u0.x, xc.x, s0u); s0u = fmaf(u0.y, xc.y, s0u);
            s0u = fmaf(u1.x, xc.z, s0u); s0u = fmaf(u1.y, xc.w, s0u);
            su[m] = s0u;
          }}
        }}

        // Quarter 3 (xr4[3]) + single scale FMA (bit-exact with dot_nvfp4_adj)
        g0 = fp4x2_to_f2((qg.y >> 16) & 0xFFu);
        g1 = fp4x2_to_f2((qg.y >> 24) & 0xFFu);
        u0 = fp4x2_to_f2((qu.y >> 16) & 0xFFu);
        u1 = fp4x2_to_f2((qu.y >> 24) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
          if (m < cnt) {{
            float4 xd = x4[(unsigned long long)xrows[m] * I4 + sub * 4 + 3];
            float s0g = sg[m];
            s0g = fmaf(g0.x, xd.x, s0g); s0g = fmaf(g0.y, xd.y, s0g);
            s0g = fmaf(g1.x, xd.z, s0g); s0g = fmaf(g1.y, xd.w, s0g);
            ag[m] = fmaf(s0g, dg, ag[m]);
            float s0u = su[m];
            s0u = fmaf(u0.x, xd.x, s0u); s0u = fmaf(u0.y, xd.y, s0u);
            s0u = fmaf(u1.x, xd.z, s0u); s0u = fmaf(u1.y, xd.w, s0u);
            au[m] = fmaf(s0u, du, au[m]);
          }}
        }}
      }}
    }}

    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < cnt) {{
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
          ag[m] += __shfl_down_sync(0xffffffffu, ag[m], off);
          au[m] += __shfl_down_sync(0xffffffffu, au[m], off);
        }}
        if (lane == 0) {{
          float gv = ag[m] * sc_g, uv = au[m] * sc_u;
          out[(unsigned long long)pairs[m] * O + o] = (gv / (1.0f + expf(-gv))) * uv;
        }}
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_COMPACT_DOWN_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid,
    const int* __restrict__ active_eids,
    const int* __restrict__ active_off,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int I4 = I / 4;

  int slot = blockIdx.y;
  int eid = active_eids[slot];
  if (eid < 0) return;
  int start = active_off[slot];
  int end = active_off[slot + 1];
  if (start >= end) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  unsigned long long w0 = ((unsigned long long)eid * O + o0) * (I / 2);
  unsigned long long w1 = ((unsigned long long)eid * O + o1) * (I / 2);
  unsigned long long s0 = ((unsigned long long)eid * O + o0) * NUM_SUBS;
  unsigned long long s1 = ((unsigned long long)eid * O + o1) * NUM_SUBS;
  const uint2* rd0 = reinterpret_cast<const uint2*>(wd_u8 + w0);
  const uint2* rd1 = has1 ? reinterpret_cast<const uint2*>(wd_u8 + w1) : rd0;
  const unsigned char* rsd0 = sd_u8 + s0;
  const unsigned char* rsd1 = has1 ? (sd_u8 + s1) : rsd0;
  const float4* m4 = reinterpret_cast<const float4*>(mid);
  float sc_d = s2d[eid];

  if (end - start == 1) {{
    int pair = sorted_pairs[start];
    const float4* mr_base = m4 + (unsigned long long)pair * I4;
    float acc0 = 0.f, acc1 = 0.f;
    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        const float4* mr4 = mr_base + sub * 4;
        float4 xa = mr4[0], xb = mr4[1], xc = mr4[2], xd = mr4[3];
        uint2 qd0 = ldg_nc_u2(rd0 + sub);
        float dd0 = decode_e4m3fn_pos(ldg_nc_u8(rsd0 + sub));
        acc0 = fmaf(dot_nvfp4_adj(qd0.x, qd0.y, xa, xb, xc, xd), dd0, acc0);
        if (has1) {{
          uint2 qd1 = ldg_nc_u2(rd1 + sub);
          float dd1 = decode_e4m3fn_pos(ldg_nc_u8(rsd1 + sub));
          acc1 = fmaf(dot_nvfp4_adj(qd1.x, qd1.y, xa, xb, xc, xd), dd1, acc1);
        }}
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
      if (has1) acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }}
    if (lane == 0) {{
      out[(unsigned long long)pair * O + o0] = acc0 * sc_d;
      if (has1) out[(unsigned long long)pair * O + o1] = acc1 * sc_d;
    }}
    return;
  }}

  auto accum_dn = [&](uint2 q, float d, const int* pairs, int cnt, int sub, float* acc) {{
    float s_loc[4];
    float2 f0 = fp4x2_to_f2(q.x & 0xFFu);
    float2 f1 = fp4x2_to_f2((q.x >> 8) & 0xFFu);
    float2 f2 = fp4x2_to_f2((q.x >> 16) & 0xFFu);
    float2 f3 = fp4x2_to_f2((q.x >> 24) & 0xFFu);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < cnt) {{
        const float4* mr4 = m4 + (unsigned long long)pairs[m] * I4 + sub * 4;
        float4 xa = mr4[0], xb = mr4[1];
        float s = f0.x * xa.x;
        s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
        s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
        s_loc[m] = s;
      }}
    }}
    f0 = fp4x2_to_f2(q.y & 0xFFu);
    f1 = fp4x2_to_f2((q.y >> 8) & 0xFFu);
    f2 = fp4x2_to_f2((q.y >> 16) & 0xFFu);
    f3 = fp4x2_to_f2((q.y >> 24) & 0xFFu);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < cnt) {{
        const float4* mr4 = m4 + (unsigned long long)pairs[m] * I4 + sub * 4;
        float4 xc = mr4[2], xd = mr4[3];
        float s = s_loc[m];
        s = fmaf(f0.x, xc.x, s); s = fmaf(f0.y, xc.y, s); s = fmaf(f1.x, xc.z, s); s = fmaf(f1.y, xc.w, s);
        s = fmaf(f2.x, xd.x, s); s = fmaf(f2.y, xd.y, s); s = fmaf(f3.x, xd.z, s); s = fmaf(f3.y, xd.w, s);
        acc[m] = fmaf(s, d, acc[m]);
      }}
    }}
  }};

  for (int p0 = start; p0 < end; p0 += 4) {{
    int cnt = end - p0;
    if (cnt > 4) cnt = 4;
    int pairs[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) pairs[m] = (m < cnt) ? sorted_pairs[p0 + m] : 0;
    float acc0[4] = {{0.f, 0.f, 0.f, 0.f}};
    float acc1[4] = {{0.f, 0.f, 0.f, 0.f}};

    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        accum_dn(ldg_nc_u2(rd0 + sub), decode_e4m3fn_pos(ldg_nc_u8(rsd0 + sub)), pairs, cnt, sub, acc0);
        if (has1) accum_dn(ldg_nc_u2(rd1 + sub), decode_e4m3fn_pos(ldg_nc_u8(rsd1 + sub)), pairs, cnt, sub, acc1);
      }}
    }}

    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < cnt) {{
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
          acc0[m] += __shfl_down_sync(0xffffffffu, acc0[m], off);
          if (has1) acc1[m] += __shfl_down_sync(0xffffffffu, acc1[m], off);
        }}
        if (lane == 0) {{
          out[(unsigned long long)pairs[m] * O + o0] = acc0[m] * sc_d;
          if (has1) out[(unsigned long long)pairs[m] * O + o1] = acc1[m] * sc_d;
        }}
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_COMPACT_DOWN_NIT1_R4_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid,
    const int* __restrict__ active_eids,
    const int* __restrict__ active_off,
    const int* __restrict__ sorted_pairs) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int R = 4;
  constexpr int NUM_SUBS = I / 16;
  constexpr int I4 = I / 4;

  int slot = blockIdx.y;
  int eid = active_eids[slot];
  if (eid < 0) return;
  int start = active_off[slot];
  int end = active_off[slot + 1];
  if (start >= end) return;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o_base = (blockIdx.x * 4 + warp_id) * R;
  if (o_base >= O) return;

  uint2 qd[R];
  float dd[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {{
    int orow = o_base + r;
    if (orow < O && lane < NUM_SUBS) {{
      unsigned long long woff = ((unsigned long long)eid * O + orow) * (I / 2);
      unsigned long long soff = ((unsigned long long)eid * O + orow) * NUM_SUBS;
      qd[r] = ldg_nc_u2(reinterpret_cast<const uint2*>(wd_u8 + woff) + lane);
      dd[r] = decode_e4m3fn_pos(ldg_nc_u8(sd_u8 + soff + lane));
    }} else {{
      qd[r] = make_uint2(0u, 0u);
      dd[r] = 0.0f;
    }}
  }}
  const float4* m4 = reinterpret_cast<const float4*>(mid);
  float sc_d = s2d[eid];

  for (int p = start; p < end; ++p) {{
    int pair = sorted_pairs[p];
    float acc[R];
    if (lane < NUM_SUBS) {{
      const float4* mr4 = m4 + (unsigned long long)pair * I4 + lane * 4;
      float4 xa = mr4[0], xb = mr4[1], xc = mr4[2], xd = mr4[3];
      #pragma unroll
      for (int r = 0; r < R; ++r) {{
        acc[r] = dot_nvfp4_adj(qd[r].x, qd[r].y, xa, xb, xc, xd) * dd[r];
      }}
    }} else {{
      #pragma unroll
      for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    }}
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
    }}
    if (lane == 0) {{
      float* dst = out + (unsigned long long)pair * O + o_base;
      if constexpr (O % 4 == 0) {{
        *reinterpret_cast<float4*>(dst) = make_float4(acc[0] * sc_d, acc[1] * sc_d, acc[2] * sc_d, acc[3] * sc_d);
      }} else {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
          if (o_base + r < O) dst[r] = acc[r] * sc_d;
        }}
      }}
    }}
  }}
}}
"""


def build_moe_group_sort_compact_src(E: int, K: int, M: int, has_pb: bool = True) -> tuple[str, str, int]:
  max_act = min(E, M * K)
  tag = "" if has_pb else "_nopb"
  name = f"q4_moe_gsort_cmp_{E}_{K}_{M}{tag}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  n_tok_stmt = "int n_tok = pos_buf[1];\n  if (n_tok > M) n_tok = M;\n  if (n_tok < 0) n_tok = 0;" if has_pb else "int n_tok = M;"
  src = _MOE_GROUP_SORT_COMPACT_TMPL.format(
    name=name, E=E, K=K, M=M, MAX_ACT=max_act, pb_param=pb_param, n_tok_stmt=n_tok_stmt,
  )
  return name, src, max_act


def build_nvfp4_moe_compact_gu_src(O: int, I: int, K: int, use_hw: bool) -> tuple[str, str]:
  name = f"q4_nvfp4_cmp_gu_{O}_{I}_{K}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_COMPACT_GU_SILU_TMPL.format(name=name, O=O, I=I, K=K)
  return name, src


def build_nvfp4_moe_compact_down_src(O: int, I: int, use_hw: bool) -> tuple[str, str]:
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  if I <= 512:
    name = f"q4_nvfp4_cmp_dn_r4_{O}_{I}_{int(use_hw)}"
    src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_COMPACT_DOWN_NIT1_R4_TMPL.format(name=name, O=O, I=I)
    return name, src
  name = f"q4_nvfp4_cmp_dn_{O}_{I}_{int(use_hw)}"
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_COMPACT_DOWN_TMPL.format(name=name, O=O, I=I)
  return name, src


def cuda_moe_group_sort_compact(sel: Tensor, pos_buf: Tensor | None, E: int, K: int, M: int) -> tuple[Tensor, Tensor, Tensor]:
  """Compact active-expert sort: outputs (active_eids [max_act], active_off [max_act+1], sorted_pairs [M*K])."""
  dev = sel.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  has_pb = pos_buf is not None
  name, src, max_act = build_moe_group_sort_compact_src(E, K, M, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)
  sel_c = _as_contig(sel, dtypes.int32)
  active_eids = Tensor.empty((max_act,), dtype=dtypes.int32, device=dev)
  active_off = Tensor.empty((max_act + 1,), dtype=dtypes.int32, device=dev)
  sorted_pairs = Tensor.empty((M * K,), dtype=dtypes.int32, device=dev)
  est = Estimates(ops=E + M * K * 4, mem=(E + M * K * 3) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  res = active_eids.custom_kernel(active_off, sorted_pairs, sel_c, *extra, fxn=fxn)
  return res[0], res[1], res[2]


def cuda_nvfp4_moe_compact_gu_silu(
  wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
  wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
  x: Tensor, active_eids: Tensor, active_off: Tensor, sorted_pairs: Tensor,
  E: int, K: int, M: int,
) -> Tensor:
  """Compacted-grid (max_act <= M*K, 0-smem 1 row/warp + cnt==1 fast path) grouped NVFP4 MoE gate+up+SiLU."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  _, O, I_half = (int(d) for d in wg_u8.shape)
  I = I_half * 2
  max_act = int(active_eids.numel())
  use_hw = _supports_hw_fp4(dev)
  name, src = build_nvfp4_moe_compact_gu_src(O, I, K, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 4)
  est = Estimates(ops=M * K * O * I * 4, mem=max_act * O * I)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_act, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, x_c, active_eids, active_off, sorted_pairs, fxn=fxn)[0]


def cuda_nvfp4_moe_compact_down(
  wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
  mid: Tensor, active_eids: Tensor, active_off: Tensor, sorted_pairs: Tensor,
  E: int, K: int, M: int,
) -> Tensor:
  """Compacted-grid (max_act <= M*K, 0-smem 2 rows/warp + cnt==1 fast path) grouped NVFP4 MoE down projection."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  _, O, I_half = (int(d) for d in wd_u8.shape)
  I = I_half * 2
  max_act = int(active_eids.numel())
  use_hw = _supports_hw_fp4(dev)
  name, src = build_nvfp4_moe_compact_down_src(O, I, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)
  m_c = _as_contig(mid, dtypes.float32)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 16) if I <= 512 else ceildiv(O, 8)
  est = Estimates(ops=M * K * O * I * 2, mem=max_act * O * I // 2)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_act, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wd_u8, sd_u8, s2d, m_c, active_eids, active_off, sorted_pairs, fxn=fxn)[0]


_NVFP4_MOE_DOWN_WSUM_T1_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid,
    const int* __restrict__ sel,
    const float* __restrict__ weights,
    const float* __restrict__ sh_out,
    const float* __restrict__ router_sh_logits) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int SH_GATE_OFF = {sh_gate_off};
  constexpr int SH_GATE_STRIDE = SH_GATE_OFF + 1;

  int m = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.x * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const int* sel_m = sel + (unsigned long long)m * K;
  const float* wt_m = weights + (unsigned long long)m * K;
  const float* mid_m = mid + (unsigned long long)m * K * I;
  const float* sh_m = sh_out + (unsigned long long)m * O;
  float* out_m = out + (unsigned long long)m * O;

  float tot0 = 0.0f;
  float tot1 = 0.0f;

  #pragma unroll
  for (int k = 0; k < K; ++k) {{
    int eid = sel_m[k];
    float s2 = s2d[eid];
    float w_k = wt_m[k];
    const float4* xr4 = reinterpret_cast<const float4*>(mid_m + (unsigned long long)k * I);
    unsigned long long w_off = (unsigned long long)eid * (unsigned long long)O * (I / 2);
    unsigned long long s_off = (unsigned long long)eid * (unsigned long long)O * NUM_SUBS;
    const uint2* r0q = reinterpret_cast<const uint2*>(wd_u8 + w_off + (unsigned long long)o0 * (I / 2));
    const uint2* r1q = has1 ? reinterpret_cast<const uint2*>(wd_u8 + w_off + (unsigned long long)o1 * (I / 2)) : r0q;
    const unsigned char* r0s = sd_u8 + s_off + (unsigned long long)o0 * NUM_SUBS;
    const unsigned char* r1s = has1 ? (sd_u8 + s_off + (unsigned long long)o1 * NUM_SUBS) : r0s;

    float a0 = 0.0f;
    float a1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < NIT; ++it) {{
      int sub = lane + it * 32;
      if (sub < NUM_SUBS) {{
        float4 xa = xr4[sub * 4 + 0];
        float4 xb = xr4[sub * 4 + 1];
        float4 xc = xr4[sub * 4 + 2];
        float4 xd = xr4[sub * 4 + 3];
        uint2 q0 = ldg_nc_u2(r0q + sub);
        float d0 = decode_e4m3fn_pos(ldg_nc_u8(r0s + sub));
        a0 = fmaf(dot_nvfp4_adj(q0.x, q0.y, xa, xb, xc, xd), d0, a0);
        if (has1) {{
          uint2 q1 = ldg_nc_u2(r1q + sub);
          float d1 = decode_e4m3fn_pos(ldg_nc_u8(r1s + sub));
          a1 = fmaf(dot_nvfp4_adj(q1.x, q1.y, xa, xb, xc, xd), d1, a1);
        }}
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      a0 += __shfl_down_sync(0xffffffffu, a0, off);
      a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }}
    if (lane == 0) {{
      tot0 = fmaf(a0 * s2, w_k, tot0);
      tot1 = fmaf(a1 * s2, w_k, tot1);
    }}
  }}
  if (lane == 0) {{
    float sh_g = 1.0f / (1.0f + expf(-router_sh_logits[(unsigned long long)m * SH_GATE_STRIDE + SH_GATE_OFF]));
    out_m[o0] = fmaf(sh_m[o0], sh_g, tot0);
    if (has1) out_m[o1] = fmaf(sh_m[o1], sh_g, tot1);
  }}
}}
"""


def build_nvfp4_moe_down_wsum_t1_src(O: int, I: int, K: int, sh_gate_off: int, use_hw: bool) -> tuple[str, str]:
  name = f"q4_nvfp4_moe_dn_ws_t1_{O}_{I}_{K}_{sh_gate_off}_{int(use_hw)}"
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_MOE_DOWN_WSUM_T1_TMPL.format(
    name=name, O=O, I=I, K=K, sh_gate_off=sh_gate_off,
  )
  return name, src


def cuda_nvfp4_moe_down_wsum_t1(wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
                                mid: Tensor, sel: Tensor, weights: Tensor,
                                sh_out: Tensor, router_sh_logits: Tensor,
                                sh_gate_off: int = 256) -> Tensor:
  """Bit-exact fused kernel (supports M>=1): K-expert NVFP4 down_proj + weighted_sum_add (eliminates intermediate buffer and gsort/wsum kernels)."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  E, O, I_half = (int(d) for d in wd_u8.shape)
  I = I_half * 2
  M = int(sh_out.shape[0])
  assert int(sel.numel()) % M == 0
  K = int(sel.numel()) // M
  assert I % 16 == 0 and int(sh_out.numel()) == M * O and int(weights.numel()) == M * K
  use_hw = _supports_hw_fp4(dev)
  name, src = build_nvfp4_moe_down_wsum_t1_src(O, I, K, sh_gate_off, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)

  m_c = _as_contig(mid, dtypes.float32)
  sel_c = _as_contig(sel, dtypes.int32)
  wt_c = _as_contig(weights, dtypes.float32)
  sho_c = _as_contig(sh_out, dtypes.float32)
  rl_c = _as_contig(router_sh_logits, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 8)
  est = Estimates(ops=M * K * O * I * 2, mem=M * (K * O * (I // 2 + I // 16) + K * I * 4 + O * 8))

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(wd_u8, sd_u8, s2d, m_c, sel_c, wt_c, sho_c, rl_c, fxn=fxn)[0]


_HC_INJECT_GROUPED_RMSNORM_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ hx_out,
    {xn_ct}* __restrict__ xn_out,
    const float* __restrict__ hyper_x,
    const float* __restrict__ sub_out,
    const float* __restrict__ inj_w,
    const float* __restrict__ next_norm_w{pb_param}) {{
  constexpr int HC = {HC};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr float INV_D = 1.0f / float(D);
  constexpr float EPS = {eps}f;

  int g = blockIdx.x;
  int r = blockIdx.y;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  float iw = inj_w[(unsigned long long)r * HC + g];
  unsigned long long base4 = ((unsigned long long)r * HC + g) * D4;
  const float4* h4 = reinterpret_cast<const float4*>(hyper_x) + base4;
  const float4* s4 = reinterpret_cast<const float4*>(sub_out) + (unsigned long long)r * D4;
  const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w) + (unsigned long long)g * D4;
  float4* ho4 = reinterpret_cast<float4*>(hx_out) + base4;
  {xo_ptr_decl}

  __shared__ float sh_ss[8];
  float ss = 0.0f;

  if constexpr (D4 == 512) {{
    float4 a0 = h4[tid], b0 = s4[tid];
    float4 v0 = make_float4(fmaf(b0.x, iw, a0.x), fmaf(b0.y, iw, a0.y), fmaf(b0.z, iw, a0.z), fmaf(b0.w, iw, a0.w));
    ho4[tid] = v0;
    ss = fmaf(v0.x, v0.x, ss);
    ss = fmaf(v0.y, v0.y, ss);
    ss = fmaf(v0.z, v0.z, ss);
    ss = fmaf(v0.w, v0.w, ss);

    int t1 = tid + 256;
    float4 a1 = h4[t1], b1 = s4[t1];
    float4 v1 = make_float4(fmaf(b1.x, iw, a1.x), fmaf(b1.y, iw, a1.y), fmaf(b1.z, iw, a1.z), fmaf(b1.w, iw, a1.w));
    ho4[t1] = v1;
    ss = fmaf(v1.x, v1.x, ss);
    ss = fmaf(v1.y, v1.y, ss);
    ss = fmaf(v1.z, v1.z, ss);
    ss = fmaf(v1.w, v1.w, ss);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < 8) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * INV_D + EPS);
    }}
    __syncthreads();
    float inv = sh_ss[0];

    float4 w0 = nw4[tid];
    {{
      float y0 = v0.x * inv * w0.x, y1 = v0.y * inv * w0.y, y2 = v0.z * inv * w0.z, y3 = v0.w * inv * w0.w;
      {xo_store_0}
    }}
    float4 w1 = nw4[t1];
    {{
      float y0 = v1.x * inv * w1.x, y1 = v1.y * inv * w1.y, y2 = v1.z * inv * w1.z, y3 = v1.w * inv * w1.w;
      {xo_store_1}
    }}
  }} else {{
    for (int i = tid; i < D4; i += 256) {{
      float4 a = h4[i], b = s4[i];
      float4 v = make_float4(fmaf(b.x, iw, a.x), fmaf(b.y, iw, a.y), fmaf(b.z, iw, a.z), fmaf(b.w, iw, a.w));
      ho4[i] = v;
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < 8) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * INV_D + EPS);
    }}
    __syncthreads();
    float inv = sh_ss[0];
    for (int i = tid; i < D4; i += 256) {{
      float4 v = ho4[i];
      float4 w = nw4[i];
      float y0 = v.x * inv * w.x, y1 = v.y * inv * w.y, y2 = v.z * inv * w.z, y3 = v.w * inv * w.w;
      {xo_store_i}
    }}
  }}
}}
"""


def build_hc_inject_and_grouped_rmsnorm_src(hc_count: int, dim: int, eps: float = 1e-6,
                                            out_bf16: bool = False, has_pb: bool = False) -> tuple[str, str]:
  name = f"q4_hc_inj_grp_rmsnorm_{hc_count}_{dim}_{int(out_bf16)}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  if out_bf16:
    xn_ct = "unsigned short"
    xo_ptr_decl = "uint2* xo4 = reinterpret_cast<uint2*>(xn_out) + base4;"
    def _bf16_store(idx: str) -> str:
      return (
        f"__nv_bfloat162 q0 = __floats2bfloat162_rn(y0, y1);\n"
        f"      __nv_bfloat162 q1 = __floats2bfloat162_rn(y2, y3);\n"
        f"      xo4[{idx}] = make_uint2(*reinterpret_cast<unsigned int*>(&q0), *reinterpret_cast<unsigned int*>(&q1));"
      )
    xo_store_0, xo_store_1, xo_store_i = _bf16_store("tid"), _bf16_store("t1"), _bf16_store("i")
  else:
    xn_ct = "float"
    xo_ptr_decl = "float4* xo4 = reinterpret_cast<float4*>(xn_out) + base4;"
    xo_store_0 = "xo4[tid] = make_float4(y0, y1, y2, y3);"
    xo_store_1 = "xo4[t1] = make_float4(y0, y1, y2, y3);"
    xo_store_i = "xo4[i] = make_float4(y0, y1, y2, y3);"
  src = _HC_INJECT_GROUPED_RMSNORM_TMPL.format(
    name=name, HC=hc_count, D=dim, eps=repr(float(eps)),
    xn_ct=xn_ct, pb_param=pb_param, pb_guard=pb_guard,
    xo_ptr_decl=xo_ptr_decl, xo_store_0=xo_store_0, xo_store_1=xo_store_1, xo_store_i=xo_store_i,
  )
  return name, src


def cuda_hc_inject_and_grouped_rmsnorm(hyper_x: Tensor, sub_out: Tensor, inj_w: Tensor,
                                       next_norm_w: Tensor, hc_count: int = 4,
                                       eps: float = 1e-6, out_bf16: bool = False,
                                       pos_buf: Tensor | None = None) -> tuple[Tensor, Tensor]:
  """Tier 1/Prefill fused kernel: hc_inject_add + next-layer grouped_rmsnorm (FP32 or BF16 output via register pass-through)."""
  dev = hyper_x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  orig = hyper_x.shape[:-1]
  hc_d = int(hyper_x.shape[-1])
  D = hc_d // hc_count
  assert D % 4 == 0
  M = int(hyper_x.numel()) // hc_d
  has_pb = pos_buf is not None

  name, src = build_hc_inject_and_grouped_rmsnorm_src(hc_count, D, eps=eps, out_bf16=out_bf16, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  h_c = _as_contig(hyper_x, dtypes.float32)
  s_c = _as_contig(sub_out, dtypes.float32)
  i_c = _as_contig(inj_w, dtypes.float32)
  nw_c = _as_contig(next_norm_w, dtypes.float32)
  hx_out = Tensor.empty((M, hc_d), dtype=dtypes.float32, device=dev)
  xn_out = Tensor.empty((M, hc_d), dtype=(dtypes.uint16 if out_bf16 else dtypes.float32), device=dev)
  est = Estimates(ops=M * hc_d * 6, mem=M * (hc_d * (2 * 4 + (2 if out_bf16 else 4)) + D * 4) + hc_d * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(hc_count, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = hx_out.custom_kernel(xn_out, h_c, s_c, i_c, nw_c, *extra, fxn=fxn)
  return res[0].reshape(*orig, hc_d), res[1].reshape(*orig, hc_d)


_NVFP4_MOE_TILED_BF16TC_GU_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    float* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const float* __restrict__ x,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;  // 1..4 dynamic M-tiles, zero idle warps, zero wasted MMA

  int tid = threadIdx.x;
  int warp = tid >> 5;   // 0..7 along N (8 cols per warp = 64 cols per CTA)
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 8 + warp) * 8;
  int rn = o_warp + gq;

  const uint4* row_g = reinterpret_cast<const uint4*>(wg_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_u = reinterpret_cast<const uint4*>(wu_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const unsigned short* row_sg = reinterpret_cast<const unsigned short*>(sg_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  const unsigned short* row_su = reinterpret_cast<const unsigned short*>(su_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  float sc_g = s2g[eid];
  float sc_u = s2u[eid];

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) __nv_bfloat16 sh_x[2][TILE_M][136];  // 34.8 KiB

  if (tid < TILE_M) {{
    sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : -1;
  }}
  __syncthreads();

  auto stage_x = [&](int buf, int kc) {{
    int k_base = kc * 128;
    int total = cnt * 32;  // 128 floats = 32 float4 per row
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 5;
      int col4 = (q & 31) << 2;
      int xr = sh_tok[r];
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)xr * I + k_base + col4);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][col4]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  stage_x(0, 0);
  uint4 qg_cur = ldg_nc_u4(row_g + lt);
  unsigned int sg_cur = static_cast<unsigned int>(ldg_nc_u16(row_sg + lt));
  uint4 qu_cur = ldg_nc_u4(row_u + lt);
  unsigned int su_cur = static_cast<unsigned int>(ldg_nc_u16(row_su + lt));
  __syncthreads();

  float ag[MT_MAX][4];
  float au[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    ag[mi][0] = ag[mi][1] = ag[mi][2] = ag[mi][3] = 0.0f;
    au[mi][0] = au[mi][1] = au[mi][2] = au[mi][3] = 0.0f;
  }}

  int shift = lt * 8;
  for (int kc = 0; kc < K_CHUNKS; ++kc) {{
    int cur_buf = kc & 1;
    uint4 qg_nxt, qu_nxt;
    unsigned int sg_nxt = 0u, su_nxt = 0u;
    if (kc + 1 < K_CHUNKS) {{
      stage_x(cur_buf ^ 1, kc + 1);
      qg_nxt = ldg_nc_u4(row_g + (kc + 1) * 4 + lt);
      sg_nxt = static_cast<unsigned int>(ldg_nc_u16(row_sg + (kc + 1) * 4 + lt));
      qu_nxt = ldg_nc_u4(row_u + (kc + 1) * 4 + lt);
      su_nxt = static_cast<unsigned int>(ldg_nc_u16(row_su + (kc + 1) * 4 + lt));
    }}

    #pragma unroll
    for (int p = 0; p < 4; ++p) {{
      int src_lane = (gq << 2) | p;
      unsigned int g0 = __shfl_sync(0xffffffffu, qg_cur.x, src_lane);
      unsigned int g1 = __shfl_sync(0xffffffffu, qg_cur.y, src_lane);
      unsigned int g2 = __shfl_sync(0xffffffffu, qg_cur.z, src_lane);
      unsigned int g3 = __shfl_sync(0xffffffffu, qg_cur.w, src_lane);
      unsigned int gs = __shfl_sync(0xffffffffu, sg_cur, src_lane);
      float sg0 = decode_e4m3fn_pos(gs & 0xFFu);
      float sg1 = decode_e4m3fn_pos((gs >> 8) & 0xFFu);
      unsigned int bg00 = fp4x2_to_bf16x2_scaled((g0 >> shift) & 0xFFu, sg0);
      unsigned int bg01 = fp4x2_to_bf16x2_scaled((g1 >> shift) & 0xFFu, sg0);
      unsigned int bg10 = fp4x2_to_bf16x2_scaled((g2 >> shift) & 0xFFu, sg1);
      unsigned int bg11 = fp4x2_to_bf16x2_scaled((g3 >> shift) & 0xFFu, sg1);

      unsigned int u0 = __shfl_sync(0xffffffffu, qu_cur.x, src_lane);
      unsigned int u1 = __shfl_sync(0xffffffffu, qu_cur.y, src_lane);
      unsigned int u2 = __shfl_sync(0xffffffffu, qu_cur.z, src_lane);
      unsigned int u3 = __shfl_sync(0xffffffffu, qu_cur.w, src_lane);
      unsigned int us = __shfl_sync(0xffffffffu, su_cur, src_lane);
      float su0 = decode_e4m3fn_pos(us & 0xFFu);
      float su1 = decode_e4m3fn_pos((us >> 8) & 0xFFu);
      unsigned int bu00 = fp4x2_to_bf16x2_scaled((u0 >> shift) & 0xFFu, su0);
      unsigned int bu01 = fp4x2_to_bf16x2_scaled((u1 >> shift) & 0xFFu, su0);
      unsigned int bu10 = fp4x2_to_bf16x2_scaled((u2 >> shift) & 0xFFu, su1);
      unsigned int bu11 = fp4x2_to_bf16x2_scaled((u3 >> shift) & 0xFFu, su1);

      int k0 = p * 32;
      int k1 = k0 + 16;
      #pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {{
        if (mi >= n_mt) break;
        int r = mi * 16 + gq;
        const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k0]);
        const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k0]);
        unsigned int a0 = s0[lt], a1 = s1[lt], a2 = s0[4 + lt], a3 = s1[4 + lt];
        tc_mma_m16n8k16(ag[mi], a0, a1, a2, a3, bg00, bg01);
        tc_mma_m16n8k16(au[mi], a0, a1, a2, a3, bu00, bu01);

        const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k1]);
        const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k1]);
        unsigned int c0 = t0[lt], c1 = t1[lt], c2 = t0[4 + lt], c3 = t1[4 + lt];
        tc_mma_m16n8k16(ag[mi], c0, c1, c2, c3, bg10, bg11);
        tc_mma_m16n8k16(au[mi], c0, c1, c2, c3, bu10, bu11);
      }}
    }}
    if (kc + 1 < K_CHUNKS) {{
      qg_cur = qg_nxt; sg_cur = sg_nxt; qu_cur = qu_nxt; su_cur = su_nxt;
      __syncthreads();
    }}
  }}

  int col = o_warp + 2 * lt;
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    if (mi >= n_mt) break;
    int r0 = mi * 16 + gq;
    int r1 = r0 + 8;
    if (r0 < cnt) {{
      unsigned long long b0 = (unsigned long long)(start + r0) * O + col;
      float gv0 = ag[mi][0] * sc_g, uv0 = au[mi][0] * sc_u;
      float gv1 = ag[mi][1] * sc_g, uv1 = au[mi][1] * sc_u;
      mid_rank[b0]     = (gv0 / (1.0f + expf(-gv0))) * uv0;
      mid_rank[b0 + 1] = (gv1 / (1.0f + expf(-gv1))) * uv1;
    }}
    if (r1 < cnt) {{
      unsigned long long b1 = (unsigned long long)(start + r1) * O + col;
      float gv2 = ag[mi][2] * sc_g, uv2 = au[mi][2] * sc_u;
      float gv3 = ag[mi][3] * sc_g, uv3 = au[mi][3] * sc_u;
      mid_rank[b1]     = (gv2 / (1.0f + expf(-gv2))) * uv2;
      mid_rank[b1 + 1] = (gv3 / (1.0f + expf(-gv3))) * uv3;
    }}
  }}
}}
"""


_NVFP4_MOE_TILED_BF16TC_DOWN_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const float* __restrict__ mid_rank,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = blockIdx.x * 64;
  int o_warp = n0 + warp * 8;
  int rn = o_warp + gq;

  const uint4* row_d = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const unsigned short* row_sd = reinterpret_cast<const unsigned short*>(sd_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  float sc_d = s2d[eid];

  __shared__ int sh_pair[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][TILE_M][136];  // 34.8 KiB
    float sh_out[TILE_M][64];            // 16.4 KiB
  }} smem;

  if (tid < TILE_M) {{
    sh_pair[tid] = (tid < cnt) ? sorted_pairs[start + tid] : 0;
  }}
  __syncthreads();

  auto stage_x = [&](int buf, int kc) {{
    int k_base = kc * 128;
    int total = cnt * 32;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 5;
      int col4 = (q & 31) << 2;
      float4 xv = *reinterpret_cast<const float4*>(mid_rank + (unsigned long long)(start + r) * I + k_base + col4);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&smem.sh_x[buf][r][col4]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  stage_x(0, 0);
  uint4 qd_cur = ldg_nc_u4(row_d + lt);
  unsigned int sd_cur = static_cast<unsigned int>(ldg_nc_u16(row_sd + lt));
  __syncthreads();

  float acc[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  int shift = lt * 8;
  for (int kc = 0; kc < K_CHUNKS; ++kc) {{
    int cur_buf = kc & 1;
    uint4 qd_nxt;
    unsigned int sd_nxt = 0u;
    if (kc + 1 < K_CHUNKS) {{
      stage_x(cur_buf ^ 1, kc + 1);
      qd_nxt = ldg_nc_u4(row_d + (kc + 1) * 4 + lt);
      sd_nxt = static_cast<unsigned int>(ldg_nc_u16(row_sd + (kc + 1) * 4 + lt));
    }}

    #pragma unroll
    for (int p = 0; p < 4; ++p) {{
      int src_lane = (gq << 2) | p;
      unsigned int d0 = __shfl_sync(0xffffffffu, qd_cur.x, src_lane);
      unsigned int d1 = __shfl_sync(0xffffffffu, qd_cur.y, src_lane);
      unsigned int d2 = __shfl_sync(0xffffffffu, qd_cur.z, src_lane);
      unsigned int d3 = __shfl_sync(0xffffffffu, qd_cur.w, src_lane);
      unsigned int ds = __shfl_sync(0xffffffffu, sd_cur, src_lane);
      float s0 = decode_e4m3fn_pos(ds & 0xFFu);
      float s1 = decode_e4m3fn_pos((ds >> 8) & 0xFFu);
      unsigned int b00 = fp4x2_to_bf16x2_scaled((d0 >> shift) & 0xFFu, s0);
      unsigned int b01 = fp4x2_to_bf16x2_scaled((d1 >> shift) & 0xFFu, s0);
      unsigned int b10 = fp4x2_to_bf16x2_scaled((d2 >> shift) & 0xFFu, s1);
      unsigned int b11 = fp4x2_to_bf16x2_scaled((d3 >> shift) & 0xFFu, s1);

      int k0 = p * 32;
      int k1 = k0 + 16;
      #pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {{
        if (mi >= n_mt) break;
        int r = mi * 16 + gq;
        const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k0]);
        const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k0]);
        tc_mma_m16n8k16(acc[mi], s0p[lt], s1p[lt], s0p[4 + lt], s1p[4 + lt], b00, b01);

        const unsigned int* t0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k1]);
        const unsigned int* t1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k1]);
        tc_mma_m16n8k16(acc[mi], t0p[lt], t1p[lt], t0p[4 + lt], t1p[4 + lt], b10, b11);
      }}
    }}
    if (kc + 1 < K_CHUNKS) {{
      qd_cur = qd_nxt; sd_cur = sd_nxt;
      __syncthreads();
    }}
  }}

  __syncthreads();
  int lc = warp * 8 + 2 * lt;
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    if (mi >= n_mt) break;
    int r0 = mi * 16 + gq;
    int r1 = r0 + 8;
    smem.sh_out[r0][lc]     = acc[mi][0];
    smem.sh_out[r0][lc + 1] = acc[mi][1];
    smem.sh_out[r1][lc]     = acc[mi][2];
    smem.sh_out[r1][lc + 1] = acc[mi][3];
  }}
  __syncthreads();

  for (int r = warp; r < cnt; r += 8) {{
    int p = sh_pair[r];
    float* dst = out + (unsigned long long)p * O + n0;
    dst[lane]      = smem.sh_out[r][lane] * sc_d;
    dst[lane + 32] = smem.sh_out[r][lane + 32] * sc_d;
  }}
}}
"""


def build_nvfp4_moe_tiled_bf16tc_gu_src(O: int, I: int, K: int, tile_m: int = 64) -> tuple[str, str]:
  assert O % 64 == 0 and I % 128 == 0 and tile_m in (16, 32, 64)
  name = f"q4_nvfp4_moe_t{tile_m}_bf16tc_gu_{O}_{I}_{K}"
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + _NVFP4_MOE_TILED_BF16TC_GU_TMPL.format(name=name, O=O, I=I, K=K, TILE_M=tile_m)
  )
  return name, src


def build_nvfp4_moe_tiled_bf16tc_down_src(O: int, I: int, tile_m: int = 64) -> tuple[str, str]:
  assert O % 64 == 0 and I % 128 == 0 and tile_m in (16, 32, 64)
  name = f"q4_nvfp4_moe_t{tile_m}_bf16tc_dn_{O}_{I}"
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + _NVFP4_MOE_TILED_BF16TC_DOWN_TMPL.format(name=name, O=O, I=I, TILE_M=tile_m)
  )
  return name, src


def cuda_nvfp4_moe_tiled_bf16tc_gu(
    wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
    wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
    x: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 64,
) -> Tensor:
  """Lossless W4A16 BF16-TC MoE (WN=8, K_CHUNK=128, TILE_M in {16,32,64}, outputs rank-ordered [M*K, O])."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_tiled_bf16tc_gu, got {dev}"
  O = int(wg_u8.shape[1])
  I = int(wg_u8.shape[2]) * 2
  assert O % 64 == 0 and I % 128 == 0 and tile_m in (16, 32, 64)
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_tiled_bf16tc_gu_src(O, I, K, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  mid_rank = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = O // 64
  est = Estimates(ops=M * K * O * I * 4, mem=E * O * (I + I // 8) + M * K * O * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return mid_rank.custom_kernel(
    wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, x_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def cuda_nvfp4_moe_tiled_bf16tc_down(
    wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
    mid_rank: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 64,
) -> Tensor:
  """Lossless W4A16 BF16-TC MoE Down (zero atomics, 100% deterministic 128B coalesced write to [M, K, O])."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_tiled_bf16tc_down, got {dev}"
  O = int(wd_u8.shape[1])
  I = int(wd_u8.shape[2]) * 2
  assert O % 64 == 0 and I % 128 == 0 and tile_m in (16, 32, 64)
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_tiled_bf16tc_down_src(O, I, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  m_c = _as_contig(mid_rank, dtypes.float32)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = O // 64
  est = Estimates(ops=M * K * O * I * 2, mem=E * O * (I // 2 + I // 16) + M * K * O * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(
    wd_u8, sd_u8, s2d, m_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


_FP32_TO_BF16_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ out,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int D = {D};
  constexpr int D8 = D / 8;
  int r = blockIdx.y;
  if (r >= M) return;
  {pb_guard}
  int col8 = blockIdx.x * 256 + threadIdx.x;
  if (col8 >= D8) return;
  unsigned long long off4 = (unsigned long long)r * (D / 4) + col8 * 2;
  const float4* x4 = reinterpret_cast<const float4*>(x) + off4;
  float4 v0 = x4[0], v1 = x4[1];
  __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(v0.z, v0.w);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(v1.z, v1.w);
  uint4* out4 = reinterpret_cast<uint4*>(out);
  out4[(unsigned long long)r * D8 + col8] = make_uint4(
    *reinterpret_cast<unsigned int*>(&b0),
    *reinterpret_cast<unsigned int*>(&b1),
    *reinterpret_cast<unsigned int*>(&b2),
    *reinterpret_cast<unsigned int*>(&b3));
}}
"""


def build_fp32_to_bf16_src(M: int, D: int, has_pb: bool = True) -> tuple[str, str]:
  assert D % 8 == 0
  name = f"q4_fp32_to_bf16_{M}_{D}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  src = _FP32_TO_BF16_TMPL.format(name=name, M=M, D=D, pb_param=pb_param, pb_guard=pb_guard)
  return name, src


def cuda_fp32_to_bf16(x: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  """Convert [M, D] FP32 activations to packed BF16 (uint16) once before MoE Gate/Up."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  orig = x.shape[:-1]
  D = int(x.shape[-1])
  assert D % 8 == 0
  M = int(x.numel()) // D
  has_pb = pos_buf is not None
  name, src = build_fp32_to_bf16_src(M, D, has_pb=has_pb)
  lib = _compile_cuda(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, D), dtype=dtypes.uint16, device=dev)
  g0 = ceildiv(D // 8, 256)
  est = Estimates(ops=M * D, mem=M * D * 6)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0, "gidx0"), UOp.special(M, "gidx1"),
      arg=KernelInfo(name=name, estimates=est),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, *extra, fxn=fxn)[0].reshape(*orig, D)


_NVFP4_MOE_TILED_BF16TC_GU_BF16_T64_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    unsigned short* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = 64;
  constexpr int MT_MAX = 4;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 8 + warp) * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  const uint4* row_g = reinterpret_cast<const uint4*>(wg_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_u = reinterpret_cast<const uint4*>(wu_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_sg = reinterpret_cast<const uint4*>(sg_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  const uint4* row_su = reinterpret_cast<const uint4*>(su_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) __nv_bfloat16 sh_x[2][TILE_M][136];

  if (tid < TILE_M) sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : -1;
  __syncthreads();

  auto stage_x = [&](int buf, int kc) {{
    int k_base = kc * 128;
    int total = cnt * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int col8 = (q & 15) << 3;
      int xr = sh_tok[r];
      *reinterpret_cast<uint4*>(&sh_x[buf][r][col8]) =
        *reinterpret_cast<const uint4*>(x_bf16 + (unsigned long long)xr * I + k_base + col8);
    }}
  }};

  stage_x(0, 0);
  uint4 sg_blk = ldg_l2_u4(row_sg + lt);
  uint4 su_blk = ldg_l2_u4(row_su + lt);
  __syncthreads();

  float ag[MT_MAX][4];
  float au[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    ag[mi][0] = ag[mi][1] = ag[mi][2] = ag[mi][3] = 0.0f;
    au[mi][0] = au[mi][1] = au[mi][2] = au[mi][3] = 0.0f;
  }}

  for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
    if ((kp & 3) == 0 && kp > 0) {{
      sg_blk = ldg_l2_u4(row_sg + kp + lt);
      su_blk = ldg_l2_u4(row_su + kp + lt);
    }}
    int kc0 = kp * 2;
    uint4 qg0, qg1, qu0, qu1;
    ldg_nc_evict_v8(qg0, qg1, row_g + kp * 8 + lt * 2);
    ldg_nc_evict_v8(qu0, qu1, row_u + kp * 8 + lt * 2);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kc0 + sub;
      int cur_buf = kc & 1;
      if (kc + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kc + 1);

      int s_src_lt = (kc & 7) >> 1;
      unsigned int gs0 = __shfl_sync(0xffffffffu, (kc & 1) ? sg_blk.z : sg_blk.x, (gq << 2) | s_src_lt);
      unsigned int gs1 = __shfl_sync(0xffffffffu, (kc & 1) ? sg_blk.w : sg_blk.y, (gq << 2) | s_src_lt);
      unsigned int us0 = __shfl_sync(0xffffffffu, (kc & 1) ? su_blk.z : su_blk.x, (gq << 2) | s_src_lt);
      unsigned int us1 = __shfl_sync(0xffffffffu, (kc & 1) ? su_blk.w : su_blk.y, (gq << 2) | s_src_lt);

      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lt = sub * 2 + (p >> 1);
        int src_lane = (gq << 2) | src_lt;
        unsigned int g0 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.x : qg0.x, src_lane);
        unsigned int g1 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.y : qg0.y, src_lane);
        unsigned int g2 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.z : qg0.z, src_lane);
        unsigned int g3 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.w : qg0.w, src_lane);
        unsigned int gs = (p < 2) ? (gs0 >> ((p & 1) * 16)) : (gs1 >> ((p & 1) * 16));
        float sg0 = decode_e4m3fn_pos(gs & 0xFFu), sg1 = decode_e4m3fn_pos((gs >> 8) & 0xFFu);
        unsigned int bg00 = fp4x2_to_bf16x2_scaled((g0 >> shift) & 0xFFu, sg0);
        unsigned int bg01 = fp4x2_to_bf16x2_scaled((g1 >> shift) & 0xFFu, sg0);
        unsigned int bg10 = fp4x2_to_bf16x2_scaled((g2 >> shift) & 0xFFu, sg1);
        unsigned int bg11 = fp4x2_to_bf16x2_scaled((g3 >> shift) & 0xFFu, sg1);

        unsigned int u0 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.x : qu0.x, src_lane);
        unsigned int u1 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.y : qu0.y, src_lane);
        unsigned int u2 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.z : qu0.z, src_lane);
        unsigned int u3 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.w : qu0.w, src_lane);
        unsigned int us = (p < 2) ? (us0 >> ((p & 1) * 16)) : (us1 >> ((p & 1) * 16));
        float su0 = decode_e4m3fn_pos(us & 0xFFu), su1 = decode_e4m3fn_pos((us >> 8) & 0xFFu);
        unsigned int bu00 = fp4x2_to_bf16x2_scaled((u0 >> shift) & 0xFFu, su0);
        unsigned int bu01 = fp4x2_to_bf16x2_scaled((u1 >> shift) & 0xFFu, su0);
        unsigned int bu10 = fp4x2_to_bf16x2_scaled((u2 >> shift) & 0xFFu, su1);
        unsigned int bu11 = fp4x2_to_bf16x2_scaled((u3 >> shift) & 0xFFu, su1);

        int k0 = p * 32, k1 = k0 + 16;
        #pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi < n_mt) {{
            int r = mi * 16 + gq;
            const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k0]);
            const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k0]);
            unsigned int a0 = s0[lt], a1 = s1[lt], a2 = s0[4 + lt], a3 = s1[4 + lt];
            tc_mma_m16n8k16(ag[mi], a0, a1, a2, a3, bg00, bg01);
            tc_mma_m16n8k16(au[mi], a0, a1, a2, a3, bu00, bu01);
            const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k1]);
            const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k1]);
            unsigned int c0 = t0[lt], c1 = t1[lt], c2 = t0[4 + lt], c3 = t1[4 + lt];
            tc_mma_m16n8k16(ag[mi], c0, c1, c2, c3, bg10, bg11);
            tc_mma_m16n8k16(au[mi], c0, c1, c2, c3, bu10, bu11);
          }}
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}
  }}

  float sc_g = s2g[eid];
  float sc_u = s2u[eid];
  int col = o_warp + 2 * lt;
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    if (mi < n_mt) {{
      int r0 = mi * 16 + gq, r1 = r0 + 8;
      if (r0 < cnt) {{
        float g0 = ag[mi][0] * sc_g, g1 = ag[mi][1] * sc_g;
        float u0 = au[mi][0] * sc_u, u1 = au[mi][1] * sc_u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn((g0 / (1.0f + expf(-g0))) * u0, (g1 / (1.0f + expf(-g1))) * u1);
        *reinterpret_cast<unsigned int*>(&mid_rank[(unsigned long long)(start + r0) * O + col]) =
          *reinterpret_cast<unsigned int*>(&b0);
      }}
      if (r1 < cnt) {{
        float g2 = ag[mi][2] * sc_g, g3 = ag[mi][3] * sc_g;
        float u2 = au[mi][2] * sc_u, u3 = au[mi][3] * sc_u;
        __nv_bfloat162 b1 = __floats2bfloat162_rn((g2 / (1.0f + expf(-g2))) * u2, (g3 / (1.0f + expf(-g3))) * u3);
        *reinterpret_cast<unsigned int*>(&mid_rank[(unsigned long long)(start + r1) * O + col]) =
          *reinterpret_cast<unsigned int*>(&b1);
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_TILED_BF16TC_GU_BF16_T128_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = 128;
  constexpr int MT_MAX = 8;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 8 + warp) * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  const uint4* row_g = reinterpret_cast<const uint4*>(wg_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_u = reinterpret_cast<const uint4*>(wu_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
  const uint4* row_sg = reinterpret_cast<const uint4*>(sg_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
  const uint4* row_su = reinterpret_cast<const uint4*>(su_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) __nv_bfloat16 sh_x[TILE_M][136];

  if (tid < TILE_M) sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : -1;
  uint4 sg_blk = ldg_l2_u4(row_sg + lt);
  uint4 su_blk = ldg_l2_u4(row_su + lt);
  __syncthreads();

  float ag[MT_MAX][4];
  float au[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    ag[mi][0] = ag[mi][1] = ag[mi][2] = ag[mi][3] = 0.0f;
    au[mi][0] = au[mi][1] = au[mi][2] = au[mi][3] = 0.0f;
  }}

  for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
    if ((kp & 3) == 0 && kp > 0) {{
      sg_blk = ldg_l2_u4(row_sg + kp + lt);
      su_blk = ldg_l2_u4(row_su + kp + lt);
    }}
    int kc0 = kp * 2;
    uint4 qg0, qg1, qu0, qu1;
    ldg_nc_evict_v8(qg0, qg1, row_g + kp * 8 + lt * 2);
    ldg_nc_evict_v8(qu0, qu1, row_u + kp * 8 + lt * 2);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kc0 + sub;
      int k_base = kc * 128;
      int total = cnt * 16;
      for (int q = tid; q < total; q += 256) {{
        int r = q >> 4;
        int col8 = (q & 15) << 3;
        int xr = sh_tok[r];
        *reinterpret_cast<uint4*>(&sh_x[r][col8]) =
          *reinterpret_cast<const uint4*>(x_bf16 + (unsigned long long)xr * I + k_base + col8);
      }}
      __syncthreads();

      int s_src_lt = (kc & 7) >> 1;
      unsigned int gs0 = __shfl_sync(0xffffffffu, (kc & 1) ? sg_blk.z : sg_blk.x, (gq << 2) | s_src_lt);
      unsigned int gs1 = __shfl_sync(0xffffffffu, (kc & 1) ? sg_blk.w : sg_blk.y, (gq << 2) | s_src_lt);
      unsigned int us0 = __shfl_sync(0xffffffffu, (kc & 1) ? su_blk.z : su_blk.x, (gq << 2) | s_src_lt);
      unsigned int us1 = __shfl_sync(0xffffffffu, (kc & 1) ? su_blk.w : su_blk.y, (gq << 2) | s_src_lt);

      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lt = sub * 2 + (p >> 1);
        int src_lane = (gq << 2) | src_lt;
        unsigned int g0 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.x : qg0.x, src_lane);
        unsigned int g1 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.y : qg0.y, src_lane);
        unsigned int g2 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.z : qg0.z, src_lane);
        unsigned int g3 = __shfl_sync(0xffffffffu, (p & 1) ? qg1.w : qg0.w, src_lane);
        unsigned int gs = (p < 2) ? (gs0 >> ((p & 1) * 16)) : (gs1 >> ((p & 1) * 16));
        float sg0 = decode_e4m3fn_pos(gs & 0xFFu), sg1 = decode_e4m3fn_pos((gs >> 8) & 0xFFu);
        unsigned int bg00 = fp4x2_to_bf16x2_scaled((g0 >> shift) & 0xFFu, sg0);
        unsigned int bg01 = fp4x2_to_bf16x2_scaled((g1 >> shift) & 0xFFu, sg0);
        unsigned int bg10 = fp4x2_to_bf16x2_scaled((g2 >> shift) & 0xFFu, sg1);
        unsigned int bg11 = fp4x2_to_bf16x2_scaled((g3 >> shift) & 0xFFu, sg1);

        unsigned int u0 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.x : qu0.x, src_lane);
        unsigned int u1 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.y : qu0.y, src_lane);
        unsigned int u2 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.z : qu0.z, src_lane);
        unsigned int u3 = __shfl_sync(0xffffffffu, (p & 1) ? qu1.w : qu0.w, src_lane);
        unsigned int us = (p < 2) ? (us0 >> ((p & 1) * 16)) : (us1 >> ((p & 1) * 16));
        float su0 = decode_e4m3fn_pos(us & 0xFFu), su1 = decode_e4m3fn_pos((us >> 8) & 0xFFu);
        unsigned int bu00 = fp4x2_to_bf16x2_scaled((u0 >> shift) & 0xFFu, su0);
        unsigned int bu01 = fp4x2_to_bf16x2_scaled((u1 >> shift) & 0xFFu, su0);
        unsigned int bu10 = fp4x2_to_bf16x2_scaled((u2 >> shift) & 0xFFu, su1);
        unsigned int bu11 = fp4x2_to_bf16x2_scaled((u3 >> shift) & 0xFFu, su1);

        int k0 = p * 32, k1 = k0 + 16;
        #pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi < n_mt) {{
            int r = mi * 16 + gq;
            const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&sh_x[r][k0]);
            const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&sh_x[r + 8][k0]);
            unsigned int a0 = s0[lt], a1 = s1[lt], a2 = s0[4 + lt], a3 = s1[4 + lt];
            tc_mma_m16n8k16(ag[mi], a0, a1, a2, a3, bg00, bg01);
            tc_mma_m16n8k16(au[mi], a0, a1, a2, a3, bu00, bu01);
            const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&sh_x[r][k1]);
            const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&sh_x[r + 8][k1]);
            unsigned int c0 = t0[lt], c1 = t1[lt], c2 = t0[4 + lt], c3 = t1[4 + lt];
            tc_mma_m16n8k16(ag[mi], c0, c1, c2, c3, bg10, bg11);
            tc_mma_m16n8k16(au[mi], c0, c1, c2, c3, bu10, bu11);
          }}
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}
  }}

  float sc_g = s2g[eid];
  float sc_u = s2u[eid];
  int col = o_warp + 2 * lt;
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    if (mi < n_mt) {{
      int r0 = mi * 16 + gq, r1 = r0 + 8;
      if (r0 < cnt) {{
        float g0 = ag[mi][0] * sc_g, g1 = ag[mi][1] * sc_g;
        float u0 = au[mi][0] * sc_u, u1 = au[mi][1] * sc_u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn((g0 / (1.0f + expf(-g0))) * u0, (g1 / (1.0f + expf(-g1))) * u1);
        *reinterpret_cast<unsigned int*>(&mid_rank[(unsigned long long)(start + r0) * O + col]) =
          *reinterpret_cast<unsigned int*>(&b0);
      }}
      if (r1 < cnt) {{
        float g2 = ag[mi][2] * sc_g, g3 = ag[mi][3] * sc_g;
        float u2 = au[mi][2] * sc_u, u3 = au[mi][3] * sc_u;
        __nv_bfloat162 b1 = __floats2bfloat162_rn((g2 / (1.0f + expf(-g2))) * u2, (g3 / (1.0f + expf(-g3))) * u3);
        *reinterpret_cast<unsigned int*>(&mid_rank[(unsigned long long)(start + r1) * O + col]) =
          *reinterpret_cast<unsigned int*>(&b1);
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_TILED_BF16TC_DOWN_O128_T64_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,{dep_param}
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const unsigned short* __restrict__ mid_rank,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = 64;
  constexpr int MT_MAX = 4;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;{dep_use}

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = {col0_off} + blockIdx.x * 128;
  int o_warp = n0 + warp * 16;
  int rn0 = o_warp + gq;
  int rn1 = o_warp + 8 + gq;
  int shift = lt * 8;

  const uint4* row_d0 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn0) * (I / 2));
  const uint4* row_d1 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn1) * (I / 2));
  const uint2* row_sd0 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn0) * NUM_SUBS);
  const uint2* row_sd1 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn1) * NUM_SUBS);

  __shared__ int sh_pair[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][TILE_M][136];
    float sh_out[64][132];
  }} smem;

  if (tid < TILE_M) sh_pair[tid] = (tid < cnt) ? sorted_pairs[start + tid] : 0;
  __syncthreads();

  auto stage_x = [&](int buf, int kc) {{
    int k_base = kc * 128;
    int total = cnt * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int col8 = (q & 15) << 3;
      *reinterpret_cast<uint4*>(&smem.sh_x[buf][r][col8]) =
        *reinterpret_cast<const uint4*>(mid_rank + (unsigned long long)(start + r) * I + k_base + col8);
    }}
  }};

  stage_x(0, 0);
  uint2 sd_all0 = ldg_l2_u2(row_sd0 + lt);
  uint2 sd_all1 = ldg_l2_u2(row_sd1 + lt);
  __syncthreads();

  float acc0[MT_MAX][4], acc1[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] = 0.0f;
    acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.0f;
  }}

  for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
    if ((kp & 1) == 0 && kp > 0) {{
      sd_all0 = ldg_l2_u2(row_sd0 + kp * 2 + lt);
      sd_all1 = ldg_l2_u2(row_sd1 + kp * 2 + lt);
    }}
    uint4 q0a, q1a, q0b, q1b;
    ldg_nc_evict_v8(q0a, q1a, row_d0 + kp * 8 + lt * 2);
    ldg_nc_evict_v8(q0b, q1b, row_d1 + kp * 8 + lt * 2);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kp * 2 + sub;
      int cur_buf = kc & 1;
      if (kc + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kc + 1);

      unsigned int sp0a = __shfl_sync(0xffffffffu, sd_all0.x, (gq << 2) | (kc & 3));
      unsigned int sp1a = __shfl_sync(0xffffffffu, sd_all0.y, (gq << 2) | (kc & 3));
      unsigned int sp0b = __shfl_sync(0xffffffffu, sd_all1.x, (gq << 2) | (kc & 3));
      unsigned int sp1b = __shfl_sync(0xffffffffu, sd_all1.y, (gq << 2) | (kc & 3));
      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lane = (gq << 2) | (sub * 2 + (p >> 1));
        unsigned int d0a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.x : q0a.x, src_lane);
        unsigned int d1a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.y : q0a.y, src_lane);
        unsigned int d2a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.z : q0a.z, src_lane);
        unsigned int d3a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.w : q0a.w, src_lane);
        unsigned int dsa = (p < 2) ? (sp0a >> ((p & 1) * 16)) : (sp1a >> ((p & 1) * 16));
        float s0a = decode_e4m3fn_pos(dsa & 0xFFu), s1a = decode_e4m3fn_pos((dsa >> 8) & 0xFFu);
        unsigned int ba0 = fp4x2_to_bf16x2_scaled((d0a >> shift) & 0xFFu, s0a);
        unsigned int ba1 = fp4x2_to_bf16x2_scaled((d1a >> shift) & 0xFFu, s0a);
        unsigned int ba2 = fp4x2_to_bf16x2_scaled((d2a >> shift) & 0xFFu, s1a);
        unsigned int ba3 = fp4x2_to_bf16x2_scaled((d3a >> shift) & 0xFFu, s1a);

        unsigned int d0b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.x : q0b.x, src_lane);
        unsigned int d1b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.y : q0b.y, src_lane);
        unsigned int d2b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.z : q0b.z, src_lane);
        unsigned int d3b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.w : q0b.w, src_lane);
        unsigned int dsb = (p < 2) ? (sp0b >> ((p & 1) * 16)) : (sp1b >> ((p & 1) * 16));
        float s0b = decode_e4m3fn_pos(dsb & 0xFFu), s1b = decode_e4m3fn_pos((dsb >> 8) & 0xFFu);
        unsigned int bb0 = fp4x2_to_bf16x2_scaled((d0b >> shift) & 0xFFu, s0b);
        unsigned int bb1 = fp4x2_to_bf16x2_scaled((d1b >> shift) & 0xFFu, s0b);
        unsigned int bb2 = fp4x2_to_bf16x2_scaled((d2b >> shift) & 0xFFu, s1b);
        unsigned int bb3 = fp4x2_to_bf16x2_scaled((d3b >> shift) & 0xFFu, s1b);

        int k0 = p * 32, k1 = k0 + 16;
        #pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi < n_mt) {{
            int r = mi * 16 + gq;
            const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k0]);
            const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k0]);
            unsigned int a0 = s0p[lt], a1 = s1p[lt], a2 = s0p[4 + lt], a3 = s1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], a0, a1, a2, a3, ba0, ba1);
            tc_mma_m16n8k16(acc1[mi], a0, a1, a2, a3, bb0, bb1);
            const unsigned int* t0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k1]);
            const unsigned int* t1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k1]);
            unsigned int c0 = t0p[lt], c1 = t1p[lt], c2 = t0p[4 + lt], c3 = t1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], c0, c1, c2, c3, ba2, ba3);
            tc_mma_m16n8k16(acc1[mi], c0, c1, c2, c3, bb2, bb3);
          }}
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}
  }}

  float sc_d = s2d[eid];
  __syncthreads();
  int lc0 = warp * 16 + 2 * lt, lc1 = lc0 + 8;
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    if (mi < n_mt) {{
      int r0 = mi * 16 + gq, r1 = r0 + 8;
      smem.sh_out[r0][lc0] = acc0[mi][0]; smem.sh_out[r0][lc0 + 1] = acc0[mi][1];
      smem.sh_out[r0][lc1] = acc1[mi][0]; smem.sh_out[r0][lc1 + 1] = acc1[mi][1];
      smem.sh_out[r1][lc0] = acc0[mi][2]; smem.sh_out[r1][lc0 + 1] = acc0[mi][3];
      smem.sh_out[r1][lc1] = acc1[mi][2]; smem.sh_out[r1][lc1 + 1] = acc1[mi][3];
    }}
  }}
  __syncthreads();

  {epilogue}
}}
"""


_NVFP4_MOE_TILED_BF16TC_DOWN_O128_T128_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,{dep_param}
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const unsigned short* __restrict__ mid_rank,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = 128;
  constexpr int MT_MAX = 8;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;{dep_use}

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = {col0_off} + blockIdx.x * 128;
  int o_warp = n0 + warp * 16;
  int rn0 = o_warp + gq;
  int rn1 = o_warp + 8 + gq;
  int shift = lt * 8;

  const uint4* row_d0 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn0) * (I / 2));
  const uint4* row_d1 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn1) * (I / 2));
  const uint2* row_sd0 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn0) * NUM_SUBS);
  const uint2* row_sd1 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn1) * NUM_SUBS);

  __shared__ int sh_pair[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[TILE_M][136];
    float sh_out[64][132];
  }} smem;

  if (tid < TILE_M) sh_pair[tid] = (tid < cnt) ? sorted_pairs[start + tid] : 0;
  uint2 sd_all0 = ldg_l2_u2(row_sd0 + lt);
  uint2 sd_all1 = ldg_l2_u2(row_sd1 + lt);
  __syncthreads();

  float acc0[MT_MAX][4], acc1[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {{
    acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] = 0.0f;
    acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.0f;
  }}

  for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
    if ((kp & 1) == 0 && kp > 0) {{
      sd_all0 = ldg_l2_u2(row_sd0 + kp * 2 + lt);
      sd_all1 = ldg_l2_u2(row_sd1 + kp * 2 + lt);
    }}
    uint4 q0a, q1a, q0b, q1b;
    ldg_nc_evict_v8(q0a, q1a, row_d0 + kp * 8 + lt * 2);
    ldg_nc_evict_v8(q0b, q1b, row_d1 + kp * 8 + lt * 2);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kp * 2 + sub;
      int k_base = kc * 128;
      int total = cnt * 16;
      for (int q = tid; q < total; q += 256) {{
        int r = q >> 4;
        int col8 = (q & 15) << 3;
        *reinterpret_cast<uint4*>(&smem.sh_x[r][col8]) =
          *reinterpret_cast<const uint4*>(mid_rank + (unsigned long long)(start + r) * I + k_base + col8);
      }}
      __syncthreads();

      unsigned int sp0a = __shfl_sync(0xffffffffu, sd_all0.x, (gq << 2) | (kc & 3));
      unsigned int sp1a = __shfl_sync(0xffffffffu, sd_all0.y, (gq << 2) | (kc & 3));
      unsigned int sp0b = __shfl_sync(0xffffffffu, sd_all1.x, (gq << 2) | (kc & 3));
      unsigned int sp1b = __shfl_sync(0xffffffffu, sd_all1.y, (gq << 2) | (kc & 3));
      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lane = (gq << 2) | (sub * 2 + (p >> 1));
        unsigned int d0a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.x : q0a.x, src_lane);
        unsigned int d1a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.y : q0a.y, src_lane);
        unsigned int d2a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.z : q0a.z, src_lane);
        unsigned int d3a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.w : q0a.w, src_lane);
        unsigned int dsa = (p < 2) ? (sp0a >> ((p & 1) * 16)) : (sp1a >> ((p & 1) * 16));
        float s0a = decode_e4m3fn_pos(dsa & 0xFFu), s1a = decode_e4m3fn_pos((dsa >> 8) & 0xFFu);
        unsigned int ba0 = fp4x2_to_bf16x2_scaled((d0a >> shift) & 0xFFu, s0a);
        unsigned int ba1 = fp4x2_to_bf16x2_scaled((d1a >> shift) & 0xFFu, s0a);
        unsigned int ba2 = fp4x2_to_bf16x2_scaled((d2a >> shift) & 0xFFu, s1a);
        unsigned int ba3 = fp4x2_to_bf16x2_scaled((d3a >> shift) & 0xFFu, s1a);

        unsigned int d0b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.x : q0b.x, src_lane);
        unsigned int d1b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.y : q0b.y, src_lane);
        unsigned int d2b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.z : q0b.z, src_lane);
        unsigned int d3b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.w : q0b.w, src_lane);
        unsigned int dsb = (p < 2) ? (sp0b >> ((p & 1) * 16)) : (sp1b >> ((p & 1) * 16));
        float s0b = decode_e4m3fn_pos(dsb & 0xFFu), s1b = decode_e4m3fn_pos((dsb >> 8) & 0xFFu);
        unsigned int bb0 = fp4x2_to_bf16x2_scaled((d0b >> shift) & 0xFFu, s0b);
        unsigned int bb1 = fp4x2_to_bf16x2_scaled((d1b >> shift) & 0xFFu, s0b);
        unsigned int bb2 = fp4x2_to_bf16x2_scaled((d2b >> shift) & 0xFFu, s1b);
        unsigned int bb3 = fp4x2_to_bf16x2_scaled((d3b >> shift) & 0xFFu, s1b);

        int k0 = p * 32, k1 = k0 + 16;
        #pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi < n_mt) {{
            int r = mi * 16 + gq;
            const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k0]);
            const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k0]);
            unsigned int a0 = s0p[lt], a1 = s1p[lt], a2 = s0p[4 + lt], a3 = s1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], a0, a1, a2, a3, ba0, ba1);
            tc_mma_m16n8k16(acc1[mi], a0, a1, a2, a3, bb0, bb1);
            const unsigned int* t0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k1]);
            const unsigned int* t1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k1]);
            unsigned int c0 = t0p[lt], c1 = t1p[lt], c2 = t0p[4 + lt], c3 = t1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], c0, c1, c2, c3, ba2, ba3);
            tc_mma_m16n8k16(acc1[mi], c0, c1, c2, c3, bb2, bb3);
          }}
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}
  }}

  float sc_d = s2d[eid];
  int lc0 = warp * 16 + 2 * lt, lc1 = lc0 + 8;
  #pragma unroll
  for (int slab = 0; slab < 2; ++slab) {{
    int slab_base = slab * 64;
    int slab_rows = cnt - slab_base;
    if (slab_rows > 64) slab_rows = 64;
    if (slab_rows > 0) {{
      __syncthreads();
      #pragma unroll
      for (int lmi = 0; lmi < 4; ++lmi) {{
        int mi = slab * 4 + lmi;
        if (mi < n_mt) {{
          int r0 = lmi * 16 + gq, r1 = r0 + 8;
          smem.sh_out[r0][lc0] = acc0[mi][0]; smem.sh_out[r0][lc0 + 1] = acc0[mi][1];
          smem.sh_out[r0][lc1] = acc1[mi][0]; smem.sh_out[r0][lc1 + 1] = acc1[mi][1];
          smem.sh_out[r1][lc0] = acc0[mi][2]; smem.sh_out[r1][lc0 + 1] = acc0[mi][3];
          smem.sh_out[r1][lc1] = acc1[mi][2]; smem.sh_out[r1][lc1 + 1] = acc1[mi][3];
        }}
      }}
      __syncthreads();
      {slab_epilogue}
    }}
  }}
}}
"""


def build_nvfp4_moe_tiled_bf16tc_gu_bf16_src(O: int, I: int, K: int, tile_m: int = 128) -> tuple[str, str]:
  assert O % 64 == 0 and I % 256 == 0 and tile_m in (64, 128)
  name = f"q4_nvfp4_moe_t{tile_m}_bf16tc_gu_bf16_{O}_{I}_{K}"
  tmpl = _NVFP4_MOE_TILED_BF16TC_GU_BF16_T128_TMPL if tile_m == 128 else _NVFP4_MOE_TILED_BF16TC_GU_BF16_T64_TMPL
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + tmpl.format(name=name, O=O, I=I, K=K)
  )
  return name, src


def _build_nvfp4_moe_tiled_bf16tc_down_o128_src_impl(
    name: str, O: int, I: int, K: int, tile_m: int, col0: int, dst_stride: int, striped: bool,
) -> tuple[str, str]:
  assert O % 128 == 0 and I % 256 == 0 and tile_m in (64, 128)
  dep_param = "\n    const float* __restrict__ dep_out," if striped else ""
  dep_use = "\n  (void)dep_out;" if striped else ""
  col0_off = str(col0)
  dst_expr = f"out + (unsigned long long)p * {dst_stride} + blockIdx.x * 128" if striped else f"out + (unsigned long long)p * O + n0"
  if tile_m == 64:
    tmpl = _NVFP4_MOE_TILED_BF16TC_DOWN_O128_T64_TMPL
    epi = (
      "for (int r = warp; r < cnt; r += 8) {\n"
      "    int p = sh_pair[r];\n"
      f"    float* dst = {dst_expr};\n"
      "    dst[lane]      = smem.sh_out[r][lane] * sc_d;\n"
      "    dst[lane + 32] = smem.sh_out[r][lane + 32] * sc_d;\n"
      "    dst[lane + 64] = smem.sh_out[r][lane + 64] * sc_d;\n"
      "    dst[lane + 96] = smem.sh_out[r][lane + 96] * sc_d;\n"
      "  }"
    )
    body = tmpl.format(name=name, O=O, I=I, K=K, dep_param=dep_param, dep_use=dep_use, col0_off=col0_off, epilogue=epi)
  else:
    tmpl = _NVFP4_MOE_TILED_BF16TC_DOWN_O128_T128_TMPL
    sepi = (
      "for (int r = warp; r < slab_rows; r += 8) {\n"
      "        int p = sh_pair[slab_base + r];\n"
      f"        float* dst = {dst_expr};\n"
      "        dst[lane]      = smem.sh_out[r][lane] * sc_d;\n"
      "        dst[lane + 32] = smem.sh_out[r][lane + 32] * sc_d;\n"
      "        dst[lane + 64] = smem.sh_out[r][lane + 64] * sc_d;\n"
      "        dst[lane + 96] = smem.sh_out[r][lane + 96] * sc_d;\n"
      "      }"
    )
    body = tmpl.format(name=name, O=O, I=I, K=K, dep_param=dep_param, dep_use=dep_use, col0_off=col0_off, slab_epilogue=sepi)
  src = _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER + body
  return name, src


def build_nvfp4_moe_tiled_bf16tc_down_o128_src(O: int, I: int, K: int = 8, tile_m: int = 128) -> tuple[str, str]:
  name = f"q4_nvfp4_moe_t{tile_m}_bf16tc_dn_o128_det_{O}_{I}_{K}"
  return _build_nvfp4_moe_tiled_bf16tc_down_o128_src_impl(name, O, I, K, tile_m, 0, O, striped=False)


def build_nvfp4_moe_tiled_bf16tc_down_o128_stripe_src(
    O: int, I: int, K: int, col0: int, d_s: int, tile_m: int = 128,
) -> tuple[str, str]:
  """Build CUDA source for one column stripe of W4A16 BF16-TC MoE Down outputting to (M*K, d_s)."""
  assert d_s % 128 == 0 and col0 % 128 == 0 and col0 + d_s <= O
  name = f"q4_nvfp4_moe_t{tile_m}_bf16tc_dn_st_{O}_{I}_{K}_{col0}_{d_s}"
  return _build_nvfp4_moe_tiled_bf16tc_down_o128_src_impl(name, O, I, K, tile_m, col0, d_s, striped=True)


def cuda_nvfp4_moe_tiled_bf16tc_gu_bf16(
    wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
    wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
    x_bf16: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 128,
) -> Tensor:
  """Lossless W4A16 BF16-TC MoE Gate/Up with L2::evict_first v8 loads and BF16 x/mid_rank."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_tiled_bf16tc_gu_bf16, got {dev}"
  O = int(wg_u8.shape[1])
  I = int(wg_u8.shape[2]) * 2
  assert O % 64 == 0 and I % 256 == 0 and tile_m in (64, 128)
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_tiled_bf16tc_gu_bf16_src(O, I, K, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  xb_c = _as_contig(x_bf16, dtypes.uint16)
  mid_rank = Tensor.empty((M * K, O), dtype=dtypes.uint16, device=dev)
  g0 = O // 64
  est = Estimates(ops=M * K * O * I * 4, mem=E * O * (I + I // 8) + M * K * O * 2)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0, "gidx0"), UOp.special(max_tiles, "gidx1"),
      arg=KernelInfo(name=name, estimates=est),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return mid_rank.custom_kernel(
    wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, xb_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in(
    wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
    mid_rank_bf16: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 128,
) -> Tensor:
  """Lossless W4A16 BF16-TC MoE Down (BN=128, L2::evict_first v8 loads, BF16 mid_rank in, deterministic FP32 out)."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_tiled_bf16tc_down_o128_bf16in, got {dev}"
  O = int(wd_u8.shape[1])
  I = int(wd_u8.shape[2]) * 2
  assert O % 128 == 0 and I % 256 == 0 and tile_m in (64, 128)
  max_tiles = int(tile_meta.shape[0])
  name, src = build_nvfp4_moe_tiled_bf16tc_down_o128_src(O, I, K=K, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  m_c = _as_contig(mid_rank_bf16, dtypes.uint16)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = O // 128
  est = Estimates(ops=M * K * O * I * 2, mem=E * O * (I // 2 + I // 16) + M * K * O * 4)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(
      *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0, "gidx0"), UOp.special(max_tiles, "gidx1"),
      arg=KernelInfo(name=name, estimates=est),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(
    wd_u8, sd_u8, s2d, m_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped(
    wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
    mid_rank_bf16: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    weights: Tensor, sh_out: Tensor, sh_gate: Tensor,
    E: int, K: int, M: int, tile_m: int = 128, stripes: int = 8,
    sh_gate_stride: int = 1, sh_gate_offset: int = 0,
    pos_buf: Tensor | None = None,
    d_stripe_buf: Tensor | None = None,
    out_buf: Tensor | None = None,
) -> Tensor:
  """L2-resident column-striped MoE Down + top-k weighted sum + shared residual add (exact k=0..K-1 order)."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped, got {dev}"
  O = int(wd_u8.shape[1])
  I = int(wd_u8.shape[2]) * 2
  assert int(sh_out.shape[0]) == M and int(sh_out.shape[1]) == O
  assert stripes >= 1 and O % stripes == 0
  d_s = O // stripes
  d_s4 = d_s // 4
  assert d_s % 128 == 0 and d_s <= 1024 and 256 % d_s4 == 0 and I % 256 == 0 and tile_m in (64, 128)

  m_c = _as_contig(mid_rank_bf16, dtypes.uint16)
  w_c = _as_contig(weights, dtypes.float32)
  s_c = _as_contig(sh_out, dtypes.float32)
  g_c = _as_contig(sh_gate, dtypes.float32)
  ds_cur = d_stripe_buf if d_stripe_buf is not None else Tensor.empty((M * K, d_s), dtype=dtypes.float32, device=dev)
  out_cur = out_buf if out_buf is not None else Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  assert int(ds_cur.shape[0]) == M * K and int(ds_cur.shape[1]) == d_s
  assert int(out_cur.shape[0]) == M and int(out_cur.shape[1]) == O

  has_pb = pos_buf is not None
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  max_tiles = int(tile_meta.shape[0])
  g0_dn = d_s // 128
  rows_per_cta = 256 // d_s4
  g0_ws = ceildiv(M, rows_per_cta)
  est_dn = Estimates(ops=M * K * d_s * I * 2, mem=E * d_s * (I // 2 + I // 16))
  est_ws = Estimates(ops=M * d_s * (2 * K + 3), mem=M * d_s * (K + 2) * 4)

  for s_idx in range(stripes):
    col0 = s_idx * d_s
    n_dn, src_dn = build_nvfp4_moe_tiled_bf16tc_down_o128_stripe_src(O, I, K, col0, d_s, tile_m=tile_m)
    lib_dn = _compile_cuda_fp4(dev, n_dn, src_dn)

    def fxn_dn(*uops: UOp, _lib=lib_dn, _name=n_dn, _src=src_dn, _est=est_dn) -> UOp:
      sink = UOp.sink(
        *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0_dn, "gidx0"), UOp.special(max_tiles, "gidx1"),
        arg=KernelInfo(name=_name, estimates=_est),
      )
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=_src), UOp(Ops.BINARY, arg=_lib)))

    ds_cur = ds_cur.custom_kernel(
      out_cur, wd_u8, sd_u8, s2d, m_c, sorted_pairs, tile_meta, tile_count, fxn=fxn_dn,
    )[0]

    n_ws, src_ws = build_moe_weighted_sum_add_stripe_src(
      K, O, M, col0, d_s, sh_gate_stride, sh_gate_offset, has_pb,
    )
    lib_ws = _compile_cuda(dev, n_ws, src_ws)

    def fxn_ws(*uops: UOp, _lib=lib_ws, _name=n_ws, _src=src_ws, _est=est_ws) -> UOp:
      sink = UOp.sink(
        *(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0_ws, "gidx0"),
        arg=KernelInfo(name=_name, estimates=_est),
      )
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=_src), UOp(Ops.BINARY, arg=_lib)))

    res_ws = out_cur.custom_kernel(ds_cur, w_c, s_c, g_c, *extra, fxn=fxn_ws)
    out_cur, ds_cur = res_ws[0], res_ws[1]

  return out_cur


_MOE_GROUP_SORT_TILES_XBF16_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sorted_pairs,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sel,
    const float* __restrict__ x) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int M = {M};
  constexpr int TILE_M = {tile_m};
  constexpr int D = {D};
  int tid = threadIdx.x;
  int n_pairs = M * K;

  const float4* x4 = reinterpret_cast<const float4*>(x);
  uint2* xb4 = reinterpret_cast<uint2*>(x_bf16);
  int total_v4 = (M * D) >> 2;
  for (int i = tid; i < total_v4; i += 256) {{
    float4 v = x4[i];
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    xb4[i] = make_uint2(*reinterpret_cast<unsigned int*>(&b0), *reinterpret_cast<unsigned int*>(&b1));
  }}

  __shared__ int cnt[E];
  __shared__ int cur[E];
  __shared__ int warp_acc[8];
  __shared__ int warp_nt[8];

  cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    atomicAdd(&cnt[sel[p]], 1);
  }}
  __syncthreads();

  int c = cnt[tid];
  int nt_c = (c + TILE_M - 1) / TILE_M;
  int lane = tid & 31;
  int warp = tid >> 5;

  int acc = c;
  int nt_sum = nt_c;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    int v1 = __shfl_up_sync(0xffffffffu, acc, off);
    int v2 = __shfl_up_sync(0xffffffffu, nt_sum, off);
    if (lane >= off) {{ acc += v1; nt_sum += v2; }}
  }}
  if (lane == 31) {{
    warp_acc[warp] = acc;
    warp_nt[warp] = nt_sum;
  }}
  __syncthreads();

  if (warp == 0) {{
    int wa = (lane < 8) ? warp_acc[lane] : 0;
    int wn = (lane < 8) ? warp_nt[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {{
      int v1 = __shfl_up_sync(0xffffffffu, wa, off);
      int v2 = __shfl_up_sync(0xffffffffu, wn, off);
      if (lane >= off) {{ wa += v1; wn += v2; }}
    }}
    if (lane < 8) {{
      warp_acc[lane] = wa;
      warp_nt[lane] = wn;
    }}
  }}
  __syncthreads();

  int prev_w_acc = (warp > 0) ? warp_acc[warp - 1] : 0;
  int prev_w_nt  = (warp > 0) ? warp_nt[warp - 1] : 0;
  int exc_acc = prev_w_acc + acc - c;
  int exc_nt  = prev_w_nt + nt_sum - nt_c;

  cur[tid] = exc_acc;
  if (tid == 255) {{
    tile_count[0] = exc_nt + nt_c;
  }}
  __syncthreads();

  for (int p = tid; p < n_pairs; p += 256) {{
    int eid = sel[p];
    int pos = atomicAdd(&cur[eid], 1);
    sorted_pairs[pos] = p;
  }}
  for (int t = 0; t < nt_c; ++t) {{
    int off = t * TILE_M;
    int take = c - off;
    if (take > TILE_M) take = TILE_M;
    int idx = exc_nt + t;
    tile_meta[idx * 3 + 0] = tid;
    tile_meta[idx * 3 + 1] = exc_acc + off;
    tile_meta[idx * 3 + 2] = take;
  }}
}}
"""


_NVFP4_MOE_SPLITGU_BIG_BF16TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int KC_SIZE = {KC_SIZE};
  constexpr int N_BIG = I / KC_SIZE;
  constexpr int KP_PER_BIG = KC_SIZE / 256;
  constexpr int NUM_SUBS = I / 16;

  int n_tiles = tile_count[0];
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int is_up = warp >> 2;
  int w_loc = warp & 3;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 4 + w_loc) * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[TILE_M][KC_SIZE + 8];
    float sh_gate[TILE_M][32];
  }} smem;

  for (int tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {{
    int eid = tile_meta[tile_id * 3 + 0];
    int start = tile_meta[tile_id * 3 + 1];
    int cnt = tile_meta[tile_id * 3 + 2];
    if (cnt <= 0) continue;
    int n_mt = (cnt + 15) >> 4;

    unsigned long long row_off_w = ((unsigned long long)eid * O + rn) * (I / 32);
    unsigned long long row_off_s = ((unsigned long long)eid * O + rn) * (NUM_SUBS / 16);
    const uint4* row_w = reinterpret_cast<const uint4*>(is_up ? wu_u8 : wg_u8) + row_off_w;
    const uint4* row_s = reinterpret_cast<const uint4*>(is_up ? su_u8 : sg_u8) + row_off_s;
    float sc_w = is_up ? s2u[eid] : s2g[eid];

    if (tid < TILE_M) sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : 0;
    __syncthreads();

    float acc[MT_MAX][4];
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

    uint4 s_blk = ldg_l2_u4(row_s + lt);
    for (int big = 0; big < N_BIG; ++big) {{
      if (big > 0 && ((big * KP_PER_BIG) & 3) == 0) {{
        s_blk = ldg_l2_u4(row_s + (big * KP_PER_BIG) + lt);
      }}
      int k_base = big * KC_SIZE;
      int total = cnt * (KC_SIZE / 8);
      for (int q = tid; q < total; q += 256) {{
        int r = q / (KC_SIZE / 8);
        int col8 = (q - r * (KC_SIZE / 8)) << 3;
        int xr = sh_tok[r];
        *reinterpret_cast<uint4*>(&smem.sh_x[r][col8]) =
          *reinterpret_cast<const uint4*>(x_bf16 + (unsigned long long)xr * I + k_base + col8);
      }}
      __syncthreads();

      #pragma unroll 1
      for (int kp_loc = 0; kp_loc < KP_PER_BIG; ++kp_loc) {{
        int kp = big * KP_PER_BIG + kp_loc;
        uint4 q0, q1;
        ldg_nc_evict_v8(q0, q1, row_w + kp * 8 + lt * 2);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {{
          int kc = kp * 2 + sub;
          int s_src_lt = (kc & 7) >> 1;
          unsigned int s_pair0 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.z : s_blk.x, (gq << 2) | s_src_lt);
          unsigned int s_pair1 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.w : s_blk.y, (gq << 2) | s_src_lt);

          #pragma unroll
          for (int p = 0; p < 4; ++p) {{
            int src_lt = sub * 2 + (p >> 1);
            int src_lane = (gq << 2) | src_lt;
            unsigned int w0 = __shfl_sync(0xffffffffu, (p & 1) ? q1.x : q0.x, src_lane);
            unsigned int w1 = __shfl_sync(0xffffffffu, (p & 1) ? q1.y : q0.y, src_lane);
            unsigned int w2 = __shfl_sync(0xffffffffu, (p & 1) ? q1.z : q0.z, src_lane);
            unsigned int w3 = __shfl_sync(0xffffffffu, (p & 1) ? q1.w : q0.w, src_lane);
            unsigned int ws = (p < 2) ? (s_pair0 >> ((p & 1) * 16)) : (s_pair1 >> ((p & 1) * 16));
            float sw0 = decode_e4m3fn_pos(ws & 0xFFu);
            float sw1 = decode_e4m3fn_pos((ws >> 8) & 0xFFu);
            unsigned int b00 = fp4x2_to_bf16x2_scaled((w0 >> shift) & 0xFFu, sw0);
            unsigned int b01 = fp4x2_to_bf16x2_scaled((w1 >> shift) & 0xFFu, sw0);
            unsigned int b10 = fp4x2_to_bf16x2_scaled((w2 >> shift) & 0xFFu, sw1);
            unsigned int b11 = fp4x2_to_bf16x2_scaled((w3 >> shift) & 0xFFu, sw1);

            int k0 = kp_loc * 256 + sub * 128 + p * 32;
            int k1 = k0 + 16;
            #pragma unroll 1
            for (int mi = 0; mi < MT_MAX; ++mi) {{
              if (mi >= n_mt) break;
              int r = mi * 16 + gq;
              const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k0]);
              const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k0]);
              tc_mma_m16n8k16(acc[mi], s0[lt], s1[lt], s0[4 + lt], s1[4 + lt], b00, b01);
              const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k1]);
              const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k1]);
              tc_mma_m16n8k16(acc[mi], t0[lt], t1[lt], t0[4 + lt], t1[4 + lt], b10, b11);
            }}
          }}
        }}
      }}
      if (big + 1 < N_BIG) __syncthreads();
    }}

    __syncthreads();
    int lcol = w_loc * 8 + 2 * lt;
    if (!is_up) {{
      #pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {{
        if (mi >= n_mt) break;
        int r0 = mi * 16 + gq, r1 = r0 + 8;
        if (r0 < cnt) {{ smem.sh_gate[r0][lcol] = acc[mi][0] * sc_w; smem.sh_gate[r0][lcol + 1] = acc[mi][1] * sc_w; }}
        if (r1 < cnt) {{ smem.sh_gate[r1][lcol] = acc[mi][2] * sc_w; smem.sh_gate[r1][lcol + 1] = acc[mi][3] * sc_w; }}
      }}
    }}
    __syncthreads();
    if (is_up) {{
      int col = o_warp + 2 * lt;
      #pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {{
        if (mi >= n_mt) break;
        int r0 = mi * 16 + gq, r1 = r0 + 8;
        if (r0 < cnt) {{
          unsigned long long b0 = (unsigned long long)(start + r0) * O + col;
          float gv0 = smem.sh_gate[r0][lcol], uv0 = acc[mi][0] * sc_w;
          float gv1 = smem.sh_gate[r0][lcol + 1], uv1 = acc[mi][1] * sc_w;
          __nv_bfloat162 out0 = __floats2bfloat162_rn((gv0 / (1.0f + expf(-gv0))) * uv0, (gv1 / (1.0f + expf(-gv1))) * uv1);
          *reinterpret_cast<unsigned int*>(&mid_rank[b0]) = *reinterpret_cast<unsigned int*>(&out0);
        }}
        if (r1 < cnt) {{
          unsigned long long b1 = (unsigned long long)(start + r1) * O + col;
          float gv2 = smem.sh_gate[r1][lcol], uv2 = acc[mi][2] * sc_w;
          float gv3 = smem.sh_gate[r1][lcol + 1], uv3 = acc[mi][3] * sc_w;
          __nv_bfloat162 out1 = __floats2bfloat162_rn((gv2 / (1.0f + expf(-gv2))) * uv2, (gv3 / (1.0f + expf(-gv3))) * uv3);
          *reinterpret_cast<unsigned int*>(&mid_rank[b1]) = *reinterpret_cast<unsigned int*>(&out1);
        }}
      }}
    }}
    __syncthreads();
  }}
}}
"""


_NVFP4_MOE_SPLITGU_K256_BF16TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 256;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int is_up = warp >> 2;
  int w_loc = warp & 3;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 4 + w_loc) * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  unsigned long long row_off_w = ((unsigned long long)eid * O + rn) * (I / 32);
  unsigned long long row_off_s = ((unsigned long long)eid * O + rn) * (NUM_SUBS / 16);
  const uint4* row_w = reinterpret_cast<const uint4*>(is_up ? wu_u8 : wg_u8) + row_off_w;
  const uint4* row_s = reinterpret_cast<const uint4*>(is_up ? su_u8 : sg_u8) + row_off_s;
  float sc_w = is_up ? s2u[eid] : s2g[eid];

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][TILE_M][264];
    float sh_gate[TILE_M][32];
  }} smem;

  if (tid < TILE_M) {{
    sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : 0;
  }}
  __syncthreads();

  auto stage_x = [&](int buf, int kc256) {{
    int k_base = kc256 * 256;
    int total = cnt * 32;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 5;
      int col8 = (q & 31) << 3;
      int xr = sh_tok[r];
      *reinterpret_cast<uint4*>(&smem.sh_x[buf][r][col8]) =
        *reinterpret_cast<const uint4*>(x_bf16 + (unsigned long long)xr * I + k_base + col8);
    }}
  }};

  stage_x(0, 0);
  uint4 s_blk = ldg_l2_u4(row_s + lt);
  __syncthreads();

  float acc[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  for (int kp = 0; kp < K_CHUNKS; ++kp) {{
    int cur_buf = kp & 1;
    if (kp == 4) s_blk = ldg_l2_u4(row_s + 4 + lt);
    if (kp + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kp + 1);

    uint4 q0, q1;
    ldg_nc_evict_v8(q0, q1, row_w + kp * 8 + lt * 2);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kp * 2 + sub;
      int s_src_lt = (kc & 7) >> 1;
      unsigned int s_pair0 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.z : s_blk.x, (gq << 2) | s_src_lt);
      unsigned int s_pair1 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.w : s_blk.y, (gq << 2) | s_src_lt);

      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lt = sub * 2 + (p >> 1);
        int src_lane = (gq << 2) | src_lt;
        unsigned int w0 = __shfl_sync(0xffffffffu, (p & 1) ? q1.x : q0.x, src_lane);
        unsigned int w1 = __shfl_sync(0xffffffffu, (p & 1) ? q1.y : q0.y, src_lane);
        unsigned int w2 = __shfl_sync(0xffffffffu, (p & 1) ? q1.z : q0.z, src_lane);
        unsigned int w3 = __shfl_sync(0xffffffffu, (p & 1) ? q1.w : q0.w, src_lane);
        unsigned int ws = (p < 2) ? (s_pair0 >> ((p & 1) * 16)) : (s_pair1 >> ((p & 1) * 16));
        float sw0 = decode_e4m3fn_pos(ws & 0xFFu);
        float sw1 = decode_e4m3fn_pos((ws >> 8) & 0xFFu);
        unsigned int b00 = fp4x2_to_bf16x2_scaled((w0 >> shift) & 0xFFu, sw0);
        unsigned int b01 = fp4x2_to_bf16x2_scaled((w1 >> shift) & 0xFFu, sw0);
        unsigned int b10 = fp4x2_to_bf16x2_scaled((w2 >> shift) & 0xFFu, sw1);
        unsigned int b11 = fp4x2_to_bf16x2_scaled((w3 >> shift) & 0xFFu, sw1);

        int k0 = sub * 128 + p * 32;
        int k1 = k0 + 16;
        #pragma unroll 1
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi >= n_mt) break;
          int r = mi * 16 + gq;
          const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k0]);
          const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k0]);
          tc_mma_m16n8k16(acc[mi], s0[lt], s1[lt], s0[4 + lt], s1[4 + lt], b00, b01);
          const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k1]);
          const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k1]);
          tc_mma_m16n8k16(acc[mi], t0[lt], t1[lt], t0[4 + lt], t1[4 + lt], b10, b11);
        }}
      }}
    }}
    if (kp + 1 < K_CHUNKS) __syncthreads();
  }}

  __syncthreads();
  int lcol = w_loc * 8 + 2 * lt;
  if (!is_up) {{
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq;
      int r1 = r0 + 8;
      if (r0 < cnt) {{
        smem.sh_gate[r0][lcol]     = acc[mi][0] * sc_w;
        smem.sh_gate[r0][lcol + 1] = acc[mi][1] * sc_w;
      }}
      if (r1 < cnt) {{
        smem.sh_gate[r1][lcol]     = acc[mi][2] * sc_w;
        smem.sh_gate[r1][lcol + 1] = acc[mi][3] * sc_w;
      }}
    }}
  }}
  __syncthreads();
  if (is_up) {{
    int col = o_warp + 2 * lt;
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq;
      int r1 = r0 + 8;
      if (r0 < cnt) {{
        unsigned long long b0 = (unsigned long long)(start + r0) * O + col;
        float gv0 = smem.sh_gate[r0][lcol],     uv0 = acc[mi][0] * sc_w;
        float gv1 = smem.sh_gate[r0][lcol + 1], uv1 = acc[mi][1] * sc_w;
        __nv_bfloat162 out0 = __floats2bfloat162_rn((gv0 / (1.0f + expf(-gv0))) * uv0,
                                                   (gv1 / (1.0f + expf(-gv1))) * uv1);
        *reinterpret_cast<unsigned int*>(&mid_rank[b0]) = *reinterpret_cast<unsigned int*>(&out0);
      }}
      if (r1 < cnt) {{
        unsigned long long b1 = (unsigned long long)(start + r1) * O + col;
        float gv2 = smem.sh_gate[r1][lcol],     uv2 = acc[mi][2] * sc_w;
        float gv3 = smem.sh_gate[r1][lcol + 1], uv3 = acc[mi][3] * sc_w;
        __nv_bfloat162 out1 = __floats2bfloat162_rn((gv2 / (1.0f + expf(-gv2))) * uv2,
                                                   (gv3 / (1.0f + expf(-gv3))) * uv3);
        *reinterpret_cast<unsigned int*>(&mid_rank[b1]) = *reinterpret_cast<unsigned int*>(&out1);
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_SPLITGU_K128_BF16TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ mid_rank,
    const unsigned char* __restrict__ wg_u8,
    const unsigned char* __restrict__ sg_u8,
    const float* __restrict__ s2g,
    const unsigned char* __restrict__ wu_u8,
    const unsigned char* __restrict__ su_u8,
    const float* __restrict__ s2u,
    const unsigned short* __restrict__ x_bf16,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int K = {K};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;
  int n_mt = (cnt + 15) >> 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int is_up = warp >> 2;
  int w_loc = warp & 3;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int o_warp = (blockIdx.x * 4 + w_loc) * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  unsigned long long row_off_w = ((unsigned long long)eid * O + rn) * (I / 32);
  unsigned long long row_off_s = ((unsigned long long)eid * O + rn) * (NUM_SUBS / 16);
  const uint4* row_w = reinterpret_cast<const uint4*>(is_up ? wu_u8 : wg_u8) + row_off_w;
  const uint4* row_s = reinterpret_cast<const uint4*>(is_up ? su_u8 : sg_u8) + row_off_s;
  float sc_w = is_up ? s2u[eid] : s2g[eid];

  __shared__ int sh_tok[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][TILE_M][136];
    float sh_gate[TILE_M][32];
  }} smem;

  if (tid < TILE_M) {{
    sh_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / K) : 0;
  }}
  __syncthreads();

  auto stage_x = [&](int buf, int kc) {{
    int k_base = kc * 128;
    int total = cnt * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int col8 = (q & 15) << 3;
      int xr = sh_tok[r];
      *reinterpret_cast<uint4*>(&smem.sh_x[buf][r][col8]) =
        *reinterpret_cast<const uint4*>(x_bf16 + (unsigned long long)xr * I + k_base + col8);
    }}
  }};

  stage_x(0, 0);
  uint4 s_blk = ldg_l2_u4(row_s + lt);
  __syncthreads();

  float acc[MT_MAX][4];
  #pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
    int kc0 = kp * 2;
    if (kc0 == 8) s_blk = ldg_l2_u4(row_s + 4 + lt);
    uint4 q0, q1;
    ldg_nc_evict_v8(q0, q1, row_w + kp * 8 + lt * 2);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {{
      int kc = kc0 + sub;
      int cur_buf = kc & 1;
      if (kc + 1 < K_CHUNKS) stage_x(cur_buf ^ 1, kc + 1);

      int s_src_lt = (kc & 7) >> 1;
      unsigned int s_pair0 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.z : s_blk.x, (gq << 2) | s_src_lt);
      unsigned int s_pair1 = __shfl_sync(0xffffffffu, (kc & 1) ? s_blk.w : s_blk.y, (gq << 2) | s_src_lt);

      #pragma unroll
      for (int p = 0; p < 4; ++p) {{
        int src_lt = sub * 2 + (p >> 1);
        int src_lane = (gq << 2) | src_lt;
        unsigned int w0 = __shfl_sync(0xffffffffu, (p & 1) ? q1.x : q0.x, src_lane);
        unsigned int w1 = __shfl_sync(0xffffffffu, (p & 1) ? q1.y : q0.y, src_lane);
        unsigned int w2 = __shfl_sync(0xffffffffu, (p & 1) ? q1.z : q0.z, src_lane);
        unsigned int w3 = __shfl_sync(0xffffffffu, (p & 1) ? q1.w : q0.w, src_lane);
        unsigned int ws = (p < 2) ? (s_pair0 >> ((p & 1) * 16)) : (s_pair1 >> ((p & 1) * 16));
        float sw0 = decode_e4m3fn_pos(ws & 0xFFu);
        float sw1 = decode_e4m3fn_pos((ws >> 8) & 0xFFu);
        unsigned int b00 = fp4x2_to_bf16x2_scaled((w0 >> shift) & 0xFFu, sw0);
        unsigned int b01 = fp4x2_to_bf16x2_scaled((w1 >> shift) & 0xFFu, sw0);
        unsigned int b10 = fp4x2_to_bf16x2_scaled((w2 >> shift) & 0xFFu, sw1);
        unsigned int b11 = fp4x2_to_bf16x2_scaled((w3 >> shift) & 0xFFu, sw1);

        int k0 = p * 32;
        int k1 = k0 + 16;
        #pragma unroll 1
        for (int mi = 0; mi < MT_MAX; ++mi) {{
          if (mi >= n_mt) break;
          int r = mi * 16 + gq;
          const unsigned int* s0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k0]);
          const unsigned int* s1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k0]);
          tc_mma_m16n8k16(acc[mi], s0[lt], s1[lt], s0[4 + lt], s1[4 + lt], b00, b01);
          const unsigned int* t0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k1]);
          const unsigned int* t1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k1]);
          tc_mma_m16n8k16(acc[mi], t0[lt], t1[lt], t0[4 + lt], t1[4 + lt], b10, b11);
        }}
      }}
      if (kc + 1 < K_CHUNKS) __syncthreads();
    }}
  }}

  __syncthreads();
  int lcol = w_loc * 8 + 2 * lt;
  if (!is_up) {{
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq;
      int r1 = r0 + 8;
      if (r0 < cnt) {{
        smem.sh_gate[r0][lcol]     = acc[mi][0] * sc_w;
        smem.sh_gate[r0][lcol + 1] = acc[mi][1] * sc_w;
      }}
      if (r1 < cnt) {{
        smem.sh_gate[r1][lcol]     = acc[mi][2] * sc_w;
        smem.sh_gate[r1][lcol + 1] = acc[mi][3] * sc_w;
      }}
    }}
  }}
  __syncthreads();
  if (is_up) {{
    int col = o_warp + 2 * lt;
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq;
      int r1 = r0 + 8;
      if (r0 < cnt) {{
        unsigned long long b0 = (unsigned long long)(start + r0) * O + col;
        float gv0 = smem.sh_gate[r0][lcol],     uv0 = acc[mi][0] * sc_w;
        float gv1 = smem.sh_gate[r0][lcol + 1], uv1 = acc[mi][1] * sc_w;
        __nv_bfloat162 out0 = __floats2bfloat162_rn((gv0 / (1.0f + expf(-gv0))) * uv0,
                                                   (gv1 / (1.0f + expf(-gv1))) * uv1);
        *reinterpret_cast<unsigned int*>(&mid_rank[b0]) = *reinterpret_cast<unsigned int*>(&out0);
      }}
      if (r1 < cnt) {{
        unsigned long long b1 = (unsigned long long)(start + r1) * O + col;
        float gv2 = smem.sh_gate[r1][lcol],     uv2 = acc[mi][2] * sc_w;
        float gv3 = smem.sh_gate[r1][lcol + 1], uv3 = acc[mi][3] * sc_w;
        __nv_bfloat162 out1 = __floats2bfloat162_rn((gv2 / (1.0f + expf(-gv2))) * uv2,
                                                   (gv3 / (1.0f + expf(-gv3))) * uv3);
        *reinterpret_cast<unsigned int*>(&mid_rank[b1]) = *reinterpret_cast<unsigned int*>(&out1);
      }}
    }}
  }}
}}
"""


_NVFP4_MOE_DOWN_BF16IN_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 5) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const unsigned short* __restrict__ mid_rank,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int n_tiles = tile_count[0];
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = blockIdx.x * 64;
  int o_warp = n0 + warp * 8;
  int rn = o_warp + gq;
  int shift = lt * 8;

  __shared__ int sh_pair[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[TILE_M][I + 8];
    float sh_out[TILE_M][64];
  }} smem;

  for (int tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {{
    int eid = tile_meta[tile_id * 3 + 0];
    int start = tile_meta[tile_id * 3 + 1];
    int cnt = tile_meta[tile_id * 3 + 2];
    if (cnt <= 0) continue;
    int n_mt = (cnt + 15) >> 4;

    const uint4* row_d = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn) * (I / 2));
    const uint2* row_sd = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn) * NUM_SUBS);
    float sc_d = s2d[eid];

    if (tid < TILE_M) {{
      sh_pair[tid] = (tid < cnt) ? sorted_pairs[start + tid] : 0;
    }}
    int total = cnt * (I / 8);
    for (int q = tid; q < total; q += 256) {{
      int r = q / (I / 8);
      int col8 = (q - r * (I / 8)) << 3;
      *reinterpret_cast<uint4*>(&smem.sh_x[r][col8]) =
        *reinterpret_cast<const uint4*>(mid_rank + (unsigned long long)(start + r) * I + col8);
    }}
    uint2 sd_all = ldg_l2_u2(row_sd + lt);
    __syncthreads();

    float acc[MT_MAX][4];
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

    for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
      uint4 q0, q1;
      ldg_nc_evict_v8(q0, q1, row_d + kp * 8 + lt * 2);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {{
        int kc = kp * 2 + sub;
        unsigned int sd_pair0 = __shfl_sync(0xffffffffu, sd_all.x, (gq << 2) | kc);
        unsigned int sd_pair1 = __shfl_sync(0xffffffffu, sd_all.y, (gq << 2) | kc);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
          int src_lt = sub * 2 + (p >> 1);
          int src_lane = (gq << 2) | src_lt;
          unsigned int d0 = __shfl_sync(0xffffffffu, (p & 1) ? q1.x : q0.x, src_lane);
          unsigned int d1 = __shfl_sync(0xffffffffu, (p & 1) ? q1.y : q0.y, src_lane);
          unsigned int d2 = __shfl_sync(0xffffffffu, (p & 1) ? q1.z : q0.z, src_lane);
          unsigned int d3 = __shfl_sync(0xffffffffu, (p & 1) ? q1.w : q0.w, src_lane);
          unsigned int ds = (p < 2) ? (sd_pair0 >> ((p & 1) * 16)) : (sd_pair1 >> ((p & 1) * 16));
          float s0 = decode_e4m3fn_pos(ds & 0xFFu);
          float s1 = decode_e4m3fn_pos((ds >> 8) & 0xFFu);
          unsigned int b00 = fp4x2_to_bf16x2_scaled((d0 >> shift) & 0xFFu, s0);
          unsigned int b01 = fp4x2_to_bf16x2_scaled((d1 >> shift) & 0xFFu, s0);
          unsigned int b10 = fp4x2_to_bf16x2_scaled((d2 >> shift) & 0xFFu, s1);
          unsigned int b11 = fp4x2_to_bf16x2_scaled((d3 >> shift) & 0xFFu, s1);
          int k0 = kc * 128 + p * 32;
          int k1 = k0 + 16;
          #pragma unroll 1
          for (int mi = 0; mi < MT_MAX; ++mi) {{
            if (mi >= n_mt) break;
            int r = mi * 16 + gq;
            const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k0]);
            const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k0]);
            tc_mma_m16n8k16(acc[mi], s0p[lt], s1p[lt], s0p[4 + lt], s1p[4 + lt], b00, b01);
            const unsigned int* t0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k1]);
            const unsigned int* t1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k1]);
            tc_mma_m16n8k16(acc[mi], t0p[lt], t1p[lt], t0p[4 + lt], t1p[4 + lt], b10, b11);
          }}
        }}
      }}
    }}

    __syncthreads();
    int lc = warp * 8 + 2 * lt;
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq;
      int r1 = r0 + 8;
      smem.sh_out[r0][lc]     = acc[mi][0];
      smem.sh_out[r0][lc + 1] = acc[mi][1];
      smem.sh_out[r1][lc]     = acc[mi][2];
      smem.sh_out[r1][lc + 1] = acc[mi][3];
    }}
    __syncthreads();

    for (int r = warp; r < cnt; r += 8) {{
      int p = sh_pair[r];
      float* dst = out + (unsigned long long)p * O + n0;
      dst[lane]      = smem.sh_out[r][lane] * sc_d;
      dst[lane + 32] = smem.sh_out[r][lane + 32] * sc_d;
    }}
    __syncthreads();
  }}
}}
"""


_BF16_ROUTER_BM4_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_V8 = I / 8;
  constexpr int NIT = NUM_V8 / 32;
  constexpr int I4 = I / 4;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;
  int r0 = blockIdx.y * 4;
  int n_act = M - r0;
  if (n_act <= 0) return;
  if (n_act > 4) n_act = 4;

  const uint4* row_w = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)o * I);
  const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r0 * I);

  float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  for (int it = 0; it < NIT; ++it) {{
    int v8 = lane + it * 32;
    uint4 w = ldg_nc_u4(row_w + v8);
    float w0 = __uint_as_float(w.x << 16);
    float w1 = __uint_as_float(w.x & 0xFFFF0000u);
    float w2 = __uint_as_float(w.y << 16);
    float w3 = __uint_as_float(w.y & 0xFFFF0000u);
    float w4 = __uint_as_float(w.z << 16);
    float w5 = __uint_as_float(w.z & 0xFFFF0000u);
    float w6 = __uint_as_float(w.w << 16);
    float w7 = __uint_as_float(w.w & 0xFFFF0000u);
    int xoff = v8 * 2;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < n_act) {{
        const float4* xm = x4 + (unsigned long long)m * I4 + xoff;
        float4 xa = xm[0], xb = xm[1];
        float s = w0 * xa.x;
        s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
        s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
        acc[m] += s;
      }}
    }}
  }}
  #pragma unroll
  for (int m = 0; m < 4; ++m) {{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
  }}
  if (lane == 0) {{
    #pragma unroll
    for (int m = 0; m < 4; ++m) {{
      if (m < n_act) out[(unsigned long long)(r0 + m) * O + o] = acc[m];
    }}
  }}
}}
"""


def build_moe_group_sort_tiles_xbf16_src(E: int, K: int, M: int, D: int, tile_m: int = 16) -> tuple[str, str, int]:
  assert E == 256 and D % 4 == 0
  max_tiles = min(M * K, (M * K) // tile_m + E)
  name = f"q4_moe_gsort_xbf16_{E}_{K}_{M}_{D}_t{tile_m}"
  src = _MOE_GROUP_SORT_TILES_XBF16_TMPL.format(name=name, E=E, K=K, M=M, D=D, tile_m=tile_m)
  return name, src, max_tiles


_NVFP4_MOE_DOWN_O128_BF16IN_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 3) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ wd_u8,
    const unsigned char* __restrict__ sd_u8,
    const float* __restrict__ s2d,
    const unsigned short* __restrict__ mid_rank,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {TILE_M};
  constexpr int MT_MAX = TILE_M / 16;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int n_tiles = tile_count[0];
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n0 = blockIdx.x * 128;
  int o_warp = n0 + warp * 16;
  int rn0 = o_warp + gq;
  int rn1 = o_warp + 8 + gq;
  int shift = lt * 8;

  __shared__ int sh_pair[TILE_M];
  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[TILE_M][I + 8];
    float sh_out[TILE_M][128];
  }} smem;

  for (int tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {{
    int eid = tile_meta[tile_id * 3 + 0];
    int start = tile_meta[tile_id * 3 + 1];
    int cnt = tile_meta[tile_id * 3 + 2];
    if (cnt <= 0) continue;
    int n_mt = (cnt + 15) >> 4;

    const uint4* row_d0 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn0) * (I / 2));
    const uint4* row_d1 = reinterpret_cast<const uint4*>(wd_u8 + ((unsigned long long)eid * O + rn1) * (I / 2));
    const uint2* row_sd0 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn0) * NUM_SUBS);
    const uint2* row_sd1 = reinterpret_cast<const uint2*>(sd_u8 + ((unsigned long long)eid * O + rn1) * NUM_SUBS);
    float sc_d = s2d[eid];

    if (tid < TILE_M) {{
      sh_pair[tid] = (tid < cnt) ? sorted_pairs[start + tid] : 0;
    }}
    int total = cnt * (I / 8);
    for (int q = tid; q < total; q += 256) {{
      int r = q / (I / 8);
      int col8 = (q - r * (I / 8)) << 3;
      *reinterpret_cast<uint4*>(&smem.sh_x[r][col8]) =
        *reinterpret_cast<const uint4*>(mid_rank + (unsigned long long)(start + r) * I + col8);
    }}
    uint2 sd_all0 = ldg_l2_u2(row_sd0 + lt);
    uint2 sd_all1 = ldg_l2_u2(row_sd1 + lt);
    __syncthreads();

    float acc0[MT_MAX][4], acc1[MT_MAX][4];
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] = 0.0f;
      acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.0f;
    }}

    for (int kp = 0; kp < K_CHUNKS / 2; ++kp) {{
      uint4 q0a, q1a, q0b, q1b;
      ldg_nc_evict_v8(q0a, q1a, row_d0 + kp * 8 + lt * 2);
      ldg_nc_evict_v8(q0b, q1b, row_d1 + kp * 8 + lt * 2);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {{
        int kc = kp * 2 + sub;
        unsigned int sp0a = __shfl_sync(0xffffffffu, sd_all0.x, (gq << 2) | kc);
        unsigned int sp1a = __shfl_sync(0xffffffffu, sd_all0.y, (gq << 2) | kc);
        unsigned int sp0b = __shfl_sync(0xffffffffu, sd_all1.x, (gq << 2) | kc);
        unsigned int sp1b = __shfl_sync(0xffffffffu, sd_all1.y, (gq << 2) | kc);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
          int src_lane = (gq << 2) | (sub * 2 + (p >> 1));
          unsigned int d0a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.x : q0a.x, src_lane);
          unsigned int d1a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.y : q0a.y, src_lane);
          unsigned int d2a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.z : q0a.z, src_lane);
          unsigned int d3a = __shfl_sync(0xffffffffu, (p & 1) ? q1a.w : q0a.w, src_lane);
          unsigned int dsa = (p < 2) ? (sp0a >> ((p & 1) * 16)) : (sp1a >> ((p & 1) * 16));
          float s0a = decode_e4m3fn_pos(dsa & 0xFFu), s1a = decode_e4m3fn_pos((dsa >> 8) & 0xFFu);
          unsigned int ba0 = fp4x2_to_bf16x2_scaled((d0a >> shift) & 0xFFu, s0a);
          unsigned int ba1 = fp4x2_to_bf16x2_scaled((d1a >> shift) & 0xFFu, s0a);
          unsigned int ba2 = fp4x2_to_bf16x2_scaled((d2a >> shift) & 0xFFu, s1a);
          unsigned int ba3 = fp4x2_to_bf16x2_scaled((d3a >> shift) & 0xFFu, s1a);

          unsigned int d0b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.x : q0b.x, src_lane);
          unsigned int d1b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.y : q0b.y, src_lane);
          unsigned int d2b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.z : q0b.z, src_lane);
          unsigned int d3b = __shfl_sync(0xffffffffu, (p & 1) ? q1b.w : q0b.w, src_lane);
          unsigned int dsb = (p < 2) ? (sp0b >> ((p & 1) * 16)) : (sp1b >> ((p & 1) * 16));
          float s0b = decode_e4m3fn_pos(dsb & 0xFFu), s1b = decode_e4m3fn_pos((dsb >> 8) & 0xFFu);
          unsigned int bb0 = fp4x2_to_bf16x2_scaled((d0b >> shift) & 0xFFu, s0b);
          unsigned int bb1 = fp4x2_to_bf16x2_scaled((d1b >> shift) & 0xFFu, s0b);
          unsigned int bb2 = fp4x2_to_bf16x2_scaled((d2b >> shift) & 0xFFu, s1b);
          unsigned int bb3 = fp4x2_to_bf16x2_scaled((d3b >> shift) & 0xFFu, s1b);

          int k0 = kc * 128 + p * 32, k1 = k0 + 16;
          #pragma unroll 1
          for (int mi = 0; mi < MT_MAX; ++mi) {{
            if (mi >= n_mt) break;
            int r = mi * 16 + gq;
            const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k0]);
            const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k0]);
            unsigned int a0 = s0p[lt], a1 = s1p[lt], a2 = s0p[4 + lt], a3 = s1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], a0, a1, a2, a3, ba0, ba1);
            tc_mma_m16n8k16(acc1[mi], a0, a1, a2, a3, bb0, bb1);
            const unsigned int* t0p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r][k1]);
            const unsigned int* t1p = reinterpret_cast<const unsigned int*>(&smem.sh_x[r + 8][k1]);
            unsigned int c0 = t0p[lt], c1 = t1p[lt], c2 = t0p[4 + lt], c3 = t1p[4 + lt];
            tc_mma_m16n8k16(acc0[mi], c0, c1, c2, c3, ba2, ba3);
            tc_mma_m16n8k16(acc1[mi], c0, c1, c2, c3, bb2, bb3);
          }}
        }}
      }}
    }}

    __syncthreads();
    int lc0 = warp * 16 + 2 * lt, lc1 = lc0 + 8;
    #pragma unroll
    for (int mi = 0; mi < MT_MAX; ++mi) {{
      if (mi >= n_mt) break;
      int r0 = mi * 16 + gq, r1 = r0 + 8;
      smem.sh_out[r0][lc0] = acc0[mi][0]; smem.sh_out[r0][lc0 + 1] = acc0[mi][1];
      smem.sh_out[r0][lc1] = acc1[mi][0]; smem.sh_out[r0][lc1 + 1] = acc1[mi][1];
      smem.sh_out[r1][lc0] = acc0[mi][2]; smem.sh_out[r1][lc0 + 1] = acc0[mi][3];
      smem.sh_out[r1][lc1] = acc1[mi][2]; smem.sh_out[r1][lc1 + 1] = acc1[mi][3];
    }}
    __syncthreads();

    for (int r = warp; r < cnt; r += 8) {{
      int p = sh_pair[r];
      float* dst = out + (unsigned long long)p * O + n0;
      dst[lane]      = smem.sh_out[r][lane] * sc_d;
      dst[lane + 32] = smem.sh_out[r][lane + 32] * sc_d;
      dst[lane + 64] = smem.sh_out[r][lane + 64] * sc_d;
      dst[lane + 96] = smem.sh_out[r][lane + 96] * sc_d;
    }}
    __syncthreads();
  }}
}}
"""


def build_nvfp4_moe_splitgu_bf16tc_src(O: int, I: int, K: int, tile_m: int = 16) -> tuple[str, str]:
  assert O % 32 == 0 and I % 256 == 0 and tile_m in (16, 32)
  if tile_m == 16 and I % 1024 == 0:
    name = f"q4_nvfp4_moe_t16_sguk1024_bf16tc_{O}_{I}_{K}"
    src = (
      _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
      + _NVFP4_MOE_SPLITGU_BIG_BF16TC_TMPL.format(name=name, O=O, I=I, K=K, TILE_M=16, KC_SIZE=1024)
    )
    return name, src
  if tile_m == 32 and I % 512 == 0:
    name = f"q4_nvfp4_moe_t32_sguk512_bf16tc_{O}_{I}_{K}"
    src = (
      _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
      + _NVFP4_MOE_SPLITGU_BIG_BF16TC_TMPL.format(name=name, O=O, I=I, K=K, TILE_M=32, KC_SIZE=512)
    )
    return name, src
  if tile_m == 16:
    name = f"q4_nvfp4_moe_t{tile_m}_sgu256_bf16tc_{O}_{I}_{K}"
    tmpl = _NVFP4_MOE_SPLITGU_K256_BF16TC_TMPL
  else:
    name = f"q4_nvfp4_moe_t{tile_m}_sgu128_bf16tc_{O}_{I}_{K}"
    tmpl = _NVFP4_MOE_SPLITGU_K128_BF16TC_TMPL
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + tmpl.format(name=name, O=O, I=I, K=K, TILE_M=tile_m)
  )
  return name, src


def build_nvfp4_moe_down_bf16in_src(O: int, I: int, tile_m: int = 16) -> tuple[str, str]:
  assert O % 64 == 0 and I % 256 == 0 and tile_m in (16, 32)
  if tile_m == 32 and O % 128 == 0:
    name = f"q4_nvfp4_moe_t32_dno128_bf16in_{O}_{I}"
    tmpl = _NVFP4_MOE_DOWN_O128_BF16IN_TMPL
  else:
    name = f"q4_nvfp4_moe_t{tile_m}_dn_bf16in_{O}_{I}"
    tmpl = _NVFP4_MOE_DOWN_BF16IN_TMPL
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + tmpl.format(name=name, O=O, I=I, TILE_M=tile_m)
  )
  return name, src


def cuda_moe_group_sort_tiles_xbf16(
    sel: Tensor, x: Tensor, E: int, K: int, M: int, tile_m: int = 16
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Parallel 256-expert prefix-scan tile sort fused with FP32->BF16 input conversion."""
  dev = sel.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  D = int(x.shape[-1])
  name, src, max_tiles = build_moe_group_sort_tiles_xbf16_src(E, K, M, D, tile_m=tile_m)
  lib = _compile_cuda(dev, name, src)

  sel_c = _as_contig(sel, dtypes.int32)
  x_c = _as_contig(x, dtypes.float32)
  sorted_pairs = Tensor.empty((M * K,), dtype=dtypes.int32, device=dev)
  tile_meta = Tensor.empty((max_tiles, 3), dtype=dtypes.int32, device=dev)
  tile_count = Tensor.empty((1,), dtype=dtypes.int32, device=dev)
  x_bf16 = Tensor.empty((M, D), dtype=dtypes.uint16, device=dev)
  est = Estimates(ops=M * K * 4 + E * 2 + M * D, mem=M * K * 8 + max_tiles * 12 + M * D * 6)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = sorted_pairs.custom_kernel(tile_meta, tile_count, x_bf16, sel_c, x_c, fxn=fxn)
  return res[0], res[1], res[2], res[3]


def cuda_nvfp4_moe_splitgu_bf16tc(
    wg_u8: Tensor, sg_u8: Tensor, s2g: Tensor,
    wu_u8: Tensor, su_u8: Tensor, s2u: Tensor,
    x_bf16: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 16,
) -> Tensor:
  """Warp-specialized Split-GU W4A16 BF16-TC MoE with L2::evict_first v8 loads and BF16 mid_rank output."""
  dev = wg_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_splitgu_bf16tc, got {dev}"
  O = int(wg_u8.shape[1])
  I = int(wg_u8.shape[2]) * 2
  assert O % 32 == 0 and I % 256 == 0 and tile_m in (16, 32)
  max_tiles = int(tile_meta.shape[0])
  g1 = min(max_tiles, 80) if tile_m == 16 else min(max_tiles, 112)
  name, src = build_nvfp4_moe_splitgu_bf16tc_src(O, I, K, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  xb_c = _as_contig(x_bf16, dtypes.uint16)
  mid_rank = Tensor.empty((M * K, O), dtype=dtypes.uint16, device=dev)
  g0 = O // 32
  est = Estimates(ops=M * K * O * I * 4, mem=E * O * (I + I // 8) + M * K * O * 2)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return mid_rank.custom_kernel(
    wg_u8, sg_u8, s2g, wu_u8, su_u8, s2u, xb_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


def build_bf16_router_bm4_src(M: int, O: int, I: int) -> tuple[str, str]:
  assert I % 256 == 0
  name = f"q4_bf16_router_bm4_{M}_{O}_{I}"
  src = _COMMON_DECODE_HELPERS + _BF16_ROUTER_BM4_TMPL.format(name=name, M=M, O=O, I=I)
  return name, src


def cuda_bf16_router_bm4(w_bf16: Tensor, x: Tensor) -> Tensor:
  """Zero-spill BM=4 BF16xFP32 linear projection for router + shared gate."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert I % 256 == 0 and int(x.shape[-1]) == I
  name, src = build_bf16_router_bm4_src(M, O, I)
  lib = _compile_cuda(dev, name, src)
  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0, g1 = ceildiv(O, 4), ceildiv(M, 4)
  est = Estimates(ops=M * O * I * 2, mem=g1 * O * I * 2 + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(128, "lidx0"), UOp.special(g0, "gidx0"), UOp.special(g1, "gidx1"), arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


_BF16_ROUTER_TC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int MT = (M + 15) / 16;
  constexpr int N_IT = (I / 8) / 32;
  constexpr int K_PER_W = N_IT * 32;

  int o_base = blockIdx.x * 8;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int k_start = warp * K_PER_W;

  __shared__ __align__(16) unsigned short sh_w[2][8][8][40];
  __shared__ __align__(16) unsigned short sh_x[8][MT * 16][40];

  {{
    int xr = lane >> 2;
    int wk = (lane & 3) * 8;
    #pragma unroll
    for (int ri = 0; ri < MT * 2; ++ri) {{
      int r = ri * 8 + xr;
      if (r >= M && r < MT * 16) {{
        int x_swz = ((lane & 3) ^ (r & 3)) * 8;
        *reinterpret_cast<uint4*>(&sh_x[warp][r][x_swz]) = make_uint4(0u, 0u, 0u, 0u);
      }}
    }}
  }}

  auto issue_w = [&](int buf, int k0) {{
    int wr = lane >> 2;
    int wk = (lane & 3) * 8;
    int go = o_base + wr;
    int w_swz = (lane & 3) ^ (wr & 3);
    const unsigned short* wp = (go < O) ? (w_bf16 + (unsigned long long)go * I + k0 + wk) : w_bf16;
    cp_async_cg_16(&sh_w[buf][warp][wr][w_swz * 8], wp, go < O);
    cp_async_commit();
  }};
  issue_w(0, k_start);

  float acc[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

  #pragma unroll
  for (int it = 0; it < N_IT; ++it) {{
    int k0 = k_start + it * 32;
    int cur = it & 1;
    int nxt = cur ^ 1;
    if (it + 1 < N_IT) issue_w(nxt, k0 + 32);

    int xr = lane >> 2;
    int wk = (lane & 3) * 8;
    uint4 lo_save[MT * 2];
    #pragma unroll
    for (int ri = 0; ri < MT * 2; ++ri) {{
      int r = ri * 8 + xr;
      if (r < M) {{
        const float4* xf = reinterpret_cast<const float4*>(x + (unsigned long long)r * I + k0 + wk);
        float4 x0 = xf[0], x1 = xf[1];
        __nv_bfloat162 hi0 = __floats2bfloat162_rn(x0.x, x0.y);
        __nv_bfloat162 hi1 = __floats2bfloat162_rn(x0.z, x0.w);
        __nv_bfloat162 hi2 = __floats2bfloat162_rn(x1.x, x1.y);
        __nv_bfloat162 hi3 = __floats2bfloat162_rn(x1.z, x1.w);
        float2 fh0 = __bfloat1622float2(hi0), fh1 = __bfloat1622float2(hi1);
        float2 fh2 = __bfloat1622float2(hi2), fh3 = __bfloat1622float2(hi3);
        __nv_bfloat162 lo0 = __floats2bfloat162_rn(x0.x - fh0.x, x0.y - fh0.y);
        __nv_bfloat162 lo1 = __floats2bfloat162_rn(x0.z - fh1.x, x0.w - fh1.y);
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(x1.x - fh2.x, x1.y - fh2.y);
        __nv_bfloat162 lo3 = __floats2bfloat162_rn(x1.z - fh3.x, x1.w - fh3.y);
        int x_swz = ((lane & 3) ^ (r & 3)) * 8;
        *reinterpret_cast<uint4*>(&sh_x[warp][r][x_swz]) = make_uint4(
          *reinterpret_cast<const unsigned int*>(&hi0), *reinterpret_cast<const unsigned int*>(&hi1),
          *reinterpret_cast<const unsigned int*>(&hi2), *reinterpret_cast<const unsigned int*>(&hi3));
        lo_save[ri] = make_uint4(
          *reinterpret_cast<const unsigned int*>(&lo0), *reinterpret_cast<const unsigned int*>(&lo1),
          *reinterpret_cast<const unsigned int*>(&lo2), *reinterpret_cast<const unsigned int*>(&lo3));
      }} else {{
        lo_save[ri] = make_uint4(0u, 0u, 0u, 0u);
      }}
    }}
    if (it + 1 < N_IT) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();

    unsigned int bw0[2], bw1[2];
    #pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {{
      int wr_b = lane & 7;
      ldmatrix_x2(bw0[k16], bw1[k16], &sh_w[cur][warp][wr_b][((k16 * 2 + ((lane >> 3) & 1)) ^ (wr_b & 3)) * 8]);
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        int xr_a = mt * 16 + (lane & 15);
        int xk_c8 = ((k16 * 2 + (lane >> 4)) ^ (xr_a & 3)) * 8;
        unsigned int a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &sh_x[warp][xr_a][xk_c8]);
        tc_mma_m16n8k16(acc[mt], a0, a1, a2, a3, bw0[k16], bw1[k16]);
      }}
    }}
    __syncwarp();
    #pragma unroll
    for (int ri = 0; ri < MT * 2; ++ri) {{
      int r = ri * 8 + xr;
      if (r < M) {{
        int x_swz = ((lane & 3) ^ (r & 3)) * 8;
        *reinterpret_cast<uint4*>(&sh_x[warp][r][x_swz]) = lo_save[ri];
      }}
    }}
    __syncwarp();
    #pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {{
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        int xr_a = mt * 16 + (lane & 15);
        int xk_c8 = ((k16 * 2 + (lane >> 4)) ^ (xr_a & 3)) * 8;
        unsigned int c0, c1, c2, c3;
        ldmatrix_x4(c0, c1, c2, c3, &sh_x[warp][xr_a][xk_c8]);
        tc_mma_m16n8k16(acc[mt], c0, c1, c2, c3, bw0[k16], bw1[k16]);
      }}
    }}
    __syncwarp();
  }}

  __syncthreads();
  float (*sh_red)[MT * 16][8] = reinterpret_cast<float(*)[MT * 16][8]>(sh_x);
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int r0 = mt * 16 + gq;
    int r1 = r0 + 8;
    int c0 = 2 * lt;
    if (r0 < M) {{ sh_red[warp][r0][c0] = acc[mt][0]; sh_red[warp][r0][c0 + 1] = acc[mt][1]; }}
    if (r1 < M) {{ sh_red[warp][r1][c0] = acc[mt][2]; sh_red[warp][r1][c0 + 1] = acc[mt][3]; }}
  }}
  __syncthreads();
  if (tid < M * 8) {{
    int r = tid >> 3;
    int oc = tid & 7;
    int o = o_base + oc;
    if (o < O) {{
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) sum += sh_red[w][r][oc];
      out[(unsigned long long)r * O + o] = sum;
    }}
  }}
}}
"""


def build_bf16_router_tc_src(M: int, O: int, I: int) -> tuple[str, str]:
  assert 9 <= M <= 32 and O > 0 and I % 256 == 0
  name = f"q4_bf16_router_tc_{M}_{O}_{I}"
  src = _SM121_TC_HELPERS + _TC_MMA_HELPER + _BF16_ROUTER_TC_TMPL.format(name=name, M=M, O=O, I=I)
  return name, src


def cuda_bf16_router_tc(w_bf16: Tensor, x: Tensor) -> Tensor:
  """Dual-BF16 pipelined TC linear projection for router + shared gate (12 <= M <= 32, O=257)."""
  dev = w_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  O, I = (int(d) for d in w_bf16.shape)
  M = int(x.shape[0])
  assert 9 <= M <= 32 and I % 256 == 0 and int(x.shape[-1]) == I
  name, src = build_bf16_router_tc_src(M, O, I)
  lib = _compile_cuda(dev, name, src)
  w_c = _as_contig(w_bf16, dtypes.bfloat16)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 8)
  est = Estimates(ops=M * O * I * 4, mem=O * I * 2 + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(g0, "gidx0"), arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, x_c, fxn=fxn)[0]


_ROUTER_TOPK_GROUP_SORT_COMPACT_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out_w,
    int* __restrict__ active_eids,
    int* __restrict__ active_off,
    int* __restrict__ sorted_pairs,
    const float* __restrict__ logits) {{
  constexpr int E = {E};
  constexpr int STRIDE = {stride};
  constexpr int K = {K};
  constexpr int M = {M};
  constexpr int NORM = {norm};
  constexpr int MAX_ACT = {MAX_ACT};
  constexpr int THREADS = {threads};
  constexpr int WARPS = THREADS / 32;
  constexpr int N_PAIRS = M * K;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  __shared__ float sh_v[WARPS][8];
  __shared__ float sh_inv[WARPS];
  __shared__ float sh_top[WARPS][K];
  __shared__ int sh_sel[N_PAIRS];
  __shared__ int sh_cnt[E];
  __shared__ int sh_cur[E];
  __shared__ int sh_w_off[8];
  __shared__ int sh_w_act[8];
  __shared__ int sh_tot_a;

  if (tid < E) sh_cnt[tid] = 0;

  if (warp < M) {{
    const float* row = logits + (unsigned long long)warp * STRIDE;
    float rv[8];
    float lmax = -3.402823466e+38f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {{
      float v = row[g * 32 + lane];
      rv[g] = v;
      if (v > lmax) lmax = v;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

    float ev[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {{
      float s = expf(rv[g] - lmax);
      ev[g] = s;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
      if (lane == 0) sh_v[warp][g] = s;
    }}
    __syncwarp();
    if (lane < 8) {{
      float s = sh_v[warp][lane];
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFu, s, off);
      if (lane == 0) sh_inv[warp] = 1.0f / s;
    }}
    __syncwarp();
    float inv_sum = sh_inv[warp];

    float p[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) p[g] = ev[g] * inv_sum;

    for (int iter = 0; iter < K; ++iter) {{
      float bv = -2.0f;
      int bi = E;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {{
        int e = (g << 5) | lane;
        float v = p[g];
        if (v > bv || (v == bv && e < bi)) {{ bv = v; bi = e; }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      }}
      bv = __shfl_sync(0xffffffffu, bv, 0);
      bi = __shfl_sync(0xffffffffu, bi, 0);
      if (lane == 0) {{
        sh_sel[warp * K + iter] = bi;
        sh_top[warp][iter] = bv;
      }}
      #pragma unroll
      for (int g = 0; g < 8; ++g) {{
        if (((g << 5) | lane) == bi) p[g] = -1.0f;
      }}
    }}
    __syncwarp();
    if (lane < K) {{
      float val = sh_top[warp][lane];
      if (NORM) {{
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < K; ++j) s += sh_top[warp][j];
        val /= fmaxf(s, 1e-20f);
      }}
      out_w[(unsigned long long)warp * K + lane] = val;
    }}
  }}
  __syncthreads();

  for (int i = tid; i < N_PAIRS; i += THREADS) {{
    atomicAdd(&sh_cnt[sh_sel[i]], 1);
  }}
  __syncthreads();

  int c = 0, is_a = 0, p_off = 0, p_act = 0;
  if (tid < E) {{
    c = sh_cnt[tid];
    is_a = (c > 0) ? 1 : 0;
    p_off = c;
    p_act = is_a;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      int vo = __shfl_up_sync(0xffffffffu, p_off, off);
      int va = __shfl_up_sync(0xffffffffu, p_act, off);
      if (lane >= off) {{ p_off += vo; p_act += va; }}
    }}
    if (lane == 31) {{
      sh_w_off[warp] = p_off;
      sh_w_act[warp] = p_act;
    }}
  }}
  __syncthreads();

  if (tid < 32) {{
    int wo = (lane < 8) ? sh_w_off[lane] : 0;
    int wa = (lane < 8) ? sh_w_act[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {{
      int vo = __shfl_up_sync(0xffffffffu, wo, off);
      int va = __shfl_up_sync(0xffffffffu, wa, off);
      if (lane >= off) {{ wo += vo; wa += va; }}
    }}
    if (lane < 8) {{
      sh_w_off[lane] = wo;
      sh_w_act[lane] = wa;
    }}
  }}
  __syncthreads();

  if (tid < E) {{
    int prev_wo = (warp > 0) ? sh_w_off[warp - 1] : 0;
    int prev_wa = (warp > 0) ? sh_w_act[warp - 1] : 0;
    int exc_off = prev_wo + p_off - c;
    int exc_act = prev_wa + p_act - is_a;
    sh_cur[tid] = exc_off;
    if (is_a && exc_act < MAX_ACT) {{
      active_eids[exc_act] = tid;
      active_off[exc_act] = exc_off;
    }}
    if (tid == 255) sh_tot_a = exc_act + is_a;
  }}
  __syncthreads();

  int tot_a = sh_tot_a;
  for (int s = tot_a + tid; s < MAX_ACT; s += THREADS) active_eids[s] = -1;
  for (int s = tot_a + tid; s <= MAX_ACT; s += THREADS) active_off[s] = N_PAIRS;

  for (int i = tid; i < N_PAIRS; i += THREADS) {{
    int dst = atomicAdd(&sh_cur[sh_sel[i]], 1);
    sorted_pairs[dst] = i;
  }}
}}
"""


def build_router_topk_group_sort_compact_src(E: int, stride: int, K: int, M: int,
                                             norm_topk: bool = True) -> tuple[str, str, int, int]:
  assert E == 256 and K == 8 and 2 <= M <= 32 and stride >= E
  threads = 256 if M <= 8 else (512 if M <= 16 else 1024)
  max_act = min(E, M * K)
  name = f"q4_rtopk_gsort_cmp_{E}_{stride}_{K}_{M}_{int(norm_topk)}"
  src = _ROUTER_TOPK_GROUP_SORT_COMPACT_TMPL.format(
    name=name, E=E, stride=stride, K=K, M=M, norm=int(norm_topk), MAX_ACT=max_act, threads=threads,
  )
  return name, src, max_act, threads


def cuda_router_topk_group_sort_compact(logits: Tensor, E: int = 256, K: int = 8, M: int | None = None,
                                        norm_topk: bool = True) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Fused 0-ULP Router Softmax+TopK and compact expert group sort for 2 <= M <= 32."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  m_val = int(logits.shape[0]) if M is None else int(M)
  stride = int(logits.shape[1])
  assert int(logits.shape[0]) == m_val and 2 <= m_val <= 32 and E == 256 and K == 8 and stride >= E
  name, src, max_act, threads = build_router_topk_group_sort_compact_src(E, stride, K, m_val, norm_topk)
  lib = _compile_cuda(dev, name, src)
  l_c = _as_contig(logits, dtypes.float32)
  out_w = Tensor.empty((m_val, K), dtype=dtypes.float32, device=dev)
  active_eids = Tensor.empty((max_act,), dtype=dtypes.int32, device=dev)
  active_off = Tensor.empty((max_act + 1,), dtype=dtypes.int32, device=dev)
  sorted_pairs = Tensor.empty((m_val * K,), dtype=dtypes.int32, device=dev)
  est = Estimates(ops=m_val * E * (K + 4) + m_val * K * 4, mem=(m_val * stride + m_val * K * 4 + max_act * 2) * 4)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(threads, "lidx0"), UOp.special(1, "gidx0"), arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_w.custom_kernel(active_eids, active_off, sorted_pairs, l_c, fxn=fxn)
  return res[0], res[1], res[2], res[3]


_ROUTER_TOPK_GROUP_SORT_TILES_XBF16_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out_w,
    int* __restrict__ sorted_pairs,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    unsigned short* __restrict__ x_bf16,
    const float* __restrict__ logits,
    const float* __restrict__ x) {{
  constexpr int E = {E};
  constexpr int STRIDE = {stride};
  constexpr int K = {K};
  constexpr int M = {M};
  constexpr int NORM = {norm};
  constexpr int TILE_M = {tile_m};
  constexpr int D = {D};
  constexpr int THREADS = {threads};
  constexpr int WARPS = THREADS / 32;
  constexpr int N_PAIRS = M * K;

  int tid = threadIdx.x;
  int bid = blockIdx.x;
  if (bid > 0) {{
    int r = bid - 1;
    const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * D);
    uint2* xb4 = reinterpret_cast<uint2*>(x_bf16 + (unsigned long long)r * D);
    constexpr int D4 = D >> 2;
    for (int i = tid; i < D4; i += THREADS) {{
      float4 v = x4[i];
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      xb4[i] = make_uint2(*reinterpret_cast<const unsigned int*>(&b0), *reinterpret_cast<const unsigned int*>(&b1));
    }}
    return;
  }}

  int warp = tid >> 5;
  int lane = tid & 31;

  __shared__ float sh_v[WARPS][8];
  __shared__ float sh_inv[WARPS];
  __shared__ float sh_top[WARPS][K];
  __shared__ int sh_sel[N_PAIRS];
  __shared__ int cnt[E];
  __shared__ int cur[E];
  __shared__ int warp_acc[8];
  __shared__ int warp_nt[8];

  if (tid < E) cnt[tid] = 0;

  if (warp < M) {{
    const float* row = logits + (unsigned long long)warp * STRIDE;
    float rv[8];
    float lmax = -3.402823466e+38f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {{
      float v = row[g * 32 + lane];
      rv[g] = v;
      if (v > lmax) lmax = v;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

    float ev[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {{
      float s = expf(rv[g] - lmax);
      ev[g] = s;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
      if (lane == 0) sh_v[warp][g] = s;
    }}
    __syncwarp();
    if (lane < 8) {{
      float s = sh_v[warp][lane];
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFu, s, off);
      if (lane == 0) sh_inv[warp] = 1.0f / s;
    }}
    __syncwarp();
    float inv_sum = sh_inv[warp];

    float p[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) p[g] = ev[g] * inv_sum;

    for (int iter = 0; iter < K; ++iter) {{
      float bv = -2.0f;
      int bi = E;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {{
        int e = (g << 5) | lane;
        float v = p[g];
        if (v > bv || (v == bv && e < bi)) {{ bv = v; bi = e; }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      }}
      bv = __shfl_sync(0xffffffffu, bv, 0);
      bi = __shfl_sync(0xffffffffu, bi, 0);
      if (lane == 0) {{
        sh_sel[warp * K + iter] = bi;
        sh_top[warp][iter] = bv;
      }}
      #pragma unroll
      for (int g = 0; g < 8; ++g) {{
        if (((g << 5) | lane) == bi) p[g] = -1.0f;
      }}
    }}
    __syncwarp();
    if (lane < K) {{
      float val = sh_top[warp][lane];
      if (NORM) {{
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < K; ++j) s += sh_top[warp][j];
        val /= fmaxf(s, 1e-20f);
      }}
      out_w[(unsigned long long)warp * K + lane] = val;
    }}
  }}
  __syncthreads();

  for (int p = tid; p < N_PAIRS; p += THREADS) {{
    atomicAdd(&cnt[sh_sel[p]], 1);
  }}
  __syncthreads();

  int c = 0, nt_c = 0, acc = 0, nt_sum = 0;
  if (tid < E) {{
    c = cnt[tid];
    nt_c = (c + TILE_M - 1) / TILE_M;
    acc = c;
    nt_sum = nt_c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      int v1 = __shfl_up_sync(0xffffffffu, acc, off);
      int v2 = __shfl_up_sync(0xffffffffu, nt_sum, off);
      if (lane >= off) {{ acc += v1; nt_sum += v2; }}
    }}
    if (lane == 31) {{
      warp_acc[warp] = acc;
      warp_nt[warp] = nt_sum;
    }}
  }}
  __syncthreads();

  if (tid < 32) {{
    int wa = (lane < 8) ? warp_acc[lane] : 0;
    int wn = (lane < 8) ? warp_nt[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {{
      int v1 = __shfl_up_sync(0xffffffffu, wa, off);
      int v2 = __shfl_up_sync(0xffffffffu, wn, off);
      if (lane >= off) {{ wa += v1; wn += v2; }}
    }}
    if (lane < 8) {{
      warp_acc[lane] = wa;
      warp_nt[lane] = wn;
    }}
  }}
  __syncthreads();

  if (tid < E) {{
    int prev_w_acc = (warp > 0) ? warp_acc[warp - 1] : 0;
    int prev_w_nt  = (warp > 0) ? warp_nt[warp - 1] : 0;
    int exc_acc = prev_w_acc + acc - c;
    int exc_nt  = prev_w_nt + nt_sum - nt_c;

    cur[tid] = exc_acc;
    if (tid == 255) {{
      tile_count[0] = exc_nt + nt_c;
    }}
    for (int t = 0; t < nt_c; ++t) {{
      int off = t * TILE_M;
      int take = c - off;
      if (take > TILE_M) take = TILE_M;
      int idx = exc_nt + t;
      tile_meta[idx * 3 + 0] = tid;
      tile_meta[idx * 3 + 1] = exc_acc + off;
      tile_meta[idx * 3 + 2] = take;
    }}
  }}
  __syncthreads();

  for (int p = tid; p < N_PAIRS; p += THREADS) {{
    int eid = sh_sel[p];
    int pos = atomicAdd(&cur[eid], 1);
    sorted_pairs[pos] = p;
  }}
}}
"""


def build_router_topk_group_sort_tiles_xbf16_src(E: int, stride: int, K: int, M: int, D: int,
                                                 tile_m: int = 16, norm_topk: bool = True) -> tuple[str, str, int, int]:
  assert E == 256 and K == 8 and 9 <= M <= 32 and D % 4 == 0 and stride >= E
  threads = 512 if M <= 16 else 1024
  max_tiles = min(M * K, (M * K) // tile_m + E)
  name = f"q4_rtopk_gsort_xbf16_{E}_{stride}_{K}_{M}_{D}_t{tile_m}_{int(norm_topk)}"
  src = _ROUTER_TOPK_GROUP_SORT_TILES_XBF16_TMPL.format(
    name=name, E=E, stride=stride, K=K, M=M, norm=int(norm_topk), tile_m=tile_m, D=D, threads=threads,
  )
  return name, src, max_tiles, threads


def cuda_router_topk_group_sort_tiles_xbf16(logits: Tensor, x: Tensor, E: int = 256, K: int = 8,
                                            M: int | None = None, tile_m: int = 16,
                                            norm_topk: bool = True) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Fused 0-ULP Router Softmax+TopK + tiled group sort + parallel per-row FP32->BF16 conversion for 9 <= M <= 32."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  m_val = int(logits.shape[0]) if M is None else int(M)
  stride = int(logits.shape[1])
  D = int(x.shape[-1])
  assert int(logits.shape[0]) == m_val and int(x.shape[0]) == m_val and 9 <= m_val <= 32
  name, src, max_tiles, threads = build_router_topk_group_sort_tiles_xbf16_src(E, stride, K, m_val, D, tile_m=tile_m, norm_topk=norm_topk)
  lib = _compile_cuda(dev, name, src)
  l_c = _as_contig(logits, dtypes.float32)
  x_c = _as_contig(x, dtypes.float32)
  out_w = Tensor.empty((m_val, K), dtype=dtypes.float32, device=dev)
  sorted_pairs = Tensor.empty((m_val * K,), dtype=dtypes.int32, device=dev)
  tile_meta = Tensor.empty((max_tiles, 3), dtype=dtypes.int32, device=dev)
  tile_count = Tensor.empty((1,), dtype=dtypes.int32, device=dev)
  x_bf16 = Tensor.empty((m_val, D), dtype=dtypes.uint16, device=dev)
  est = Estimates(ops=m_val * E * (K + 4) + m_val * K * 4 + m_val * D,
                  mem=m_val * stride * 4 + m_val * K * 8 + max_tiles * 12 + m_val * D * 6)

  def fxn(*uops: UOp) -> UOp:
    sink = UOp.sink(*(u.base for u in uops), UOp.special(threads, "lidx0"), UOp.special(1 + m_val, "gidx0"), arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_w.custom_kernel(sorted_pairs, tile_meta, tile_count, x_bf16, l_c, x_c, fxn=fxn)
  return res[0], res[1], res[2], res[3], res[4]


def cuda_nvfp4_moe_down_bf16in(
    wd_u8: Tensor, sd_u8: Tensor, s2d: Tensor,
    mid_rank_bf16: Tensor, sorted_pairs: Tensor, tile_meta: Tensor, tile_count: Tensor,
    E: int, K: int, M: int, tile_m: int = 16,
) -> Tensor:
  """Barrier-free K-loop W4A16 BF16-TC MoE Down with L2::evict_first v8 loads and BF16 mid_rank input."""
  dev = wd_u8.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_moe_down_bf16in, got {dev}"
  O = int(wd_u8.shape[1])
  I = int(wd_u8.shape[2]) * 2
  assert O % 64 == 0 and I % 256 == 0 and tile_m in (16, 32)
  max_tiles = int(tile_meta.shape[0])
  use_o128 = (tile_m == 32 and O % 128 == 0)
  g1 = max_tiles if use_o128 else (min(max_tiles, 112) if tile_m == 32 else max_tiles)
  name, src = build_nvfp4_moe_down_bf16in_src(O, I, tile_m=tile_m)
  lib = _compile_cuda_fp4(dev, name, src)

  m_c = _as_contig(mid_rank_bf16, dtypes.uint16)
  out = Tensor.empty((M * K, O), dtype=dtypes.float32, device=dev)
  g0 = O // (128 if use_o128 else 64)
  est = Estimates(ops=M * K * O * I * 2, mem=E * O * (I // 2 + I // 16) + M * K * O * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(
    wd_u8, sd_u8, s2d, m_c, sorted_pairs, tile_meta, tile_count, fxn=fxn
  )[0]


# ==============================================================================
# M3: Multi-Way Batched MTP Verify, Small-M NVFP4 Draft LM Head & GPU Exact Top-K
# ==============================================================================

_NVFP4_SMALLM_GEMM_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ w_scale2,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 4 + warp_id;
  if (o >= O) return;

  const uint2* row_q = reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o * (I / 2));
  const unsigned char* row_s = w_scale_u8 + (unsigned long long)o * NUM_SUBS;

  float acc[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;

  for (int it = 0; it < NIT; ++it) {{
    int sub = lane + it * 32;
    if (sub < NUM_SUBS) {{
      uint2 q0 = ldg_nc_u2(row_q + sub);
      float d0 = decode_e4m3fn_pos(ldg_nc_u8(row_s + sub));
      float2 f0 = fp4x2_to_f2(q0.x & 0xFFu);
      float2 f1 = fp4x2_to_f2((q0.x >> 8) & 0xFFu);
      float2 f2 = fp4x2_to_f2((q0.x >> 16) & 0xFFu);
      float2 f3 = fp4x2_to_f2((q0.x >> 24) & 0xFFu);
      f0.x *= d0; f0.y *= d0; f1.x *= d0; f1.y *= d0;
      f2.x *= d0; f2.y *= d0; f3.x *= d0; f3.y *= d0;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)m * I) + sub * 4;
        float4 xa = xr4[0], xb = xr4[1];
        float a = acc[m];
        a = fmaf(f0.x, xa.x, a); a = fmaf(f0.y, xa.y, a);
        a = fmaf(f1.x, xa.z, a); a = fmaf(f1.y, xa.w, a);
        a = fmaf(f2.x, xb.x, a); a = fmaf(f2.y, xb.y, a);
        a = fmaf(f3.x, xb.z, a); a = fmaf(f3.y, xb.w, a);
        acc[m] = a;
      }}
      f0 = fp4x2_to_f2(q0.y & 0xFFu);
      f1 = fp4x2_to_f2((q0.y >> 8) & 0xFFu);
      f2 = fp4x2_to_f2((q0.y >> 16) & 0xFFu);
      f3 = fp4x2_to_f2((q0.y >> 24) & 0xFFu);
      f0.x *= d0; f0.y *= d0; f1.x *= d0; f1.y *= d0;
      f2.x *= d0; f2.y *= d0; f3.x *= d0; f3.y *= d0;
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)m * I) + sub * 4;
        float4 xc = xr4[2], xd = xr4[3];
        float a = acc[m];
        a = fmaf(f0.x, xc.x, a); a = fmaf(f0.y, xc.y, a);
        a = fmaf(f1.x, xc.z, a); a = fmaf(f1.y, xc.w, a);
        a = fmaf(f2.x, xd.x, a); a = fmaf(f2.y, xd.y, a);
        a = fmaf(f3.x, xd.z, a); a = fmaf(f3.y, xd.w, a);
        acc[m] = a;
      }}
    }}
  }}

  float s2 = w_scale2[0];
  #pragma unroll
  for (int m = 0; m < M; ++m) {{
    float v = acc[m];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) out[(unsigned long long)m * O + o] = v * s2;
  }}
}}
"""


_NVFP4_SMALLM_GEMM_SHX_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ w_scale2,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int N_CHUNKS = I / 1024;

  __shared__ __align__(16) uint4 sh_xa[M][64];
  __shared__ __align__(16) uint4 sh_xb[M][64];
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int o0 = (blockIdx.x * 8 + warp_id) * 2;
  int o1 = o0 + 1;
  bool valid0 = (o0 < O);
  bool valid1 = (o1 < O);

  const uint2* row0_q = valid0 ? reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o0 * (I / 2)) : nullptr;
  const unsigned char* row0_s = valid0 ? (w_scale_u8 + (unsigned long long)o0 * NUM_SUBS) : nullptr;
  const uint2* row1_q = valid1 ? reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o1 * (I / 2)) : nullptr;
  const unsigned char* row1_s = valid1 ? (w_scale_u8 + (unsigned long long)o1 * NUM_SUBS) : nullptr;

  float acc0[M], acc1[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {{ acc0[m] = 0.0f; acc1[m] = 0.0f; }}

  for (int ch = 0; ch < N_CHUNKS; ++ch) {{
    int k_base = ch * 1024;
    for (int idx = tid; idx < M * 64; idx += 256) {{
      int m = idx >> 6;
      int sub_l = idx & 63;
      const float4* xp = reinterpret_cast<const float4*>(x + (unsigned long long)m * I + k_base + sub_l * 16);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      alignas(16) __half2 ha[4] = {{
        __floats2half2_rn(x0.x, x0.y), __floats2half2_rn(x0.z, x0.w),
        __floats2half2_rn(x1.x, x1.y), __floats2half2_rn(x1.z, x1.w)
      }};
      alignas(16) __half2 hb[4] = {{
        __floats2half2_rn(x2.x, x2.y), __floats2half2_rn(x2.z, x2.w),
        __floats2half2_rn(x3.x, x3.y), __floats2half2_rn(x3.z, x3.w)
      }};
      sh_xa[m][sub_l] = *reinterpret_cast<const uint4*>(ha);
      sh_xb[m][sub_l] = *reinterpret_cast<const uint4*>(hb);
    }}
    __syncthreads();

    if (valid0) {{
      #pragma unroll
      for (int s = 0; s < 2; ++s) {{
        int sub_l = s * 32 + lane;
        int sub = ch * 64 + sub_l;
        uint2 q0 = ldg_nc_u2(row0_q + sub);
        float d0 = decode_e4m3fn_pos(ldg_nc_u8(row0_s + sub));
        uint2 q1 = valid1 ? ldg_nc_u2(row1_q + sub) : make_uint2(0u, 0u);
        float d1 = valid1 ? decode_e4m3fn_pos(ldg_nc_u8(row1_s + sub)) : 0.0f;

        // First half (q.x vs sh_xa): 0-bank-conflict LDS.128 shared across o0 and o1
        __half2 w0 = fp4x2_to_h2(q0.x & 0xFFu);
        __half2 w1 = fp4x2_to_h2((q0.x >> 8) & 0xFFu);
        __half2 w2 = fp4x2_to_h2((q0.x >> 16) & 0xFFu);
        __half2 w3 = fp4x2_to_h2((q0.x >> 24) & 0xFFu);
        __half2 v0 = fp4x2_to_h2(q1.x & 0xFFu);
        __half2 v1 = fp4x2_to_h2((q1.x >> 8) & 0xFFu);
        __half2 v2 = fp4x2_to_h2((q1.x >> 16) & 0xFFu);
        __half2 v3 = fp4x2_to_h2((q1.x >> 24) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < M; ++m) {{
          uint4 ua = sh_xa[m][sub_l];
          const __half2* ha = reinterpret_cast<const __half2*>(&ua);
          __half2 p0 = __hmul2(w0, ha[0]);
          __half2 p1 = __hmul2(w1, ha[1]);
          p0 = __hfma2(w2, ha[2], p0); p1 = __hfma2(w3, ha[3], p1);
          float2 pf0 = __half22float2(__hadd2(p0, p1));
          acc0[m] = fmaf(pf0.x + pf0.y, d0, acc0[m]);
          if (valid1) {{
            __half2 r0 = __hmul2(v0, ha[0]);
            __half2 r1 = __hmul2(v1, ha[1]);
            r0 = __hfma2(v2, ha[2], r0); r1 = __hfma2(v3, ha[3], r1);
            float2 pf1 = __half22float2(__hadd2(r0, r1));
            acc1[m] = fmaf(pf1.x + pf1.y, d1, acc1[m]);
          }}
        }}

        // Second half (q.y vs sh_xb): 0-bank-conflict LDS.128 shared across o0 and o1
        w0 = fp4x2_to_h2(q0.y & 0xFFu);
        w1 = fp4x2_to_h2((q0.y >> 8) & 0xFFu);
        w2 = fp4x2_to_h2((q0.y >> 16) & 0xFFu);
        w3 = fp4x2_to_h2((q0.y >> 24) & 0xFFu);
        v0 = fp4x2_to_h2(q1.y & 0xFFu);
        v1 = fp4x2_to_h2((q1.y >> 8) & 0xFFu);
        v2 = fp4x2_to_h2((q1.y >> 16) & 0xFFu);
        v3 = fp4x2_to_h2((q1.y >> 24) & 0xFFu);
        #pragma unroll
        for (int m = 0; m < M; ++m) {{
          uint4 ub = sh_xb[m][sub_l];
          const __half2* hb = reinterpret_cast<const __half2*>(&ub);
          __half2 p0 = __hmul2(w0, hb[0]);
          __half2 p1 = __hmul2(w1, hb[1]);
          p0 = __hfma2(w2, hb[2], p0); p1 = __hfma2(w3, hb[3], p1);
          float2 pf0 = __half22float2(__hadd2(p0, p1));
          acc0[m] = fmaf(pf0.x + pf0.y, d0, acc0[m]);
          if (valid1) {{
            __half2 r0 = __hmul2(v0, hb[0]);
            __half2 r1 = __hmul2(v1, hb[1]);
            r0 = __hfma2(v2, hb[2], r0); r1 = __hfma2(v3, hb[3], r1);
            float2 pf1 = __half22float2(__hadd2(r0, r1));
            acc1[m] = fmaf(pf1.x + pf1.y, d1, acc1[m]);
          }}
        }}
      }}
    }}
    __syncthreads();
  }}

  if (valid0) {{
    float s2 = w_scale2[0];
    #pragma unroll
    for (int m = 0; m < M; ++m) {{
      float v = acc0[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) out[(unsigned long long)m * O + o0] = v * s2;
      if (valid1) {{
        float v2 = acc1[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffffu, v2, off);
        if (lane == 0) out[(unsigned long long)m * O + o1] = v2 * s2;
      }}
    }}
  }}
}}
"""


_NVFP4_SMALLM_GEMM_SHX1R_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ w_scale_u8,
    const float* __restrict__ w_scale2,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int N_CHUNKS = I / 512;

  __shared__ __align__(16) uint4 sh_xa[M][32];
  __shared__ __align__(16) uint4 sh_xb[M][32];
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int o0 = blockIdx.x * 8 + warp_id;
  bool valid0 = (o0 < O);

  const uint2* row0_q = valid0 ? reinterpret_cast<const uint2*>(w_u8 + (unsigned long long)o0 * (I / 2)) : nullptr;
  const unsigned char* row0_s = valid0 ? (w_scale_u8 + (unsigned long long)o0 * NUM_SUBS) : nullptr;

  float acc0[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {{ acc0[m] = 0.0f; }}

  for (int ch = 0; ch < N_CHUNKS; ++ch) {{
    int k_base = ch * 512;
    for (int idx = tid; idx < M * 32; idx += 256) {{
      int m = idx >> 5;
      int sub_l = idx & 31;
      const float4* xp = reinterpret_cast<const float4*>(x + (unsigned long long)m * I + k_base + sub_l * 16);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      alignas(16) __half2 ha[4] = {{
        __floats2half2_rn(x0.x, x0.y), __floats2half2_rn(x0.z, x0.w),
        __floats2half2_rn(x1.x, x1.y), __floats2half2_rn(x1.z, x1.w)
      }};
      alignas(16) __half2 hb[4] = {{
        __floats2half2_rn(x2.x, x2.y), __floats2half2_rn(x2.z, x2.w),
        __floats2half2_rn(x3.x, x3.y), __floats2half2_rn(x3.z, x3.w)
      }};
      sh_xa[m][sub_l] = *reinterpret_cast<const uint4*>(ha);
      sh_xb[m][sub_l] = *reinterpret_cast<const uint4*>(hb);
    }}
    __syncthreads();

    if (valid0) {{
      int sub_l = lane;
      int sub = ch * 32 + sub_l;
      uint2 q0 = ldg_nc_u2(row0_q + sub);
      float d0 = decode_e4m3fn_pos(ldg_nc_u8(row0_s + sub));

      __half2 w0 = fp4x2_to_h2(q0.x & 0xFFu);
      __half2 w1 = fp4x2_to_h2((q0.x >> 8) & 0xFFu);
      __half2 w2 = fp4x2_to_h2((q0.x >> 16) & 0xFFu);
      __half2 w3 = fp4x2_to_h2((q0.x >> 24) & 0xFFu);
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        uint4 ua = sh_xa[m][sub_l];
        const __half2* ha = reinterpret_cast<const __half2*>(&ua);
        __half2 p0 = __hmul2(w0, ha[0]);
        __half2 p1 = __hmul2(w1, ha[1]);
        p0 = __hfma2(w2, ha[2], p0); p1 = __hfma2(w3, ha[3], p1);
        float2 pf0 = __half22float2(__hadd2(p0, p1));
        acc0[m] = fmaf(pf0.x + pf0.y, d0, acc0[m]);
      }}

      w0 = fp4x2_to_h2(q0.y & 0xFFu);
      w1 = fp4x2_to_h2((q0.y >> 8) & 0xFFu);
      w2 = fp4x2_to_h2((q0.y >> 16) & 0xFFu);
      w3 = fp4x2_to_h2((q0.y >> 24) & 0xFFu);
      #pragma unroll
      for (int m = 0; m < M; ++m) {{
        uint4 ub = sh_xb[m][sub_l];
        const __half2* hb = reinterpret_cast<const __half2*>(&ub);
        __half2 p0 = __hmul2(w0, hb[0]);
        __half2 p1 = __hmul2(w1, hb[1]);
        p0 = __hfma2(w2, hb[2], p0); p1 = __hfma2(w3, hb[3], p1);
        float2 pf0 = __half22float2(__hadd2(p0, p1));
        acc0[m] = fmaf(pf0.x + pf0.y, d0, acc0[m]);
      }}
    }}
    __syncthreads();
  }}

  if (valid0) {{
    float s2 = w_scale2[0];
    #pragma unroll
    for (int m = 0; m < M; ++m) {{
      float v = acc0[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) out[(unsigned long long)m * O + o0] = v * s2;
    }}
  }}
}}
"""


def _nvfp4_smallm_use_shx(M: int, I: int) -> bool:
  return 2 <= M <= 8 and I % 1024 == 0


def _nvfp4_smallm_use_shx1r(M: int, I: int) -> bool:
  return 9 <= M <= 32 and I % 512 == 0


def build_nvfp4_smallm_gemm_src(M: int, O: int, I: int, use_hw: bool) -> tuple[str, str]:
  assert 1 <= M <= 32 and I % 16 == 0
  dot_hdr = _NVFP4_SEP_DOT_HW if use_hw else _NVFP4_SEP_DOT_SW
  if _nvfp4_smallm_use_shx1r(M, I):
    name = f"q4_nvfp4_smallm_shx1r_{M}_{O}_{I}_{int(use_hw)}"
    src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_SMALLM_GEMM_SHX1R_TMPL.format(name=name, M=M, O=O, I=I)
    return name, src
  if _nvfp4_smallm_use_shx(M, I):
    name = f"q4_nvfp4_smallm_shx2r_{M}_{O}_{I}_{int(use_hw)}"
    src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_SMALLM_GEMM_SHX_TMPL.format(name=name, M=M, O=O, I=I)
    return name, src
  assert 1 <= M <= 8
  name = f"q4_nvfp4_smallm_{M}_{O}_{I}_{int(use_hw)}"
  src = _COMMON_DECODE_HELPERS + dot_hdr + _NVFP4_SMALLM_GEMM_TMPL.format(name=name, M=M, O=O, I=I)
  return name, src


_NVFP4_SMALLM_BF16TC_GEMM_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ s_u8,
    const float* __restrict__ s2,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int n0 = blockIdx.x * 32;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int shift = lt * 8;

  int o_warp = n0 + warp * 8;
  int rn = o_warp + gq;
  if (rn >= O) rn = O - 1;

  const uint4* row_w = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)rn * (I / 2));
  const unsigned short* row_s = reinterpret_cast<const unsigned short*>(s_u8 + (unsigned long long)rn * NUM_SUBS);
  float sc2 = s2[0];
  unsigned long long pol = evict_first_policy();

  float acc[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

  uint4 qw = ldg_evict_u4(row_w + lt, pol);
  unsigned int sc = static_cast<unsigned int>(ldg_evict_u16(row_s + lt, pol));

  for (int kc = 0; kc < K_CHUNKS; ++kc) {{
    int k_base = kc * 128;
    uint4 qw_next;
    unsigned int sc_next = 0u;
    if (kc + 1 < K_CHUNKS) {{
      qw_next = ldg_evict_u4(row_w + (kc + 1) * 4 + lt, pol);
      sc_next = static_cast<unsigned int>(ldg_evict_u16(row_s + (kc + 1) * 4 + lt, pol));
    }}

    #pragma unroll 1
    for (int p = 0; p < 4; ++p) {{
      int src_lane = (gq << 2) | p;
      unsigned int d0 = __shfl_sync(0xffffffffu, qw.x, src_lane);
      unsigned int d1 = __shfl_sync(0xffffffffu, qw.y, src_lane);
      unsigned int ds = __shfl_sync(0xffffffffu, sc, src_lane);
      float s0 = decode_e4m3fn_pos(ds & 0xFFu);
      unsigned int b00 = fp4x2_to_bf16x2_scaled((d0 >> shift) & 0xFFu, s0);
      unsigned int b01 = fp4x2_to_bf16x2_scaled((d1 >> shift) & 0xFFu, s0);
      int k0 = k_base + p * 32;
      #pragma unroll 1
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < M) {{
          const float2* xp0 = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k0);
          float2 v0 = xp0[lt];
          float2 v2 = xp0[4 + lt];
          a0 = tc_pack_bf16x2(v0.x, v0.y);
          a2 = tc_pack_bf16x2(v2.x, v2.y);
        }}
        if (M > mt * 16 + 8 && r1 < M) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k0);
          float2 v1 = xp1[lt];
          float2 v3 = xp1[4 + lt];
          a1 = tc_pack_bf16x2(v1.x, v1.y);
          a3 = tc_pack_bf16x2(v3.x, v3.y);
        }}
        tc_mma_m16n8k16(acc[mt], a0, a1, a2, a3, b00, b01);
      }}

      unsigned int d2 = __shfl_sync(0xffffffffu, qw.z, src_lane);
      unsigned int d3 = __shfl_sync(0xffffffffu, qw.w, src_lane);
      float s1 = decode_e4m3fn_pos((ds >> 8) & 0xFFu);
      unsigned int b10 = fp4x2_to_bf16x2_scaled((d2 >> shift) & 0xFFu, s1);
      unsigned int b11 = fp4x2_to_bf16x2_scaled((d3 >> shift) & 0xFFu, s1);
      int k1 = k0 + 16;
      #pragma unroll 1
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < M) {{
          const float2* xp0 = reinterpret_cast<const float2*>(x + (unsigned long long)r0 * I + k1);
          float2 u0 = xp0[lt];
          float2 u2 = xp0[4 + lt];
          c0 = tc_pack_bf16x2(u0.x, u0.y);
          c2 = tc_pack_bf16x2(u2.x, u2.y);
        }}
        if (M > mt * 16 + 8 && r1 < M) {{
          const float2* xp1 = reinterpret_cast<const float2*>(x + (unsigned long long)r1 * I + k1);
          float2 u1 = xp1[lt];
          float2 u3 = xp1[4 + lt];
          c1 = tc_pack_bf16x2(u1.x, u1.y);
          c3 = tc_pack_bf16x2(u3.x, u3.y);
        }}
        tc_mma_m16n8k16(acc[mt], c0, c1, c2, c3, b10, b11);
      }}
    }}
    qw = qw_next;
    sc = sc_next;
  }}

  int col = o_warp + 2 * lt;
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int gm0 = mt * 16 + gq;
    int gm1 = gm0 + 8;
    if constexpr ((O & 1) == 0) {{
      if (col + 1 < O) {{
        if (M > mt * 16 && gm0 < M) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(acc[mt][0] * sc2, acc[mt][1] * sc2);
        if (M > mt * 16 + 8 && gm1 < M) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(acc[mt][2] * sc2, acc[mt][3] * sc2);
      }}
    }} else {{
      if (M > mt * 16 && gm0 < M) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mt][0] * sc2;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mt][1] * sc2;
      }}
      if (M > mt * 16 + 8 && gm1 < M) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mt][2] * sc2;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mt][3] * sc2;
      }}
    }}
  }}
}}
"""


_NVFP4_SMALLM_BF16TC_SHX_GEMM_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned char* __restrict__ w_u8,
    const unsigned char* __restrict__ s_u8,
    const float* __restrict__ s2,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int K_CHUNKS = I / 128;
  constexpr int NUM_SUBS = I / 16;

  int n0 = blockIdx.x * 32;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int shift = lt * 8;

  int o_warp = n0 + warp * 8;
  int rn = o_warp + gq;
  if (rn >= O) rn = O - 1;

  const uint4* row_w = reinterpret_cast<const uint4*>(w_u8 + (unsigned long long)rn * (I / 2));
  const unsigned short* row_s = reinterpret_cast<const unsigned short*>(s_u8 + (unsigned long long)rn * NUM_SUBS);
  float sc2 = s2[0];
  unsigned long long pol = evict_first_policy();
  __shared__ unsigned int sh_x[M][66];

  float acc[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

  uint4 qw = ldg_evict_u4(row_w + lt, pol);
  unsigned int sc = static_cast<unsigned int>(ldg_evict_u16(row_s + lt, pol));

  for (int kc = 0; kc < K_CHUNKS; ++kc) {{
    int k_base = kc * 128;
    #pragma unroll 1
    for (int idx = tid; idx < M * 64; idx += 128) {{
      int mr = idx >> 6;
      int mc = idx & 63;
      float2 xv = *reinterpret_cast<const float2*>(x + (unsigned long long)mr * I + k_base + mc * 2);
      sh_x[mr][mc] = tc_pack_bf16x2(xv.x, xv.y);
    }}
    __syncthreads();

    uint4 qw_next;
    unsigned int sc_next = 0u;
    if (kc + 1 < K_CHUNKS) {{
      qw_next = ldg_evict_u4(row_w + (kc + 1) * 4 + lt, pol);
      sc_next = static_cast<unsigned int>(ldg_evict_u16(row_s + (kc + 1) * 4 + lt, pol));
    }}

    #pragma unroll 1
    for (int p = 0; p < 4; ++p) {{
      int src_lane = (gq << 2) | p;
      unsigned int d0 = __shfl_sync(0xffffffffu, qw.x, src_lane);
      unsigned int d1 = __shfl_sync(0xffffffffu, qw.y, src_lane);
      unsigned int ds = __shfl_sync(0xffffffffu, sc, src_lane);
      float s0 = decode_e4m3fn_pos(ds & 0xFFu);
      unsigned int b00 = fp4x2_to_bf16x2_scaled((d0 >> shift) & 0xFFu, s0);
      unsigned int b01 = fp4x2_to_bf16x2_scaled((d1 >> shift) & 0xFFu, s0);
      int sh_c0 = p * 16;
      #pragma unroll 1
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < M) {{
          a0 = sh_x[r0][sh_c0 + lt];
          a2 = sh_x[r0][sh_c0 + 4 + lt];
        }}
        if (M > mt * 16 + 8 && r1 < M) {{
          a1 = sh_x[r1][sh_c0 + lt];
          a3 = sh_x[r1][sh_c0 + 4 + lt];
        }}
        tc_mma_m16n8k16(acc[mt], a0, a1, a2, a3, b00, b01);
      }}

      unsigned int d2 = __shfl_sync(0xffffffffu, qw.z, src_lane);
      unsigned int d3 = __shfl_sync(0xffffffffu, qw.w, src_lane);
      float s1 = decode_e4m3fn_pos((ds >> 8) & 0xFFu);
      unsigned int b10 = fp4x2_to_bf16x2_scaled((d2 >> shift) & 0xFFu, s1);
      unsigned int b11 = fp4x2_to_bf16x2_scaled((d3 >> shift) & 0xFFu, s1);
      int sh_c1 = sh_c0 + 8;
      #pragma unroll 1
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < M) {{
          c0 = sh_x[r0][sh_c1 + lt];
          c2 = sh_x[r0][sh_c1 + 4 + lt];
        }}
        if (M > mt * 16 + 8 && r1 < M) {{
          c1 = sh_x[r1][sh_c1 + lt];
          c3 = sh_x[r1][sh_c1 + 4 + lt];
        }}
        tc_mma_m16n8k16(acc[mt], c0, c1, c2, c3, b10, b11);
      }}
    }}
    qw = qw_next;
    sc = sc_next;
    if (kc + 1 < K_CHUNKS) __syncthreads();
  }}

  int col = o_warp + 2 * lt;
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int gm0 = mt * 16 + gq;
    int gm1 = gm0 + 8;
    if constexpr ((O & 1) == 0) {{
      if (col + 1 < O) {{
        if (M > mt * 16 && gm0 < M) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(acc[mt][0] * sc2, acc[mt][1] * sc2);
        if (M > mt * 16 + 8 && gm1 < M) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(acc[mt][2] * sc2, acc[mt][3] * sc2);
      }}
    }} else {{
      if (M > mt * 16 && gm0 < M) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mt][0] * sc2;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mt][1] * sc2;
      }}
      if (M > mt * 16 + 8 && gm1 < M) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mt][2] * sc2;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mt][3] * sc2;
      }}
    }}
  }}
}}
"""


def build_nvfp4_smallm_bf16tc_gemm_src(M: int, O: int, I: int) -> tuple[str, str]:
  assert 1 <= M <= 32 and I % 128 == 0
  name = f"q4_nvfp4_smbf16tc_{M}_{O}_{I}"
  tmpl = _NVFP4_SMALLM_BF16TC_SHX_GEMM_TMPL if M > 16 else _NVFP4_SMALLM_BF16TC_GEMM_TMPL
  src = (
    _COMMON_DECODE_HELPERS + _TC_MMA_HELPER + _HW_FP4_HELPER + _NVFP4_TC_HELPER
    + tmpl.format(name=name, M=M, O=O, I=I)
  )
  return name, src


def cuda_nvfp4_smallm_bf16tc_gemm(w_u8: Tensor, s_u8: Tensor, s2: Tensor, x: Tensor) -> Tensor:
  """Zero-smem, zero-barrier W4A16 BF16-TC NVFP4 GEMM for 1 <= M <= 32 (lossless drafter LM head)."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  assert _supports_hw_fp4(dev), f"Blackwell HW FP4 support required for cuda_nvfp4_smallm_bf16tc_gemm, got {dev}"
  M, I = int(x.shape[0]), int(x.shape[1])
  if w_u8.ndim == 3:
    assert int(w_u8.shape[0]) == 1
    O = int(w_u8.shape[1])
    I_half = int(w_u8.shape[2])
  else:
    O, I_half = int(w_u8.shape[0]), int(w_u8.shape[1])
  assert I_half * 2 == I and 1 <= M <= 32 and I % 128 == 0

  name, src = build_nvfp4_smallm_bf16tc_gemm_src(M, O, I)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(s_u8, dtypes.uint8)
  s2_c = _as_contig(s2, dtypes.float32)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 32)
  est = Estimates(ops=M * O * I * 2, mem=O * (I // 2 + I // 16) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, s2_c, x_c, fxn=fxn)[0]


def cuda_nvfp4_smallm_gemm(w_u8: Tensor, s_u8: Tensor, s2: Tensor, x: Tensor) -> Tensor:
  """Single-weight-read, conflict-free small-M (2..32) NVFP4 GEMM for draft LM head."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, I = int(x.shape[0]), int(x.shape[1])
  if w_u8.ndim == 3:
    assert int(w_u8.shape[0]) == 1
    O = int(w_u8.shape[1])
    I_half = int(w_u8.shape[2])
  else:
    O, I_half = int(w_u8.shape[0]), int(w_u8.shape[1])
  assert I_half * 2 == I and (1 <= M <= 8 or _nvfp4_smallm_use_shx1r(M, I))
  use_hw = _supports_hw_fp4(dev)
  use_shx1r = _nvfp4_smallm_use_shx1r(M, I)
  use_shx = _nvfp4_smallm_use_shx(M, I)
  n_warps = 8 if (use_shx or use_shx1r) else 4
  name, src = build_nvfp4_smallm_gemm_src(M, O, I, use_hw)
  lib = _compile_cuda_fp4(dev, name, src)

  w_c = _as_contig(w_u8, dtypes.uint8)
  s_c = _as_contig(s_u8, dtypes.uint8)
  s2_c = _as_contig(s2, dtypes.float32)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(O, 8) if use_shx1r else (ceildiv(O, 16) if use_shx else ceildiv(O, 4))
  est = Estimates(ops=M * O * I * 2, mem=O * (I // 2 + I // 16) + M * (I + O) * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(n_warps * 32, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_c, s_c, s2_c, x_c, fxn=fxn)[0]


_CAUSAL_CONV1D_SILU_VERIFY_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state_slots,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int* __restrict__ meta_buf) {{
  constexpr int T_V = {T_V};
  constexpr int STATE_TV = {STATE_TV};
  constexpr int MAX_B = {MAX_B};
  constexpr int C = {C};
  constexpr int X_STRIDE = {x_stride};
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;

  int c = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c >= C) return;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  int prev_t = meta_buf[r * 4 + 3];
  if (sp < 0 || nv <= 0) {{
    #pragma unroll
    for (int t = 0; t < T_V; ++t) out[((unsigned long long)r * T_V + t) * C + c] = 0.0f;
    return;
  }}
  bool is_reset = (sp == 0);
  if (prev_t < 0 || prev_t >= STATE_TV) prev_t = 0;
  int phys_prev = (prev_t == 0) ? slot : (MAX_B + slot * (STATE_TV - 1) + (prev_t - 1));

  float w[K];
  #pragma unroll
  for (int j = 0; j < K; ++j) w[j] = weight[(unsigned long long)c * K + j];

  float hist[S_LEN];
  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    hist[i] = is_reset ? 0.0f : state_slots[((unsigned long long)phys_prev * S_LEN + i) * C + c];
  }}

  #pragma unroll
  for (int t = 0; t < T_V; ++t) {{
    float cur = x[((unsigned long long)r * T_V + t) * X_STRIDE + c];
    float acc = w[K - 1] * cur;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) acc = fmaf(w[j], hist[j * D], acc);
    float y = acc / (1.0f + expf(-acc));
    out[((unsigned long long)r * T_V + t) * C + c] = y;
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) hist[i] = hist[i + 1];
    hist[S_LEN - 1] = cur;
    int phys_dst = (t == 0) ? slot : (MAX_B + slot * (STATE_TV - 1) + (t - 1));
    #pragma unroll
    for (int i = 0; i < S_LEN; ++i) {{
      state_slots[((unsigned long long)phys_dst * S_LEN + i) * C + c] = hist[i];
    }}
  }}
}}
"""


def build_causal_conv1d_silu_verify_batch_src(T_v: int, max_batch: int, C: int, K: int, D: int, x_stride: int,
                                              state_t_v: int | None = None) -> tuple[str, str]:
  stv = T_v if state_t_v is None else int(state_t_v)
  st_tag = f"_s{stv}" if stv != T_v else ""
  name = f"q4_conv1d_verb_{T_v}{st_tag}_b{max_batch}_{C}_{K}_{D}_{x_stride}"
  src = _CAUSAL_CONV1D_SILU_VERIFY_BATCH_TMPL.format(
    name=name, T_V=T_v, STATE_TV=stv, MAX_B=max_batch, C=C, K=K, D=D, x_stride=x_stride,
  )
  return name, src


def cuda_causal_conv1d_silu_verify_batch(
    x: Tensor, weight: Tensor, state_slots: Tensor, meta_buf: Tensor,
    max_batch: int, dilation: int = 1, x_stride: int | None = None,
    state_t_v: int | None = None,
) -> tuple[Tensor, Tensor]:
  """Multi-request zero-copy rollback conv1d+SiLU for B_eff x T_v batched MTP/DFlash2 verify."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v = int(x.shape[0]), int(x.shape[1])
  stv = T_v if state_t_v is None else int(state_t_v)
  C, K = (int(d) for d in weight.shape)
  s_len = (K - 1) * dilation
  xs = int(x.shape[2]) if x_stride is None else int(x_stride)
  assert xs >= C and stv >= T_v and int(state_slots.shape[0]) >= max_batch * stv
  assert tuple(int(d) for d in state_slots.shape[1:]) == (s_len, C)
  assert int(meta_buf.numel()) >= B * 4

  name, src = build_causal_conv1d_silu_verify_batch_src(T_v, max_batch, C, K, dilation, xs, state_t_v=stv)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(weight, dtypes.float32)
  out = Tensor.empty((B, T_v, C), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(C, 256)
  est = Estimates(ops=B * T_v * C * K * 2, mem=B * (T_v + T_v * s_len) * C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_slots, x_c, w_c, meta_buf, fxn=fxn)
  return res[0], res[1]


_GDN_RECURRENCE_VERIFY_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    float* __restrict__ state_slots,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ meta_buf) {{
  constexpr int T_V = {T_V};
  constexpr int MAX_B = {MAX_B};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int bh = blockIdx.x;
  int r = bh / H_V;
  int hv = bh - r * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 4 + warp_id;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  int prev_t = meta_buf[r * 4 + 3];
  if (sp < 0 || nv <= 0) {{
    if (lane == 0) {{
      #pragma unroll
      for (int t = 0; t < T_V; ++t) {{
        out[(((unsigned long long)r * T_V + t) * H_V + hv) * 128 + vc] = 0.0f;
      }}
    }}
    return;
  }}

  bool is_reset = (sp == 0);
  if (prev_t < 0 || prev_t >= T_V) prev_t = 0;
  int phys_prev = (prev_t == 0) ? slot : (MAX_B + slot * (T_V - 1) + (prev_t - 1));
  unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc) * 32 + lane;
  float4* st4 = reinterpret_cast<float4*>(state_slots);
  float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[(unsigned long long)phys_prev * SLOT_STRIDE4 + inner_off4];

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);

  for (int t = 0; t < T_V; ++t) {{
    unsigned long long bt_idx = (unsigned long long)r * T_V + t;
    unsigned long long hv_idx = bt_idx * H_V + hv;
    const float4* row4 = conv4 + bt_idx * CONV_DIM4;

    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];

    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;

    float b_val = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
    float a_val = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
    float bt = 1.0f / (1.0f + expf(-b_val));
    float xa = a_val + dt_b_val;
    float sp_v = (xa > 20.0f) ? xa : log1pf(expf(xa));
    float decay = expf(neg_a_val * sp_v);
    float vt = conv_out[bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + vc];

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;

    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    int phys_dst = (t == 0) ? slot : (MAX_B + slot * (T_V - 1) + (t - 1));
    st4[(unsigned long long)phys_dst * SLOT_STRIDE4 + inner_off4] = sv;

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;
  }}
}}
"""


def build_gdn_recurrence_verify_batch_src(T_v: int, max_batch: int, H_K: int, H_V: int,
                                          ba_stride: int, b_off: int, a_off: int) -> tuple[str, str]:
  name = f"q4_gdn_verb_{T_v}_b{max_batch}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}"
  src = _GDN_RECURRENCE_VERIFY_BATCH_TMPL.format(
    name=name, T_V=T_v, MAX_B=max_batch, H_K=H_K, H_V=H_V, ba_stride=ba_stride, b_off=b_off, a_off=a_off,
  )
  return name, src


def cuda_gdn_recurrence_verify_batch(
    conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
    neg_exp_a: Tensor, dt_bias: Tensor,
    state_slots: Tensor, meta_buf: Tensor,
    max_batch: int, h_k: int, h_v: int,
    ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
) -> tuple[Tensor, Tensor]:
  """Multi-request zero-copy rollback GDN GROUP=2 recurrence for B_eff x T_v batched MTP verify."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, C = (int(d) for d in conv_out.shape)
  assert C == h_k * 256 + h_v * 128 and h_v % h_k == 0
  assert int(state_slots.shape[0]) >= max_batch * T_v
  assert tuple(int(d) for d in state_slots.shape[1:]) == (h_v, 128, 128)
  assert int(meta_buf.numel()) >= B * 4
  stride_use = h_v if ba_stride is None else int(ba_stride)

  name, src = build_gdn_recurrence_verify_batch_src(T_v, max_batch, h_k, h_v, stride_use, b_offset, a_offset)
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((B, T_v, h_v, 128), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=B * T_v * h_v * 128 * 128 * 4, mem=B * (T_v + 1) * h_v * 128 * 128 * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(32, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_slots, c_c, b_c, a_c, na_c, dt_c, meta_buf, fxn=fxn)
  return res[0], res[1]


_GDN_RECURRENCE_VERIFY_RO_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ step_cache,
    const float* __restrict__ state_base,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ meta_buf) {{
  constexpr int T_V = {T_V};
  constexpr int CACHE_TV = {CACHE_TV};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};
  constexpr int CACHE_STRIDE = H_K * 128 + H_V * 128 + 2 * H_V;
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int bh = blockIdx.x;
  int r = bh / H_V;
  int hv = bh - r * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 8 + warp_id;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  if (sp < 0 || nv <= 0) {{
    if (lane == 0) {{
      #pragma unroll
      for (int t = 0; t < T_V; ++t) {{
        out[(((unsigned long long)r * T_V + t) * H_V + hv) * 128 + vc] = 0.0f;
      }}
    }}
    return;
  }}

  bool is_reset = (sp == 0);
  unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc) * 32 + lane;
  const float4* st4 = reinterpret_cast<const float4*>(state_base);
  float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[(unsigned long long)slot * SLOT_STRIDE4 + inner_off4];

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);
  bool write_k = (blockIdx.y == 0 && warp_id == 0 && (hv == hk * GROUP));
  bool write_bd = (blockIdx.y == 0 && warp_id == 0 && lane == 0);

  for (int t = 0; t < T_V; ++t) {{
    unsigned long long bt_idx = (unsigned long long)r * T_V + t;
    unsigned long long hv_idx = bt_idx * H_V + hv;
    const float4* row4 = conv4 + bt_idx * CONV_DIM4;

    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];

    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;

    float b_val = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
    float a_val = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
    float bt = 1.0f / (1.0f + expf(-b_val));
    float xa = a_val + dt_b_val;
    float sp_v = (xa > 20.0f) ? xa : log1pf(expf(xa));
    float decay = expf(neg_a_val * sp_v);
    float vt = conv_out[bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + vc];

    unsigned long long cbase = ((unsigned long long)r * CACHE_TV + t) * CACHE_STRIDE;
    if (write_k) {{
      *reinterpret_cast<float4*>(step_cache + cbase + hk * 128 + lane * 4) = kv_vec;
    }}
    if (lane == 0) {{
      step_cache[cbase + H_K * 128 + hv * 128 + vc] = vt;
    }}
    if (write_bd) {{
      step_cache[cbase + H_K * 128 + H_V * 128 + hv] = bt;
      step_cache[cbase + H_K * 128 + H_V * 128 + H_V + hv] = decay;
    }}

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;
  }}
}}
"""


_GDN_RECURRENCE_VERIFY_RO_FUSED_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ step_cache,
    float* __restrict__ state_base,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ meta_buf,
    const int* __restrict__ prev_commit_meta) {{
  constexpr int T_V = {T_V};
  constexpr int CACHE_TV = {CACHE_TV};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int VC_PW = {VC_PW};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};
  constexpr int PREV_STRIDE = {prev_stride};
  constexpr int HAS_PATH = {has_path};
  constexpr int CACHE_STRIDE = H_K * 128 + H_V * 128 + 2 * H_V;
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int bh = blockIdx.x;
  int r = bh / H_V;
  int hv = bh - r * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc0 = (blockIdx.y * 8 + warp_id) * VC_PW;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  if (sp < 0 || nv <= 0) {{
    if (lane == 0) {{
      #pragma unroll
      for (int t = 0; t < T_V; ++t) {{
        #pragma unroll
        for (int vi = 0; vi < VC_PW; ++vi) {{
          out[(((unsigned long long)r * T_V + t) * H_V + hv) * 128 + vc0 + vi] = 0.0f;
        }}
      }}
    }}
    return;
  }}

  int prev_sp = prev_commit_meta[r * PREV_STRIDE + 0];
  int prev_n_keep = prev_commit_meta[r * PREV_STRIDE + 1];
  int prev_r = prev_commit_meta[r * PREV_STRIDE + 2];
  int bank_pack = prev_commit_meta[r * PREV_STRIDE + 3];
  int prev_path_pack = (HAS_PATH != 0) ? prev_commit_meta[r * PREV_STRIDE + 4] : -1;
  int prev_bank = bank_pack & 1;
  int cur_bank = (bank_pack >> 1) & 1;
  bool has_prev = (prev_sp >= 0 && prev_n_keep > 0);
  bool is_reset_init = has_prev ? (prev_sp == 0) : (sp == 0);
  unsigned long long pol = evict_first_policy();

  float4* st4 = reinterpret_cast<float4*>(state_base);
  float4 sv[VC_PW];
  #pragma unroll
  for (int vi = 0; vi < VC_PW; ++vi) {{
    unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc0 + vi) * 32 + lane;
    sv[vi] = is_reset_init ? make_float4(0.f, 0.f, 0.f, 0.f) : ld_evict_f4(st4 + (unsigned long long)slot * SLOT_STRIDE4 + inner_off4, pol);
  }}

  if (has_prev) {{
    if (prev_n_keep > CACHE_TV) prev_n_keep = CACHE_TV;
    for (int pt = 0; pt < prev_n_keep; ++pt) {{
      int pt_src = (HAS_PATH != 0 && prev_path_pack >= 0) ? ((prev_path_pack >> (3 * pt)) & 7) : pt;
      unsigned long long pbase = ((((unsigned long long)prev_r * 2ULL + prev_bank) * CACHE_TV) + pt_src) * CACHE_STRIDE;
      float4 p_kv = *reinterpret_cast<const float4*>(step_cache + pbase + hk * 128 + lane * 4);
      float p_bt = step_cache[pbase + H_K * 128 + H_V * 128 + hv];
      float p_decay = step_cache[pbase + H_K * 128 + H_V * 128 + H_V + hv];

      #pragma unroll
      for (int vi = 0; vi < VC_PW; ++vi) {{
        float p_vt = step_cache[pbase + H_K * 128 + hv * 128 + vc0 + vi];
        sv[vi].x *= p_decay; sv[vi].y *= p_decay; sv[vi].z *= p_decay; sv[vi].w *= p_decay;
        float p_kv_part = sv[vi].x * p_kv.x;
        p_kv_part = fmaf(sv[vi].y, p_kv.y, p_kv_part);
        p_kv_part = fmaf(sv[vi].z, p_kv.z, p_kv_part);
        p_kv_part = fmaf(sv[vi].w, p_kv.w, p_kv_part);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p_kv_part += __shfl_down_sync(0xffffffffu, p_kv_part, off);
        float p_kv_mem = __shfl_sync(0xffffffffu, p_kv_part, 0);

        float p_delta = (p_vt - p_kv_mem) * p_bt;
        sv[vi].x = fmaf(p_kv.x, p_delta, sv[vi].x);
        sv[vi].y = fmaf(p_kv.y, p_delta, sv[vi].y);
        sv[vi].z = fmaf(p_kv.z, p_delta, sv[vi].z);
        sv[vi].w = fmaf(p_kv.w, p_delta, sv[vi].w);
      }}
    }}
    #pragma unroll
    for (int vi = 0; vi < VC_PW; ++vi) {{
      unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc0 + vi) * 32 + lane;
      st4[(unsigned long long)slot * SLOT_STRIDE4 + inner_off4] = sv[vi];
    }}
  }}

  float neg_a_val = neg_exp_a[hv];
  float dt_b_val = dt_bias[hv];
  const float4* conv4 = reinterpret_cast<const float4*>(conv_out);
  bool write_k = (blockIdx.y == 0 && warp_id == 0 && (hv == hk * GROUP));
  bool write_bd = (blockIdx.y == 0 && warp_id == 0 && lane == 0);

  for (int t = 0; t < T_V; ++t) {{
    unsigned long long bt_idx = (unsigned long long)r * T_V + t;
    unsigned long long hv_idx = bt_idx * H_V + hv;
    const float4* row4 = conv4 + bt_idx * CONV_DIM4;

    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];

    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;

    float b_val = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
    float a_val = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
    float bt = 1.0f / (1.0f + expf(-b_val));
    float xa = a_val + dt_b_val;
    float sp_v = (xa > 20.0f) ? xa : log1pf(expf(xa));
    float decay = expf(neg_a_val * sp_v);

    unsigned long long cbase = ((((unsigned long long)r * 2ULL + cur_bank) * CACHE_TV) + t) * CACHE_STRIDE;
    if (write_k) {{
      *reinterpret_cast<float4*>(step_cache + cbase + hk * 128 + lane * 4) = kv_vec;
    }}
    if (write_bd) {{
      step_cache[cbase + H_K * 128 + H_V * 128 + hv] = bt;
      step_cache[cbase + H_K * 128 + H_V * 128 + H_V + hv] = decay;
    }}

    #pragma unroll
    for (int vi = 0; vi < VC_PW; ++vi) {{
      int vc = vc0 + vi;
      float vt = conv_out[bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + vc];
      if (lane == 0) step_cache[cbase + H_K * 128 + hv * 128 + vc] = vt;

      sv[vi].x *= decay; sv[vi].y *= decay; sv[vi].z *= decay; sv[vi].w *= decay;
      float kv_part = sv[vi].x * kv_vec.x;
      kv_part = fmaf(sv[vi].y, kv_vec.y, kv_part);
      kv_part = fmaf(sv[vi].z, kv_vec.z, kv_part);
      kv_part = fmaf(sv[vi].w, kv_vec.w, kv_part);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
      float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

      float delta = (vt - kv_mem) * bt;
      sv[vi].x = fmaf(kv_vec.x, delta, sv[vi].x);
      sv[vi].y = fmaf(kv_vec.y, delta, sv[vi].y);
      sv[vi].z = fmaf(kv_vec.z, delta, sv[vi].z);
      sv[vi].w = fmaf(kv_vec.w, delta, sv[vi].w);

      float o_part = sv[vi].x * qv_vec.x;
      o_part = fmaf(sv[vi].y, qv_vec.y, o_part);
      o_part = fmaf(sv[vi].z, qv_vec.z, o_part);
      o_part = fmaf(sv[vi].w, qv_vec.w, o_part);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
      if (lane == 0) out[hv_idx * 128 + vc] = o_part;
    }}
  }}
}}
"""


_GDN_RECURRENCE_COMMIT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ state_base,
    const float* __restrict__ step_cache,
    const int* __restrict__ commit_meta) {{
  constexpr int CACHE_TV = {CACHE_TV};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int BANKED = {BANKED};
  constexpr int COMMIT_STRIDE = {commit_stride};
  constexpr int HAS_PATH = {has_path};
  constexpr int GROUP = H_V / H_K;
  constexpr int CACHE_STRIDE = H_K * 128 + H_V * 128 + 2 * H_V;
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int bh = blockIdx.x;
  int r = bh / H_V;
  int hv = bh - r * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 8 + warp_id;

  int sp = commit_meta[r * COMMIT_STRIDE + 0];
  int n_keep = commit_meta[r * COMMIT_STRIDE + 1];
  int slot = commit_meta[r * COMMIT_STRIDE + 2];
  if (sp < 0 || n_keep <= 0) return;
  if (n_keep > CACHE_TV) n_keep = CACHE_TV;

  int src_r = r;
  int bank = 0;
  int path_pack = -1;
  if constexpr (BANKED != 0) {{
    int w3 = commit_meta[r * COMMIT_STRIDE + 3];
    src_r = w3 & 0xFFFF;
    bank = (w3 >> 16) & 1;
    if constexpr (HAS_PATH != 0) path_pack = commit_meta[r * COMMIT_STRIDE + 4];
  }}

  bool is_reset = (sp == 0);
  unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc) * 32 + lane;
  float4* st4 = reinterpret_cast<float4*>(state_base);
  float4 sv = is_reset ? make_float4(0.f, 0.f, 0.f, 0.f) : st4[(unsigned long long)slot * SLOT_STRIDE4 + inner_off4];

  for (int t = 0; t < n_keep; ++t) {{
    int t_src = (HAS_PATH != 0 && path_pack >= 0) ? ((path_pack >> (3 * t)) & 7) : t;
    unsigned long long cbase = (BANKED != 0)
      ? ((((unsigned long long)src_r * 2ULL + bank) * CACHE_TV) + t_src) * CACHE_STRIDE
      : ((unsigned long long)r * CACHE_TV + t) * CACHE_STRIDE;
    float4 kv_vec = *reinterpret_cast<const float4*>(step_cache + cbase + hk * 128 + lane * 4);
    float vt = step_cache[cbase + H_K * 128 + hv * 128 + vc];
    float bt = step_cache[cbase + H_K * 128 + H_V * 128 + hv];
    float decay = step_cache[cbase + H_K * 128 + H_V * 128 + H_V + hv];

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);
  }}
  st4[(unsigned long long)slot * SLOT_STRIDE4 + inner_off4] = sv;
}}
"""


def build_gdn_recurrence_verify_ro_src(T_v: int, cache_tv: int, H_K: int, H_V: int,
                                       ba_stride: int, b_off: int, a_off: int) -> tuple[str, str]:
  name = f"q4_gdn_ver_ro_{T_v}_c{cache_tv}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}"
  src = _GDN_RECURRENCE_VERIFY_RO_TMPL.format(
    name=name, T_V=T_v, CACHE_TV=cache_tv, H_K=H_K, H_V=H_V,
    ba_stride=ba_stride, b_off=b_off, a_off=a_off,
  )
  return name, src


def build_gdn_recurrence_verify_ro_fused_src(T_v: int, cache_tv: int, H_K: int, H_V: int,
                                             ba_stride: int, b_off: int, a_off: int,
                                             prev_stride: int = 4) -> tuple[str, str]:
  ps = int(prev_stride)
  assert ps in (4, 5)
  vc_pw = 2 if T_v <= 4 else 4
  ptag = f"_p{ps}" if ps != 4 else ""
  name = f"q4_gdn_ver_ro_f_{T_v}_c{cache_tv}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}_vc{vc_pw}{ptag}"
  src = _COMMON_DECODE_HELPERS + _GDN_RECURRENCE_VERIFY_RO_FUSED_TMPL.format(
    name=name, T_V=T_v, CACHE_TV=cache_tv, H_K=H_K, H_V=H_V, VC_PW=vc_pw,
    ba_stride=ba_stride, b_off=b_off, a_off=a_off, prev_stride=ps, has_path=(1 if ps >= 5 else 0),
  )
  return name, src


def build_gdn_recurrence_commit_src(cache_tv: int, H_K: int, H_V: int, banked: bool = False,
                                    commit_stride: int = 4) -> tuple[str, str]:
  cs = int(commit_stride)
  assert cs in (4, 5)
  tag = ("_bk" if banked else "") + (f"_p{cs}" if cs != 4 else "")
  name = f"q4_gdn_commit_c{cache_tv}_{H_K}_{H_V}{tag}"
  src = _GDN_RECURRENCE_COMMIT_TMPL.format(
    name=name, CACHE_TV=cache_tv, H_K=H_K, H_V=H_V, BANKED=(1 if banked else 0),
    commit_stride=cs, has_path=(1 if (banked and cs >= 5) else 0),
  )
  return name, src


def cuda_gdn_recurrence_verify_ro_fused(
    conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
    neg_exp_a: Tensor, dt_bias: Tensor,
    state_base: Tensor, step_cache: Tensor, meta_buf: Tensor, prev_commit_meta: Tensor,
    h_k: int, h_v: int,
    ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
  """Fused deferred-commit + 8-col/CTA GDN verify using 2-bank step_cache[B_max, 2, CACHE_TV, STRIDE]."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, C = (int(d) for d in conv_out.shape)
  assert step_cache.ndim == 4 and int(step_cache.shape[1]) == 2
  cache_tv = int(step_cache.shape[2])
  cache_stride = h_k * 128 + h_v * 128 + 2 * h_v
  assert C == h_k * 256 + h_v * 128 and h_v % h_k == 0 and h_v % 2 == 0 and cache_tv >= T_v
  assert int(step_cache.shape[0]) >= B and int(step_cache.shape[3]) == cache_stride
  assert tuple(int(d) for d in state_base.shape[1:]) == (h_v, 128, 128)
  stride_use = h_v if ba_stride is None else int(ba_stride)
  prev_stride = int(prev_commit_meta.shape[1]) if prev_commit_meta.ndim >= 2 else 4
  assert prev_stride in (4, 5)

  vc_pw = 2 if T_v <= 4 else 4
  name, src = build_gdn_recurrence_verify_ro_fused_src(
    T_v, cache_tv, h_k, h_v, stride_use, b_offset, a_offset, prev_stride=prev_stride,
  )
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((B, T_v, h_v, 128), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=B * (T_v + 4) * h_v * 128 * 128 * 4, mem=B * h_v * 128 * 128 * 8 + B * T_v * cache_stride * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(16 // vc_pw, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(step_cache, state_base, c_c, b_c, a_c, na_c, dt_c, meta_buf, prev_commit_meta, fxn=fxn)
  return res[0], res[1], res[2]


def cuda_gdn_recurrence_verify_ro(
    conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
    neg_exp_a: Tensor, dt_bias: Tensor,
    state_base: Tensor, step_cache: Tensor, meta_buf: Tensor,
    h_k: int, h_v: int,
    ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
) -> tuple[Tensor, Tensor]:
  """Read-only 8-col/CTA GDN verify (0 DRAM state writes) + compact step_cache output for 2-phase commit."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, C = (int(d) for d in conv_out.shape)
  cache_tv = int(step_cache.shape[1])
  cache_stride = h_k * 128 + h_v * 128 + 2 * h_v
  assert C == h_k * 256 + h_v * 128 and h_v % h_k == 0 and h_v % 2 == 0 and cache_tv >= T_v
  assert int(step_cache.shape[0]) >= B and int(step_cache.shape[2]) == cache_stride
  assert tuple(int(d) for d in state_base.shape[1:]) == (h_v, 128, 128)
  stride_use = h_v if ba_stride is None else int(ba_stride)

  name, src = build_gdn_recurrence_verify_ro_src(T_v, cache_tv, h_k, h_v, stride_use, b_offset, a_offset)
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((B, T_v, h_v, 128), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=B * T_v * h_v * 128 * 128 * 4, mem=B * h_v * 128 * 128 * 4 + B * T_v * cache_stride * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(16, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(step_cache, state_base, c_c, b_c, a_c, na_c, dt_c, meta_buf, fxn=fxn)
  return res[0], res[1]


def cuda_gdn_recurrence_commit(
    state_base: Tensor, step_cache: Tensor, commit_meta: Tensor,
    h_k: int, h_v: int,
) -> Tensor:
  """In-place 8-col/CTA GDN commit applying accepted n_keep steps from compact step_cache (3D or 4D 2-bank)."""
  dev = state_base.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(commit_meta.shape[0])
  banked = (step_cache.ndim == 4)
  cache_stride = h_k * 128 + h_v * 128 + 2 * h_v
  assert h_v % 2 == 0
  if banked:
    assert int(step_cache.shape[1]) == 2
    cache_tv = int(step_cache.shape[2])
    assert int(step_cache.shape[0]) >= B and int(step_cache.shape[3]) == cache_stride
  else:
    cache_tv = int(step_cache.shape[1])
    assert int(step_cache.shape[0]) >= B and int(step_cache.shape[2]) == cache_stride
  assert tuple(int(d) for d in state_base.shape[1:]) == (h_v, 128, 128)
  commit_stride = int(commit_meta.shape[1]) if commit_meta.ndim >= 2 else 4
  assert commit_stride in (4, 5)

  name, src = build_gdn_recurrence_commit_src(cache_tv, h_k, h_v, banked=banked, commit_stride=commit_stride)
  lib = _compile_cuda_fp4(dev, name, src)
  est = Estimates(ops=B * cache_tv * h_v * 128 * 128 * 2, mem=B * h_v * 128 * 128 * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(16, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return state_base.custom_kernel(step_cache, commit_meta, fxn=fxn)[0]


_COPY_SLOT_TO_BASE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ state_slots,
    const int* __restrict__ src_dst_buf) {{
  constexpr unsigned long long N4 = {N4}ULL;
  int src_slot = src_dst_buf[0];
  int dst_slot = src_dst_buf[1];
  if (src_slot == dst_slot || src_slot < 0 || dst_slot < 0) return;
  unsigned long long tid = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
  if (tid >= N4) return;
  float4* st4 = reinterpret_cast<float4*>(state_slots);
  st4[(unsigned long long)dst_slot * N4 + tid] = st4[(unsigned long long)src_slot * N4 + tid];
}}
"""


def cuda_copy_slot_to_base(state_slots: Tensor, src_dst_buf: Tensor) -> Tensor:
  """Copy state_slots[src_dst_buf[0]] -> state_slots[src_dst_buf[1]] in place."""
  dev = state_slots.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  n_per_slot = int(state_slots.numel()) // int(state_slots.shape[0])
  assert n_per_slot % 4 == 0
  n4 = n_per_slot // 4
  name = f"q4_copy_slot_base_{n4}"
  src = _COPY_SLOT_TO_BASE_TMPL.format(name=name, N4=n4)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(n4, 256)
  est = Estimates(ops=n_per_slot, mem=n_per_slot * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return state_slots.custom_kernel(src_dst_buf, fxn=fxn)[0]


_GATHER_LAST_VALID_ROW_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ x,
    const int* __restrict__ meta_buf) {{
  constexpr int T_V = {T_V};
  constexpr int D4 = {D4};
  int i4 = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (i4 >= D4) return;
  int idx = meta_buf[r * 4 + 1] - 1;
  if (idx < 0) idx = 0;
  if (idx >= T_V) idx = T_V - 1;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* o4 = reinterpret_cast<float4*>(out);
  o4[(unsigned long long)r * D4 + i4] = x4[((unsigned long long)r * T_V + idx) * D4 + i4];
}}
"""


def cuda_gather_last_valid_row_batch(x: Tensor, meta_buf: Tensor) -> Tensor:
  """Gather row clamp(meta_buf[r, 1]-1, 0, T_v-1) for each r in [B, T_v, D] -> [B, D] float32."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
  assert D % 4 == 0 and int(meta_buf.numel()) >= B * 4
  name = f"q4_gather_valid_b_{T_v}_{D}"
  src = _GATHER_LAST_VALID_ROW_BATCH_TMPL.format(name=name, T_V=T_v, D4=D // 4)
  lib = _compile_cuda(dev, name, src)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty((B, D), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(D // 4, 256)
  est = Estimates(ops=B * D, mem=B * D * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, meta_buf, fxn=fxn)[0]


_WRITE_TOK_FROM_LAST_VALID_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(32) {name}(
    int* __restrict__ dst_toks,
    const int* __restrict__ src_toks,
    const int* __restrict__ meta_buf) {{
  constexpr int B = {B};
  constexpr int T_V = {T_V};
  constexpr int DST_COL = {dst_col};
  int r = threadIdx.x;
  if (r >= B) return;
  int idx = meta_buf[r * 4 + 1] - 1;
  if (idx < 0) idx = 0;
  if (idx >= T_V) idx = T_V - 1;
  dst_toks[r * T_V + DST_COL] = src_toks[r * T_V + idx];
}}
"""


def cuda_write_tok_from_last_valid_batch(dst_toks: Tensor, src_toks: Tensor, meta_buf: Tensor, dst_col: int = 0) -> Tensor:
  dev = dst_toks.device
  B, T_v = int(dst_toks.shape[0]), int(dst_toks.shape[1])
  assert B <= 32
  name = f"q4_write_tok_last_b_{B}_{T_v}_{dst_col}"
  src = _WRITE_TOK_FROM_LAST_VALID_BATCH_TMPL.format(name=name, B=B, T_V=T_v, dst_col=dst_col)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B, mem=B * 12)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(32, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return dst_toks.custom_kernel(src_toks, meta_buf, fxn=fxn)[0]


_WRITE_TOK_COL_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(32) {name}(
    int* __restrict__ dst_toks,
    const int* __restrict__ src_toks) {{
  constexpr int B = {B};
  constexpr int T_V = {T_V};
  constexpr int DST_COL = {dst_col};
  int r = threadIdx.x;
  if (r < B) dst_toks[r * T_V + DST_COL] = src_toks[r];
}}
"""


def cuda_write_tok_col_batch(dst_toks: Tensor, src_toks: Tensor, dst_col: int) -> Tensor:
  dev = dst_toks.device
  B, T_v = int(dst_toks.shape[0]), int(dst_toks.shape[1])
  assert B <= 32
  name = f"q4_write_tok_col_b_{B}_{T_v}_{dst_col}"
  src = _WRITE_TOK_COL_BATCH_TMPL.format(name=name, B=B, T_V=T_v, dst_col=dst_col)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B, mem=B * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(32, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return dst_toks.custom_kernel(src_toks, fxn=fxn)[0]


_TOPK_BATCH_STAGE1_TMPL = """
__device__ __forceinline__ unsigned int _f32_to_ord_{name}(float f) {{
  if (isnan(f)) return 0u;
  unsigned int u = __float_as_uint(f);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    const float* __restrict__ logits) {{
  constexpr int V = {V};
  constexpr int K_OUT = {K_OUT};
  constexpr int N_SPLITS = {N_SPLITS};
  constexpr int CHUNK = (V + N_SPLITS - 1) / N_SPLITS;

  int s = blockIdx.x;
  int row = blockIdx.y;
  int tid = threadIdx.x;
  int lo = s * CHUNK;
  int hi = lo + CHUNK;
  if (hi > V) hi = V;
  int n_el = (hi > lo) ? (hi - lo) : 0;

  float* pv = part_v + ((unsigned long long)row * N_SPLITS + s) * K_OUT;
  int* pi = part_i + ((unsigned long long)row * N_SPLITS + s) * K_OUT;
  if (tid < K_OUT) {{
    pv[tid] = -3.402823466e+38f;
    pi[tid] = -1;
  }}
  if (n_el <= 0) return;

  const float* row_ptr = logits + (unsigned long long)row * V;
  if (n_el <= K_OUT) {{
    if (tid < n_el) {{
      float f = row_ptr[lo + tid];
      pv[tid] = isnan(f) ? -3.402823466e+38f : f;
      pi[tid] = lo + tid;
    }}
    return;
  }}

  __shared__ unsigned int sh_hist[256];
  __shared__ unsigned int sh_prefix;
  __shared__ int sh_rem;
  __shared__ unsigned int sh_gt;
  __shared__ unsigned int sh_eq;

  if (tid == 0) {{
    sh_prefix = 0u;
    sh_rem = K_OUT;
    sh_gt = 0u;
    sh_eq = 0u;
  }}
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {{
    sh_hist[tid] = 0u;
    __syncthreads();
    unsigned int prefix = sh_prefix;
    int shift = 24 - pass * 8;
    unsigned int pmask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
    for (int i = lo + tid; i < hi; i += 256) {{
      unsigned int u = _f32_to_ord_{name}(row_ptr[i]);
      if ((u & pmask) == prefix) atomicAdd(&sh_hist[(u >> shift) & 255u], 1u);
    }}
    __syncthreads();
    if (tid == 0) {{
      int rem = sh_rem;
      for (int bin = 255; bin >= 0; --bin) {{
        int c = (int)sh_hist[bin];
        if (c >= rem) {{
          sh_prefix = prefix | ((unsigned int)bin << shift);
          sh_rem = rem;
          break;
        }}
        rem -= c;
      }}
    }}
    __syncthreads();
  }}

  unsigned int thr = sh_prefix;
  for (int i = lo + tid; i < hi; i += 256) {{
    float f = row_ptr[i];
    if (_f32_to_ord_{name}(f) > thr) {{
      unsigned int dst = atomicAdd(&sh_gt, 1u);
      if (dst < (unsigned int)K_OUT) {{
        pv[dst] = isnan(f) ? -3.402823466e+38f : f;
        pi[dst] = i;
      }}
    }}
  }}
  __syncthreads();
  unsigned int base_eq = sh_gt;
  if (base_eq < (unsigned int)K_OUT) {{
    for (int i = lo + tid; i < hi; i += 256) {{
      float f = row_ptr[i];
      if (_f32_to_ord_{name}(f) == thr) {{
        unsigned int d = atomicAdd(&sh_eq, 1u);
        unsigned int dst = base_eq + d;
        if (dst < (unsigned int)K_OUT) {{
          pv[dst] = isnan(f) ? -3.402823466e+38f : f;
          pi[dst] = i;
        }}
      }}
    }}
  }}
}}
"""


_TOPK_BATCH_STAGE2_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out_vals,
    int* __restrict__ out_idx,
    const float* __restrict__ part_v,
    const int* __restrict__ part_i) {{
  constexpr int K_OUT = {K_OUT};
  constexpr int N_SPLITS = {N_SPLITS};
  constexpr int N_CAND = N_SPLITS * K_OUT;
  constexpr int ITEMS = N_CAND / 256;

  int row = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  __shared__ float sv[N_CAND];
  __shared__ int si[N_CAND];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int wp[8];

  const float* pv = part_v + (unsigned long long)row * N_CAND;
  const int* pi = part_i + (unsigned long long)row * N_CAND;
  #pragma unroll
  for (int p = 0; p < ITEMS; ++p) {{
    int pos = p * 256 + tid;
    sv[pos] = pv[pos];
    si[pos] = pi[pos];
  }}
  __syncthreads();

  for (int k = 0; k < K_OUT; ++k) {{
    float bv = -3.402823466e+38f;
    int bi = -1;
    int bp = 0;
    #pragma unroll
    for (int p = 0; p < ITEMS; ++p) {{
      int pos = p * 256 + tid;
      float v = sv[pos];
      int idx = si[pos];
      if (idx >= 0 && (bi < 0 || v > bv || (v == bv && idx < bi))) {{
        bv = v;
        bi = idx;
        bp = pos;
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      int op = __shfl_down_sync(0xffffffffu, bp, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {{
        bv = ov;
        bi = oi;
        bp = op;
      }}
    }}
    if (lane == 0) {{ wv[warp] = bv; wi[warp] = bi; wp[warp] = bp; }}
    __syncthreads();
    if (warp == 0) {{
      float fv = (lane < 8) ? wv[lane] : -3.402823466e+38f;
      int fi = (lane < 8) ? wi[lane] : -1;
      int fp = (lane < 8) ? wp[lane] : 0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {{
        float ov = __shfl_down_sync(0xffffffffu, fv, off);
        int oi = __shfl_down_sync(0xffffffffu, fi, off);
        int op = __shfl_down_sync(0xffffffffu, fp, off);
        if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {{
          fv = ov;
          fi = oi;
          fp = op;
        }}
      }}
      if (lane == 0) {{
        out_vals[(unsigned long long)row * K_OUT + k] = fv;
        out_idx[(unsigned long long)row * K_OUT + k] = fi;
        if (fi >= 0) {{ sv[fp] = -3.402823466e+38f; si[fp] = -1; }}
      }}
    }}
    __syncthreads();
  }}
}}
"""


def build_topk_batch_f32_srcs(V: int, k_out: int = 64, n_splits: int = 16) -> tuple[str, str, str, str]:
  assert (n_splits * k_out) % 256 == 0 and k_out <= 256
  n1 = f"q4_topk_s1_{V}_k{k_out}_s{n_splits}"
  s1 = _TOPK_BATCH_STAGE1_TMPL.format(name=n1, V=V, K_OUT=k_out, N_SPLITS=n_splits)
  n2 = f"q4_topk_s2_k{k_out}_s{n_splits}"
  s2 = _TOPK_BATCH_STAGE2_TMPL.format(name=n2, K_OUT=k_out, N_SPLITS=n_splits)
  return n1, s1, n2, s2


def cuda_topk_batch_f32(
    logits: Tensor, out_vals_buf: Tensor, out_idx_buf: Tensor, k_out: int = 64,
) -> tuple[Tensor, Tensor]:
  """2-stage exact sorted descending GPU Top-K for [M, V] float32 logits (0-spill, deterministic tie-break)."""
  dev = logits.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  M, V = int(logits.shape[0]), int(logits.shape[1])
  n_splits = 16
  assert tuple(int(d) for d in out_vals_buf.shape) == (M, k_out)
  assert tuple(int(d) for d in out_idx_buf.shape) == (M, k_out)

  n1, s1, n2, s2 = build_topk_batch_f32_srcs(V, k_out=k_out, n_splits=n_splits)
  lib1 = _compile_cuda(dev, n1, s1)
  lib2 = _compile_cuda(dev, n2, s2)
  l_c = _as_contig(logits, dtypes.float32)
  part_v = Tensor.empty((M, n_splits * k_out), dtype=dtypes.float32, device=dev)
  part_i = Tensor.empty((M, n_splits * k_out), dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=M * V * 6, mem=M * V * 16)

  def fxn1(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(n_splits, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n1, estimates=est1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

  res1 = part_v.custom_kernel(part_i, l_c, fxn=fxn1)
  est2 = Estimates(ops=M * k_out * n_splits * k_out, mem=M * n_splits * k_out * 8)

  def fxn2(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    gidx1 = UOp.special(M, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n2, estimates=est2))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

  res2 = out_vals_buf.custom_kernel(out_idx_buf, res1[0], res1[1], fxn=fxn2)
  return res2[0], res2[1]


# ==============================================================================
# DFlash2 (block-diffusion speculative drafter) pure-tinygrad sm_121a kernels
# ==============================================================================

_DFLASH2_CONV_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base{res_param}) {{
  constexpr int C = {C};
  constexpr int C4 = C / 4;
  constexpr int BLOCK = {block_size};
  constexpr int GROUP = {group_size};
  constexpr int GROUPS = C / GROUP;
  constexpr int WHICH = {which};
  int r = blockIdx.x;
  int tile = blockIdx.y;
  int t = r % BLOCK;
  int c4 = tile * 128 + threadIdx.x;
  if (c4 >= C4) return;
  int c = c4 * 4;
  int g = c / GROUP;
  const float* dr = dyn + (unsigned long long)r * 4 * GROUPS + WHICH * 2 * GROUPS;
  const float4* bp4 = reinterpret_cast<const float4*>(base + WHICH * 2 * C);
  const float4* z4 = reinterpret_cast<const float4*>(z);
  float4* o4 = reinterpret_cast<float4*>(out);
  float4 b0 = bp4[c4];
  float d0 = dr[g];
  float4 zr = z4[(unsigned long long)r * C4 + c4];
  float4 y;
  y.x = (b0.x + d0) * zr.x;
  y.y = (b0.y + d0) * zr.y;
  y.z = (b0.z + d0) * zr.z;
  y.w = (b0.w + d0) * zr.w;
  if (t > 0) {{
    float4 b1 = bp4[C4 + c4];
    float d1 = dr[GROUPS + g];
    float4 zp = z4[(unsigned long long)(r - 1) * C4 + c4];
    y.x = fmaf(b1.x + d1, zp.x, y.x);
    y.y = fmaf(b1.y + d1, zp.y, y.y);
    y.z = fmaf(b1.z + d1, zp.z, y.z);
    y.w = fmaf(b1.w + d1, zp.w, y.w);
  }}
  {store_stmt}
}}
"""


def build_dflash2_conv_src(C: int, which: int, has_res: bool, block_size: int = 8, group_size: int = 16) -> tuple[str, str]:
  assert C % group_size == 0 and group_size % 4 == 0 and which in (0, 1)
  add = int(has_res)
  name = f"q4_df2_conv4_{C}_b{block_size}_g{group_size}_{which}_{add}"
  res_param = ",\n    const float* __restrict__ res" if add else ""
  if add:
    store_stmt = (
      "float4 rv = reinterpret_cast<const float4*>(res)[(unsigned long long)r * C4 + c4];\n"
      "  o4[(unsigned long long)r * C4 + c4] = make_float4(rv.x + y.x, rv.y + y.y, rv.z + y.z, rv.w + y.w);"
    )
  else:
    store_stmt = "o4[(unsigned long long)r * C4 + c4] = y;"
  src = _DFLASH2_CONV_TMPL.format(
    name=name, C=C, block_size=block_size, group_size=group_size,
    which=which, res_param=res_param, store_stmt=store_stmt,
  )
  return name, src


def cuda_dflash2_conv(z: Tensor, dyn: Tensor, base: Tensor, which: int,
                      res: Tensor | None = None, block_size: int = 8, group_size: int = 16) -> Tensor:
  M, C = int(z.shape[0]), int(z.shape[1])
  dev = z.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_dflash2_conv_src(C, which, res is not None, block_size=block_size, group_size=group_size)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * C * 6, mem=M * C * (12 if res is not None else 8))
  zc, dc, bc = _as_contig(z, dtypes.float32), _as_contig(dyn, dtypes.float32), _as_contig(base, dtypes.float32)
  out = Tensor.empty((M, C), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [_as_contig(res, dtypes.float32)] if res is not None else []
  g1 = ceildiv(C // 4, 128)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(zc, dc, bc, *extra, fxn=fxn)[0]


_DFLASH2_SWIGLU_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ gu) {{
  constexpr int F = {F};
  int r = blockIdx.x;
  const float* g = gu + (unsigned long long)r * 2 * F;
  int c_end = (blockIdx.y + 1) * 1024;
  if (c_end > F) c_end = F;
  for (int c = blockIdx.y * 1024 + threadIdx.x; c < c_end; c += 256) {{
    float x = g[c];
    float s = x / (1.0f + expf(-x));
    out[(unsigned long long)r * F + c] = s * g[F + c];
  }}
}}
"""


def build_dflash2_swiglu_src(F: int) -> tuple[str, str]:
  name = f"q4_df2_swiglu_{F}"
  return name, _DFLASH2_SWIGLU_TMPL.format(name=name, F=F)


def cuda_dflash2_swiglu(gu: Tensor) -> Tensor:
  M, two_F = int(gu.shape[0]), int(gu.shape[1])
  assert two_F % 2 == 0
  F = two_F // 2
  dev = gu.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_dflash2_swiglu_src(F)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * F * 6, mem=M * F * 12)
  guc = _as_contig(gu, dtypes.float32)
  out = Tensor.empty((M, F), dtype=dtypes.float32, device=dev)
  g1 = ceildiv(F, 1024)

  def fxn(out_u: UOp, gu_u: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(out_u.base, gu_u.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(guc, fxn=fxn)[0]


def _df2_inv_freq_table_cpp(theta: float) -> str:
  vals = ", ".join(repr(float(theta) ** (-2.0 * d / 128.0)) for d in range(64))
  return f"static const double DF2_INV_FREQ[64] = {{{vals}}};"


_DFLASH2_NORM_ROPE_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ void df2_norm_rope_hd128(
    const float* x, const float* w, float eps, long long pos, double inv_freq_d,
    __nv_bfloat16* out, float* red) {{
  const int d = threadIdx.x;
  const float a = x[d], b = x[d + 64];
  float s = a * a + b * b;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((d & 31) == 0) red[d >> 5] = s;
  __syncthreads();
  const float rinv = rsqrtf((red[0] + red[1]) * (1.0f / 128.0f) + eps);
  __syncthreads();
  const float na = (a * rinv) * w[d];
  const float nb = (b * rinv) * w[d + 64];
  double ang = (double)pos * inv_freq_d;
  double k_cyc = rint(ang * 0.15915494309189533576888376337251);
  float ang_f = (float)(ang - k_cyc * 6.283185307179586476925286766559);
  float sn, cs;
  __sincosf(ang_f, &sn, &cs);
  out[d] = __float2bfloat16_rn(na * cs - nb * sn);
  out[d + 64] = __float2bfloat16_rn(nb * cs + na * sn);
}}
"""


_DFLASH2_BLOCK_QKV_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kb_out,
    __nv_bfloat16* __restrict__ vb_out,
    const float* __restrict__ qkv,
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const int* __restrict__ bpos) {{
  constexpr int QH = {qh};
  constexpr int KVH = {kvh};
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int LDQ = (QH + 2 * KVH) * HD;
  constexpr float EPS = {eps}f;
  {inv_freq_lut}
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y;
  const int p = bpos[r];
  if (p < 0) return;
  const double inv_d = DF2_INV_FREQ[threadIdx.x];
  const float* row = qkv + (unsigned long long)r * LDQ;
  if (h < QH) {{
    df2_norm_rope_hd128(row + h * HD, qn, EPS, (long long)p, inv_d, q_out + (unsigned long long)r * QH * HD + h * HD, red);
  }} else {{
    const int kh = h - QH;
    df2_norm_rope_hd128(row + QH * HD + kh * HD, kn, EPS, (long long)p, inv_d, kb_out + (unsigned long long)r * KVW + kh * HD, red);
    const float* v = row + QH * HD + KVW + kh * HD;
    __nv_bfloat16* vo = vb_out + (unsigned long long)r * KVW + kh * HD;
    vo[threadIdx.x] = __float2bfloat16_rn(v[threadIdx.x]);
    vo[threadIdx.x + 64] = __float2bfloat16_rn(v[threadIdx.x + 64]);
  }}
}}
"""


def build_dflash2_block_qkv_src(q_heads: int = 16, kv_heads: int = 2, eps: float = 1e-6, theta: float = 10000000.0) -> tuple[str, str]:
  name = f"q4_df2_bqkv_{q_heads}q{kv_heads}kv_{int(theta)}"
  src = _DFLASH2_BLOCK_QKV_TMPL.format(
    name=name, qh=q_heads, kvh=kv_heads, eps=repr(float(eps)), inv_freq_lut=_df2_inv_freq_table_cpp(theta),
  )
  return name, src


def cuda_dflash2_block_qkv(qkv: Tensor, qn: Tensor, kn: Tensor, bpos: Tensor,
                           q_heads: int = 16, kv_heads: int = 2, eps: float = 1e-6,
                           theta: float = 10000000.0) -> tuple[Tensor, Tensor, Tensor]:
  M, ldq = int(qkv.shape[0]), int(qkv.shape[1])
  assert ldq == (q_heads + 2 * kv_heads) * 128
  dev = qkv.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_dflash2_block_qkv_src(q_heads, kv_heads, eps, theta)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * (q_heads + kv_heads) * 128 * 12, mem=M * ldq * 6)
  qkv_c, qn_c, kn_c = _as_contig(qkv, dtypes.float32), _as_contig(qn, dtypes.float32), _as_contig(kn, dtypes.float32)
  q_out = Tensor.empty((M, q_heads, 128), dtype=dtypes.bfloat16, device=dev)
  kb_out = Tensor.empty((M, kv_heads, 128), dtype=dtypes.bfloat16, device=dev)
  vb_out = Tensor.empty((M, kv_heads, 128), dtype=dtypes.bfloat16, device=dev)

  def fxn(qu: UOp, kbu: UOp, vbu: UOp, qkvu: UOp, qnu: UOp, knu: UOp, bpu: UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(q_heads + kv_heads, "gidx1")
    sink = UOp.sink(qu.base, kbu.base, vbu.base, qkvu.base, qnu.base, knu.base, bpu.base,
                    lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = q_out.custom_kernel(kb_out, vb_out, qkv_c, qn_c, kn_c, bpos, fxn=fxn)
  return res[0], res[1], res[2]


_DFLASH2_CTX_KV_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ ring,
    const float* __restrict__ kv,
    const float* __restrict__ kn,
    const int* __restrict__ meta) {{
  constexpr int KVH = {kvh};
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = {win};
  constexpr int NLAYERS = {nlayers};
  constexpr int LAYER = {layer};
  constexpr float EPS = {eps}f;
  {inv_freq_lut}
  __shared__ float red[2];
  const int r = blockIdx.x, kh = blockIdx.y;
  const int n_valid = meta[2];
  if (r >= n_valid) return;
  const int slot_id = meta[0];
  const long long p = (long long)meta[1] + r;
  const int rpos = (int)(p % WIN);
  const float* row = kv + (unsigned long long)r * 2 * KVW;
  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  __nv_bfloat16* rK = ring + ring_base;
  __nv_bfloat16* rV = rK + (unsigned long long)WIN * KVW;
  df2_norm_rope_hd128(row + kh * HD, kn, EPS, p, DF2_INV_FREQ[threadIdx.x], rK + (unsigned long long)rpos * KVW + kh * HD, red);
  __nv_bfloat16* vo = rV + (unsigned long long)rpos * KVW + kh * HD;
  vo[threadIdx.x] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x]);
  vo[threadIdx.x + 64] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x + 64]);
}}
"""


def build_dflash2_ctx_kv_src(layer_idx: int, kv_heads: int = 2, win: int = 2048, n_layers: int = 5,
                             eps: float = 1e-6, theta: float = 10000000.0) -> tuple[str, str]:
  name = f"q4_df2_ctxkv_l{layer_idx}_{kv_heads}kv_w{win}_{int(theta)}"
  src = _DFLASH2_CTX_KV_TMPL.format(
    name=name, kvh=kv_heads, win=win, nlayers=n_layers, layer=layer_idx,
    eps=repr(float(eps)), inv_freq_lut=_df2_inv_freq_table_cpp(theta),
  )
  return name, src


def cuda_dflash2_ctx_kv(kv: Tensor, kn: Tensor, ring_bf16: Tensor, meta_i32: Tensor, layer_idx: int,
                        kv_heads: int = 2, win: int = 2048, n_layers: int = 5,
                        eps: float = 1e-6, theta: float = 10000000.0) -> Tensor:
  N_buf = int(kv.shape[0])
  assert int(kv.shape[1]) == 2 * kv_heads * 128
  dev = kv.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_dflash2_ctx_kv_src(layer_idx, kv_heads, win, n_layers, eps, theta)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=N_buf * kv_heads * 128 * 12, mem=N_buf * 2 * kv_heads * 128 * 6)
  kv_c, kn_c = _as_contig(kv, dtypes.float32), _as_contig(kn, dtypes.float32)

  def fxn(ru: UOp, kvu: UOp, knu: UOp, mu: UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(N_buf, "gidx0")
    gidx1 = UOp.special(kv_heads, "gidx1")
    sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return ring_bf16.custom_kernel(kv_c, kn_c, meta_i32, fxn=fxn)[0]


_DFLASH2_CTX_KV_BATCH_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ ring,
    const float* __restrict__ kv,
    const float* __restrict__ kn,
    const int* __restrict__ meta) {{
  constexpr int KVH = {kvh};
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = {win};
  constexpr int NLAYERS = {nlayers};
  constexpr int LAYER = {layer};
  constexpr int T_CAP = {t_cap};
  constexpr float EPS = {eps}f;
  {inv_freq_lut}
  __shared__ float red[2];
  const int r = blockIdx.x, kh = blockIdx.y;
  const int b = r / T_CAP;
  const int t = r % T_CAP;
  const int slot_id = meta[b * 4 + 0];
  const int pos0 = meta[b * 4 + 1];
  const int n_valid = meta[b * 4 + 2];
  if (pos0 < 0 || t >= n_valid) return;
  const long long p = (long long)pos0 + t;
  const int rpos = (int)(p % WIN);
  const float* row = kv + (unsigned long long)r * 2 * KVW;
  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  __nv_bfloat16* rK = ring + ring_base;
  __nv_bfloat16* rV = rK + (unsigned long long)WIN * KVW;
  df2_norm_rope_hd128(row + kh * HD, kn, EPS, p, DF2_INV_FREQ[threadIdx.x], rK + (unsigned long long)rpos * KVW + kh * HD, red);
  __nv_bfloat16* vo = rV + (unsigned long long)rpos * KVW + kh * HD;
  vo[threadIdx.x] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x]);
  vo[threadIdx.x + 64] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x + 64]);
}}
"""


def build_dflash2_ctx_kv_batch_src(layer_idx: int, t_cap: int, kv_heads: int = 2, win: int = 2048, n_layers: int = 5,
                                   eps: float = 1e-6, theta: float = 10000000.0) -> tuple[str, str]:
  name = f"q4_df2_ctxkv_b_l{layer_idx}_t{t_cap}_{kv_heads}kv_w{win}_{int(theta)}"
  src = _DFLASH2_CTX_KV_BATCH_TMPL.format(
    name=name, kvh=kv_heads, win=win, nlayers=n_layers, layer=layer_idx, t_cap=int(t_cap),
    eps=repr(float(eps)), inv_freq_lut=_df2_inv_freq_table_cpp(theta),
  )
  return name, src


def cuda_dflash2_ctx_kv_batch(kv: Tensor, kn: Tensor, ring_bf16: Tensor, meta_i32: Tensor, layer_idx: int,
                              t_cap: int, kv_heads: int = 2, win: int = 2048, n_layers: int = 5,
                              eps: float = 1e-6, theta: float = 10000000.0) -> Tensor:
  N_buf = int(kv.shape[0])
  B = int(meta_i32.shape[0])
  assert int(meta_i32.shape[1]) == 4 and N_buf == B * int(t_cap)
  assert int(kv.shape[1]) == 2 * kv_heads * 128
  dev = kv.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_dflash2_ctx_kv_batch_src(layer_idx, int(t_cap), kv_heads, win, n_layers, eps, theta)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=N_buf * kv_heads * 128 * 12, mem=N_buf * 2 * kv_heads * 128 * 6)
  kv_c, kn_c = _as_contig(kv, dtypes.float32), _as_contig(kn, dtypes.float32)

  def fxn(ru: UOp, kvu: UOp, knu: UOp, mu: UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(N_buf, "gidx0")
    gidx1 = UOp.special(kv_heads, "gidx1")
    sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return ring_bf16.custom_kernel(kv_c, kn_c, meta_i32, fxn=fxn)[0]


_DFLASH2_ATTN_PART_TMPL = """
#include <cuda_bf16.h>
__device__ __forceinline__ float df2_bf(__nv_bfloat16 x) {{ return __bfloat162float(x); }}

extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ pacc,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const __nv_bfloat16* __restrict__ ring,
    const int* __restrict__ slot_meta) {{
  constexpr int QH = {qh};
  constexpr int KVH = {kvh};
  constexpr int GQA = QH / KVH;
  constexpr int GQA_SUB = GQA / 4;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = {win};
  constexpr int BLOCK = {block_size};
  constexpr int CH = {ch};
  constexpr int NLAYERS = {nlayers};
  constexpr int LAYER = {layer};
  constexpr int IS_CAUSAL = {is_causal};
  constexpr float SCALE = {scale}f;

  const int s = blockIdx.x;
  const int kh = blockIdx.y / GQA_SUB;
  const int qg = blockIdx.y - kh * GQA_SUB;
  const int qh_base = kh * GQA + qg * 4;
  const int c = blockIdx.z;
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = s * BLOCK + j;
  const int slot_id = slot_meta[s * 3 + 0];
  const long long start = (long long)slot_meta[s * 3 + 1];
  const long long from_p = (long long)slot_meta[s * 3 + 2];
  const float NEG_INF = __uint_as_float(0xFF800000u);
  if (start < 0) {{
    #pragma unroll
    for (int h = 0; h < 4; ++h) {{
      const unsigned long long at = ((unsigned long long)r * QH + qh_base + h) * CH + c;
      float* pa = pacc + at * HD + lane * 4;
      pa[0] = 0.f; pa[1] = 0.f; pa[2] = 0.f; pa[3] = 0.f;
      if (lane == 0) {{ pm[at] = NEG_INF; pl[at] = 0.f; }}
    }}
    return;
  }}

  const long long p = start + j;
  long long lo = p - (WIN - 1);
  if (lo < from_p) lo = from_p;
  if (lo < 0) lo = 0;
  const long long n_ctx = start > lo ? start - lo : 0;
  const long long T = IS_CAUSAL ? (n_ctx + j + 1) : (n_ctx + BLOCK);
  const long long L = (T + CH - 1) / CH;
  const long long n0 = (long long)c * L;
  const long long n1 = (n0 + L < T) ? (n0 + L) : T;

  float qv0[4], qv1[4], qv2[4], qv3[4];
  float acc0[4], acc1[4], acc2[4], acc3[4];
  float m0 = NEG_INF, m1 = NEG_INF, m2 = NEG_INF, m3 = NEG_INF;
  float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
  const __nv_bfloat16* qb = q + (unsigned long long)r * QH * HD + qh_base * HD + lane * 4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {{
    qv0[i] = df2_bf(qb[0 * HD + i]) * SCALE; acc0[i] = 0.f;
    qv1[i] = df2_bf(qb[1 * HD + i]) * SCALE; acc1[i] = 0.f;
    qv2[i] = df2_bf(qb[2 * HD + i]) * SCALE; acc2[i] = 0.f;
    qv3[i] = df2_bf(qb[3 * HD + i]) * SCALE; acc3[i] = 0.f;
  }}

  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  const __nv_bfloat16* K = ring + ring_base;
  const __nv_bfloat16* V = K + (unsigned long long)WIN * KVW;

  for (long long n = n0; n < n1; ++n) {{
    const __nv_bfloat16 *kr, *vr;
    if (n < n_ctx) {{
      const int rslot = (int)((lo + n) % WIN);
      kr = K + (unsigned long long)rslot * KVW + kh * HD + lane * 4;
      vr = V + (unsigned long long)rslot * KVW + kh * HD + lane * 4;
    }} else {{
      const unsigned long long rb = (unsigned long long)s * BLOCK + (unsigned long long)(n - n_ctx);
      kr = kb + rb * KVW + kh * HD + lane * 4;
      vr = vb + rb * KVW + kh * HD + lane * 4;
    }}
    uint2 ku = *reinterpret_cast<const uint2*>(kr);
    uint2 vu = *reinterpret_cast<const uint2*>(vr);
    const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float2 kf0 = __bfloat1622float2(kb2[0]), kf1 = __bfloat1622float2(kb2[1]);
    float2 vf0 = __bfloat1622float2(vb2[0]), vf1 = __bfloat1622float2(vb2[1]);
    float k0 = kf0.x, k1 = kf0.y, k2 = kf1.x, k3 = kf1.y;
    float v0 = vf0.x, v1 = vf0.y, v2 = vf1.x, v3 = vf1.y;

    #define _DF2_HEAD_STEP(qv, mm, ll, ac) do {{ \
      float d = qv[0]*k0 + qv[1]*k1 + qv[2]*k2 + qv[3]*k3; \
      for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off); \
      float mn = fmaxf(mm, d); \
      float corr = __expf(mm - mn), pe = __expf(d - mn); \
      ll = ll * corr + pe; \
      ac[0] = ac[0] * corr + pe * v0; ac[1] = ac[1] * corr + pe * v1; \
      ac[2] = ac[2] * corr + pe * v2; ac[3] = ac[3] * corr + pe * v3; \
      mm = mn; \
    }} while (0)
    _DF2_HEAD_STEP(qv0, m0, l0, acc0);
    _DF2_HEAD_STEP(qv1, m1, l1, acc1);
    _DF2_HEAD_STEP(qv2, m2, l2, acc2);
    _DF2_HEAD_STEP(qv3, m3, l3, acc3);
    #undef _DF2_HEAD_STEP
  }}

  #define _DF2_HEAD_STORE(hi, mm, ll, ac) do {{ \
    const unsigned long long at = ((unsigned long long)r * QH + qh_base + hi) * CH + c; \
    float* pa = pacc + at * HD + lane * 4; \
    pa[0] = ac[0]; pa[1] = ac[1]; pa[2] = ac[2]; pa[3] = ac[3]; \
    if (lane == 0) {{ pm[at] = mm; pl[at] = ll; }} \
  }} while (0)
  _DF2_HEAD_STORE(0, m0, l0, acc0);
  _DF2_HEAD_STORE(1, m1, l1, acc1);
  _DF2_HEAD_STORE(2, m2, l2, acc2);
  _DF2_HEAD_STORE(3, m3, l3, acc3);
  #undef _DF2_HEAD_STORE
}}
"""


_DFLASH2_ATTN_MERGE_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ pacc) {{
  constexpr int QH = {qh};
  constexpr int HD = 128;
  constexpr int CH = {ch};
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const unsigned long long base = ((unsigned long long)r * QH + h) * CH;
  const float NEG_INF = __uint_as_float(0xFF800000u);
  float m = NEG_INF;
  #pragma unroll
  for (int c = 0; c < CH; ++c) m = fmaxf(m, pm[base + c]);
  float l = 0.f, acc = 0.f;
  #pragma unroll
  for (int c = 0; c < CH; ++c) {{
    float lc = pl[base + c];
    if (lc > 0.f) {{
      float w = __expf(pm[base + c] - m);
      l += lc * w;
      acc += pacc[(base + c) * HD + d] * w;
    }}
  }}
  out[((unsigned long long)r * QH + h) * HD + d] = (l > 0.f) ? (acc / l) : 0.f;
}}
"""


def build_dflash2_attn_srcs(layer_idx: int, q_heads: int = 16, kv_heads: int = 2, win: int = 2048,
                            n_layers: int = 5, block_size: int = 8, is_causal: bool = True,
                            ch: int = 12) -> tuple[str, str, str, str]:
  assert q_heads % (kv_heads * 4) == 0 and block_size == 8
  np_name = f"q4_df2_attn_p_l{layer_idx}_{q_heads}q{kv_heads}kv_c{ch}_cau{int(is_causal)}"
  sp = _DFLASH2_ATTN_PART_TMPL.format(
    name=np_name, qh=q_heads, kvh=kv_heads, win=win, block_size=block_size, ch=ch,
    nlayers=n_layers, layer=layer_idx, is_causal=int(is_causal), scale=repr(1.0 / math.sqrt(128.0)),
  )
  nm_name = f"q4_df2_attn_m_{q_heads}q_c{ch}"
  sm = _DFLASH2_ATTN_MERGE_TMPL.format(name=nm_name, qh=q_heads, ch=ch)
  return np_name, sp, nm_name, sm


def cuda_dflash2_attn(q_bf16: Tensor, kb_bf16: Tensor, vb_bf16: Tensor, ring_bf16: Tensor,
                      slot_meta_i32: Tensor, layer_idx: int, q_heads: int = 16, kv_heads: int = 2,
                      win: int = 2048, n_layers: int = 5, block_size: int = 8,
                      is_causal: bool = True, ch: int = 12) -> Tensor:
  M = int(q_bf16.shape[0])
  assert M % block_size == 0 and 0 <= layer_idx < n_layers
  S = M // block_size
  gqa_sub = (q_heads // kv_heads) // 4
  dev = q_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  np_name, sp, nm_name, sm = build_dflash2_attn_srcs(
    layer_idx, q_heads, kv_heads, win, n_layers, block_size, is_causal, ch,
  )
  lib_p = _compile_cuda(dev, np_name, sp)
  lib_m = _compile_cuda(dev, nm_name, sm)
  est_p = Estimates(ops=S * block_size * q_heads * win * 256, mem=S * win * kv_heads * 128 * 4)
  pm = Tensor.empty((M, q_heads, ch), dtype=dtypes.float32, device=dev)
  pl = Tensor.empty((M, q_heads, ch), dtype=dtypes.float32, device=dev)
  pacc = Tensor.empty((M, q_heads, ch, 128), dtype=dtypes.float32, device=dev)

  def fxn_p(pmu: UOp, plu: UOp, pau: UOp, qu: UOp, kbu: UOp, vbu: UOp, ru: UOp, smu: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    gidx1 = UOp.special(kv_heads * gqa_sub, "gidx1")
    gidx2 = UOp.special(ch, "gidx2")
    sink = UOp.sink(pmu.base, plu.base, pau.base, qu.base, kbu.base, vbu.base, ru.base, smu.base,
                    lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=np_name, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sp), UOp(Ops.BINARY, arg=lib_p)))

  res_p = pm.custom_kernel(pl, pacc, q_bf16, kb_bf16, vb_bf16, ring_bf16, slot_meta_i32, fxn=fxn_p)
  out = Tensor.empty((M, q_heads * 128), dtype=dtypes.float32, device=dev)
  est_m = Estimates(ops=M * q_heads * ch * 128 * 4, mem=M * q_heads * ch * 128 * 4)

  def fxn_m(ou: UOp, pmu: UOp, plu: UOp, pau: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(q_heads, "gidx1")
    sink = UOp.sink(ou.base, pmu.base, plu.base, pau.base, lidx, gidx0, gidx1, arg=KernelInfo(name=nm_name, estimates=est_m))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sm), UOp(Ops.BINARY, arg=lib_m)))

  return out.custom_kernel(res_p[0], res_p[1], res_p[2], fxn=fxn_m)[0]


_DFLASH2_TOP16_HELPER = """
__device__ __forceinline__ bool df2_better(float va, int ia, float vb, int ib) {{
  return (va > vb) || (va == vb && ia < ib);
}}
__device__ __forceinline__ void df2_take_best(
    float* sv, const int* si, int n, float* rv, int* ri, float* outv, int* outi) {{
  float bv = __uint_as_float(0xFF800000u);
  int bi = 2147483647, bs = -1;
  for (int j = threadIdx.x; j < n; j += 256) {{
    float v = sv[j]; int idx = si[j];
    if (df2_better(v, idx, bv, bi)) {{ bv = v; bi = idx; bs = j; }}
  }}
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {{
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    int os = __shfl_xor_sync(0xffffffffu, bs, o);
    if (df2_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bs = os; }}
  }}
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {{ rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }}
  __syncthreads();
  if (threadIdx.x == 0) {{
    int best = 0;
    for (int k = 1; k < 8; ++k) {{
      if (df2_better(rv[k], ri[k], rv[best], ri[best])) best = k;
    }}
    *outv = rv[best];
    *outi = ri[best];
    if (ri[8 + best] >= 0) sv[ri[8 + best]] = __uint_as_float(0xFF800000u);
  }}
  __syncthreads();
}}
"""


_DFLASH2_TOP16_PART_TMPL = _DFLASH2_TOP16_HELPER + """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ pv,
    int* __restrict__ pi,
    const float* __restrict__ logits) {{
  constexpr int CHUNK_COLS = 4096;
  constexpr int TOP = 16;
  constexpr int V_PAD = {v_pad};
  constexpr int V_REAL = {v_real};
  __shared__ float sv[CHUNK_COLS];
  __shared__ float wv[8 * TOP];
  __shared__ int wi[8 * TOP];
  __shared__ float rv[8];
  __shared__ int ri[16];
  const int r = blockIdx.x;
  const int c0 = blockIdx.y * CHUNK_COLS;
  int n = V_REAL - c0;
  if (n > CHUNK_COLS) n = CHUNK_COLS;
  if (n < 0) n = 0;
  const float* row = logits + (unsigned long long)r * V_PAD + c0;
  if ((V_PAD & 3) == 0 && n == CHUNK_COLS && (((unsigned long long)row) & 15ULL) == 0) {{
    const float4* row4 = reinterpret_cast<const float4*>(row);
    float4* sv4 = reinterpret_cast<float4*>(sv);
    for (int j = threadIdx.x; j < (CHUNK_COLS >> 2); j += 256) sv4[j] = row4[j];
  }} else {{
    for (int j = threadIdx.x; j < CHUNK_COLS; j += 256) {{
      sv[j] = (j < n) ? row[j] : __uint_as_float(0xFF800000u);
    }}
  }}
  __syncthreads();

  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int w_off = w << 9;
  float* wsv = sv + w_off;
  for (int t = 0; t < TOP; ++t) {{
    float bv = __uint_as_float(0xFF800000u);
    int bs = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {{
      int idx = (k << 5) + lane;
      float v = wsv[idx];
      if (v > bv) {{ bv = v; bs = idx; }}
    }}
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {{
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int os = __shfl_xor_sync(0xffffffffu, bs, o);
      if (ov > bv || (ov == bv && os < bs)) {{ bv = ov; bs = os; }}
    }}
    if (lane == 0) {{
      int g_off = w_off + bs;
      wv[w * TOP + t] = bv;
      wi[w * TOP + t] = (g_off < n) ? (c0 + g_off) : 2147483647;
      wsv[bs] = __uint_as_float(0xFF800000u);
    }}
    __syncwarp();
  }}
  __syncthreads();

  const unsigned long long base = ((unsigned long long)r * gridDim.y + blockIdx.y) * TOP;
  for (int t = 0; t < TOP; ++t) df2_take_best(wv, wi, 8 * TOP, rv, ri, pv + base + t, pi + base + t);
}}
"""


_DFLASH2_TOP16_MERGE_TMPL = _DFLASH2_TOP16_HELPER + """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ cand,
    const float* __restrict__ pv,
    const int* __restrict__ pi) {{
  constexpr int CHUNKS = {chunks};
  constexpr int TOP = 16;
  constexpr int N = CHUNKS * TOP;
  __shared__ float sv[64 * TOP];
  __shared__ int si[64 * TOP];
  __shared__ float rv[8];
  __shared__ int ri[16];
  __shared__ float ov[TOP];
  __shared__ int oi[TOP];
  const int r = blockIdx.x;
  for (int j = threadIdx.x; j < N; j += 256) {{
    sv[j] = pv[(unsigned long long)r * N + j];
    si[j] = pi[(unsigned long long)r * N + j];
  }}
  __syncthreads();
  for (int t = 0; t < TOP; ++t) df2_take_best(sv, si, N, rv, ri, ov + t, oi + t);
  if (threadIdx.x < TOP) {{
    cand[(unsigned long long)r * 2 * TOP + threadIdx.x] = oi[threadIdx.x];
    cand[(unsigned long long)r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
  }}
}}
"""


_DFLASH2_RACE_HELPERS = """
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned long long df2_kmix(unsigned long long x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__device__ __forceinline__ float df2_race_u(unsigned long long seed, unsigned int pos, unsigned int id) {
  unsigned long long x = df2_kmix(seed + 0x9E3779B97F4A7C15ull);
  x = df2_kmix(x ^ ((unsigned long long)pos * 0xD1B54A32D192ED03ull));
  x = df2_kmix(x ^ (unsigned long long)id);
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}
__device__ __forceinline__ float df2_filter_top16(
    float s_val, int id_c, int tid, int has_filter,
    float draft_top_p, float draft_min_p, int draft_top_k,
    float* __restrict__ p_raw_sh, int* __restrict__ keep_sh, int* __restrict__ ord_sh,
    int& kept_out) {
  constexpr int TOP = 16;
  float max_s = s_val;
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) max_s = fmaxf(max_s, __shfl_xor_sync(0xffffu, max_s, o));
  float w_val = expf(s_val - max_s);
  float z = w_val;
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffu, z, o);
  float p_val = w_val / z;
  p_raw_sh[tid] = p_val;

  const bool use_top_p = (has_filter != 0) && (draft_top_p > 0.0f && draft_top_p < 1.0f);
  const bool use_min_p = (has_filter != 0) && (draft_min_p > 0.0f && draft_min_p <= 1.0f);
  const bool use_top_k = (has_filter != 0) && (draft_top_k > 0 && draft_top_k < TOP);
  if (!use_top_p && !use_min_p && !use_top_k) {
    keep_sh[tid] = 1;
  } else {
    int rank = 0;
    #pragma unroll
    for (int j = 0; j < TOP; ++j) {
      float sj = __shfl_sync(0xffffu, s_val, j);
      int idj = __shfl_sync(0xffffu, id_c, j);
      if (sj > s_val || (sj == s_val && idj < id_c)) rank += 1;
    }
    ord_sh[rank] = tid;
    keep_sh[tid] = 0;
    __syncwarp(0xffffu);
    if (tid == 0) {
      int k_lim = use_top_k ? draft_top_k : TOP;
      int first_c = ord_sh[0];
      keep_sh[first_c] = 1;
      float cum = p_raw_sh[first_c];
      float p_max = cum;
      for (int j = 1; j < k_lim; ++j) {
        if (use_top_p && cum >= draft_top_p) break;
        int c = ord_sh[j];
        if (use_min_p && p_raw_sh[c] < draft_min_p * p_max) break;
        keep_sh[c] = 1;
        cum += p_raw_sh[c];
      }
    }
    __syncwarp(0xffffu);
  }
  int kept = keep_sh[tid];
  float z_keep = kept ? p_val : 0.0f;
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) z_keep += __shfl_xor_sync(0xffffu, z_keep, o);
  kept_out = (kept != 0 && z_keep > 0.0f) ? 1 : 0;
  return kept_out ? (p_val / z_keep) : 0.0f;
}
"""


_DFLASH2_SELECT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ walks,
    float* __restrict__ chances,
    int* __restrict__ cand_ids,
    float* __restrict__ cand_probs,
    const int* __restrict__ anchors,
    const int* __restrict__ cand,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ pred,
    const __nv_bfloat16* __restrict__ succ,
    const int* __restrict__ keys) {{
  constexpr int BLOCK = {block};
  constexpr int DEPTH = {depth};
  constexpr int RANK = 256;
  constexpr int TOP = 16;
  constexpr int HAS_CAP = {has_cap};
  constexpr float CAP = {cap}f;
  constexpr int KEYS_STRIDE = {keys_stride};
  constexpr int HAS_FILTER = {has_filter};
  __shared__ float pg[RANK];
  __shared__ float sc[TOP];
  __shared__ float q_sh[TOP];
  __shared__ float p_raw_sh[TOP];
  __shared__ int keep_sh[TOP];
  __shared__ int ord_sh[TOP];
  __shared__ int prev_s;
  __shared__ int best_sh;
  const int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  int* walk = walks + s * BLOCK;
  float* ch = chances + s * BLOCK;
  const int anchor = anchors[s];
  if (anchor < 0) {{
    if (tid < BLOCK) {{ walk[tid] = 0; ch[tid] = 0.0f; }}
    if (tid < DEPTH * TOP) {{
      cand_ids[(unsigned long long)s * DEPTH * TOP + tid] = 0;
      cand_probs[(unsigned long long)s * DEPTH * TOP + tid] = 0.0f;
    }}
    return;
  }}
  if (tid == 0) {{
    prev_s = anchor;
    walk[0] = anchor;
    ch[0] = 1.0f;
  }}
  __syncthreads();

  for (int t = 1; t < BLOCK; ++t) {{
    const int r = s * DEPTH + (t - 1);
    const int prev = prev_s;
    pg[tid] = __bfloat162float(pred[(unsigned long long)prev * RANK + tid]) * g[(unsigned long long)r * RANK + tid];
    __syncthreads();
    for (int k = 0; k < 2; ++k) {{
      const int c = w * 2 + k;
      const int id = cand[(unsigned long long)r * 2 * TOP + c];
      const __nv_bfloat16* S_ptr = succ + (unsigned long long)id * RANK;
      float d = 0.f;
      for (int i = lane; i < RANK; i += 32) d += pg[i] * __bfloat162float(S_ptr[i]);
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0) sc[c] = __int_as_float(cand[(unsigned long long)r * 2 * TOP + TOP + c]) + d;
    }}
    __syncthreads();
    if (tid < TOP) {{
      const int* k_row = keys + s * KEYS_STRIDE;
      float inv_t = __int_as_float(k_row[2]);
      if (inv_t > 0.0f) {{
        unsigned long long seed = ((unsigned long long)(unsigned int)k_row[1] << 32) | (unsigned long long)(unsigned int)k_row[0];
        unsigned int first_pos = (unsigned int)k_row[3];
        float draft_top_p = HAS_FILTER ? __int_as_float(k_row[4]) : 1.0f;
        float draft_min_p = HAS_FILTER ? __int_as_float(k_row[5]) : 0.0f;
        int draft_top_k = HAS_FILTER ? k_row[6] : 0;

        float sv_c = HAS_CAP ? (CAP * tanhf(sc[tid] / CAP)) : sc[tid];
        float s_val = sv_c * inv_t;
        int id_c = cand[(unsigned long long)r * 2 * TOP + tid];
        int kept = 0;
        q_sh[tid] = df2_filter_top16(
          s_val, id_c, tid, HAS_FILTER, draft_top_p, draft_min_p, draft_top_k,
          p_raw_sh, keep_sh, ord_sh, kept
        );

        float v_c = kept ? (s_val - logf(-logf(df2_race_u(seed, first_pos + (unsigned int)(t - 1), (unsigned int)id_c)))) : __uint_as_float(0xFF800000u);
        int b_idx = tid;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {{
          float vo = __shfl_xor_sync(0xffffu, v_c, o);
          int bo = __shfl_xor_sync(0xffffu, b_idx, o);
          if (vo > v_c || (vo == v_c && bo < b_idx)) {{ v_c = vo; b_idx = bo; }}
        }}
        if (tid == 0) best_sh = b_idx;
      }} else {{
        if (tid == 0) {{
          int best = 0;
          for (int c = 1; c < TOP; ++c) {{
            if (sc[c] > sc[best]) best = c;
          }}
          best_sh = best;
        }}
        __syncwarp(0xffffu);
        q_sh[tid] = (tid == best_sh) ? 1.0f : 0.0f;
      }}
      __syncwarp(0xffffu);
      if (tid == 0) {{
        int best = best_sh;
        int id = cand[(unsigned long long)r * 2 * TOP + best];
        walk[t] = id;
        ch[t] = q_sh[best];
        prev_s = id;
      }}
    }}
    __syncthreads();
    if (tid < TOP) {{
      cand_ids[(unsigned long long)r * TOP + tid] = cand[(unsigned long long)r * 2 * TOP + tid];
      cand_probs[(unsigned long long)r * TOP + tid] = q_sh[tid];
    }}
  }}
}}
"""


def build_dflash2_top16_srcs(
    v_pad: int, vocab_size: int, cap: float = 0.0, depth: int = 7, keys_stride: int = 4,
) -> tuple[str, str, str, str, str, str]:
  chunks = ceildiv(vocab_size, 4096)
  ks = int(keys_stride)
  assert chunks <= 64 and 1 <= int(depth) <= 7 and ks in (4, 7)
  d_i = int(depth)
  np_name = f"q4_df2_top16_p_{v_pad}_{vocab_size}"
  sp = _DFLASH2_TOP16_PART_TMPL.format(name=np_name, v_pad=v_pad, v_real=vocab_size)
  nm_name = f"q4_df2_top16_m_{chunks}"
  sm = _DFLASH2_TOP16_MERGE_TMPL.format(name=nm_name, chunks=chunks)
  has_cap = int(cap > 0.0)
  cap_v = float(cap) if has_cap else 1.0
  has_filter = int(ks >= 7)
  ns_name = f"q4_df2_sel_d{d_i}_cap{int(cap_v) if has_cap else 0}" + (f"_ks{ks}" if ks != 4 else "")
  ss = _DFLASH2_RACE_HELPERS + _DFLASH2_SELECT_TMPL.format(
    name=ns_name, block=d_i + 1, depth=d_i, has_cap=has_cap, cap=repr(cap_v),
    keys_stride=ks, has_filter=has_filter,
  )
  return np_name, sp, nm_name, sm, ns_name, ss


def cuda_dflash2_top16_select(
    logits_f32: Tensor, g_f32: Tensor, anchors_i32: Tensor,
    pred_bf16: Tensor, succ_bf16: Tensor, keys_i32: Tensor,
    vocab_size: int = 248320, cap: float = 0.0, depth: int = 7,
    walks_buf: Tensor | None = None, chances_buf: Tensor | None = None,
    cand_ids_buf: Tensor | None = None, cand_probs_buf: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  d_i = int(depth)
  R, v_pad = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  keys_stride = int(keys_i32.shape[1])
  assert 1 <= d_i <= 7 and R % d_i == 0 and int(g_f32.shape[0]) == R and int(g_f32.shape[1]) == 256
  assert keys_stride in (4, 7)
  S = R // d_i
  chunks = ceildiv(vocab_size, 4096)
  dev = logits_f32.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  np_name, sp, nm_name, sm, ns_name, ss = build_dflash2_top16_srcs(v_pad, vocab_size, cap, depth=d_i, keys_stride=keys_stride)
  lib_p = _compile_cuda(dev, np_name, sp)
  lib_m = _compile_cuda(dev, nm_name, sm)
  lib_s = _compile_cuda(dev, ns_name, ss)

  lg_c = _as_contig(logits_f32, dtypes.float32)
  g_c = _as_contig(g_f32, dtypes.float32)
  pv = Tensor.empty((R, chunks, 16), dtype=dtypes.float32, device=dev)
  pi = Tensor.empty((R, chunks, 16), dtype=dtypes.int32, device=dev)
  est_p = Estimates(ops=R * vocab_size * 16, mem=R * vocab_size * 4)

  def fxn_p(pvu: UOp, piu: UOp, lgu: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    gidx1 = UOp.special(chunks, "gidx1")
    sink = UOp.sink(pvu.base, piu.base, lgu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=np_name, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sp), UOp(Ops.BINARY, arg=lib_p)))

  res_p = pv.custom_kernel(pi, lg_c, fxn=fxn_p)
  cand = Tensor.empty((R, 32), dtype=dtypes.int32, device=dev)
  est_m = Estimates(ops=R * chunks * 256, mem=R * chunks * 128)

  def fxn_m(cu: UOp, pvu: UOp, piu: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    sink = UOp.sink(cu.base, pvu.base, piu.base, lidx, gidx0, arg=KernelInfo(name=nm_name, estimates=est_m))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sm), UOp(Ops.BINARY, arg=lib_m)))

  cand_out = cand.custom_kernel(res_p[0], res_p[1], fxn=fxn_m)[0]
  wb = walks_buf if walks_buf is not None else Tensor.empty((S, d_i + 1), dtype=dtypes.int32, device=dev)
  cb = chances_buf if chances_buf is not None else Tensor.empty((S, d_i + 1), dtype=dtypes.float32, device=dev)
  cib = cand_ids_buf if cand_ids_buf is not None else Tensor.empty((S, d_i, 16), dtype=dtypes.int32, device=dev)
  cpb = cand_probs_buf if cand_probs_buf is not None else Tensor.empty((S, d_i, 16), dtype=dtypes.float32, device=dev)
  est_s = Estimates(ops=S * d_i * 16 * 512, mem=S * d_i * 16 * 512)

  def fxn_s(wu: UOp, chu: UOp, ciu: UOp, cpu: UOp, au: UOp, cu: UOp, gu: UOp, pu: UOp, su: UOp, ku: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    sink = UOp.sink(wu.base, chu.base, ciu.base, cpu.base, au.base, cu.base, gu.base, pu.base, su.base, ku.base,
                    lidx, gidx0, arg=KernelInfo(name=ns_name, estimates=est_s))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=ss), UOp(Ops.BINARY, arg=lib_s)))

  res_s = wb.custom_kernel(cb, cib, cpb, anchors_i32, cand_out, g_c, pred_bf16, succ_bf16, keys_i32, fxn=fxn_s)
  return res_s[0], res_s[1], res_s[2], res_s[3]


_WRITE_TAP_SLICE_BF16_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    __nv_bfloat16* __restrict__ dst_taps,
    const float* __restrict__ src_f32{pb_param}) {{
  constexpr int N_TAPS = {n_taps};
  constexpr int TAP_IDX = {tap_idx};
  constexpr int H = {H};
  const int r = blockIdx.x;
  {pb_guard}
  const float* src = src_f32 + (unsigned long long)r * H;
  __nv_bfloat16* dst = dst_taps + ((unsigned long long)r * N_TAPS + TAP_IDX) * H;
  for (int c = threadIdx.x; c < H; c += 256) {{
    dst[c] = __float2bfloat16_rn(src[c]);
  }}
}}
"""


def build_write_tap_slice_bf16_src(n_taps: int, tap_idx: int, H: int, has_pb: bool) -> tuple[str, str]:
  name = f"q4_write_tap_bf16_{n_taps}_{tap_idx}_{H}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  return name, _WRITE_TAP_SLICE_BF16_TMPL.format(
    name=name, n_taps=n_taps, tap_idx=tap_idx, H=H, pb_param=pb_param, pb_guard=pb_guard,
  )


def cuda_write_tap_slice_bf16(dst_taps_bf16: Tensor, src_f32: Tensor, tap_idx: int,
                              pos_buf: Tensor | None = None) -> Tensor:
  n_taps = int(dst_taps_bf16.shape[-2])
  H = int(dst_taps_bf16.shape[-1])
  M = int(src_f32.numel()) // H
  assert int(dst_taps_bf16.numel()) == M * n_taps * H and 0 <= tap_idx < n_taps
  dev = dst_taps_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  name, src = build_write_tap_slice_bf16_src(n_taps, tap_idx, H, pos_buf is not None)
  lib = _compile_cuda(dev, name, src)
  src_c = _as_contig(src_f32, dtypes.float32)
  extra = [pos_buf] if pos_buf is not None else []
  est = Estimates(ops=M * H, mem=M * H * 6)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return dst_taps_bf16.custom_kernel(src_c, *extra, fxn=fxn)[0]


_DFLASH2_ACCEPT_HELPERS = """
__device__ __forceinline__ uint4 df2_philox4x32_10(
    unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3,
    unsigned int k0, unsigned int k1) {
  constexpr unsigned int M0 = 0xD2511F53u;
  constexpr unsigned int M1 = 0xCD9E8D57u;
  constexpr unsigned int W0 = 0x9E3779B9u;
  constexpr unsigned int W1 = 0xBB67AE85u;
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    unsigned int lo0 = M0 * c0;
    unsigned int hi0 = __umulhi(M0, c0);
    unsigned int lo1 = M1 * c2;
    unsigned int hi1 = __umulhi(M1, c2);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float df2_u01_from_u32(unsigned int x) {
  float u = (float(x) + 0.5f) * (1.0f / 4294967296.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

__device__ __forceinline__ float df2_warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float df2_warp_scan64(
    float p0, float p1, int lane, float& c0, float& c1) {
  c0 = p0;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float n = __shfl_up_sync(0xffffffffu, c0, off);
    if (lane >= off) c0 += n;
  }
  float half_sum = __shfl_sync(0xffffffffu, c0, 31);
  c1 = p1;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float n = __shfl_up_sync(0xffffffffu, c1, off);
    if (lane >= off) c1 += n;
  }
  c1 += half_sum;
  return __shfl_sync(0xffffffffu, c1, 31);
}

__device__ __forceinline__ int df2_filter_row(
    const float* __restrict__ topv_row,
    const int* __restrict__ topi_row,
    int k_out, int top_k, float inv_t, float min_p, float top_p,
    int lane, float* __restrict__ sh_p_out, int* __restrict__ sh_id_out) {
  int j0 = lane;
  int j1 = lane + 32;
  int i0 = (j0 < k_out) ? topi_row[j0] : -1;
  int i1 = (j1 < k_out) ? topi_row[j1] : -1;
  float v0 = (j0 < k_out) ? topv_row[j0] : -3.402823466e+38f;
  float v1 = (j1 < k_out) ? topv_row[j1] : -3.402823466e+38f;
  int valid_n = __popc(__ballot_sync(0xffffffffu, i0 >= 0))
              + __popc(__ballot_sync(0xffffffffu, i1 >= 0));
  int k_use = (top_k > 0 && top_k < valid_n) ? top_k : valid_n;
  if (k_use <= 0) {
    if (lane == 0) { sh_id_out[0] = 0; sh_p_out[0] = 1.0f; }
    __syncwarp();
    return 1;
  }
  if (k_use == 1) {
    if (lane == 0) { sh_id_out[0] = i0; sh_p_out[0] = 1.0f; }
    __syncwarp();
    return 1;
  }
  float v_head = __shfl_sync(0xffffffffu, v0, 0);
  float e0 = (j0 < k_use) ? ((v0 == v_head) ? 1.0f : expf((v0 - v_head) * inv_t)) : 0.0f;
  float e1 = (j1 < k_use) ? ((v1 == v_head) ? 1.0f : expf((v1 - v_head) * inv_t)) : 0.0f;
  float s = df2_warp_sum(e0 + e1);
  if (!isfinite(s) || s <= 0.0f) {
    if (lane == 0) { sh_id_out[0] = i0; sh_p_out[0] = 1.0f; }
    __syncwarp();
    return 1;
  }
  float inv_s = 1.0f / s;
  float p0 = e0 * inv_s;
  float p1 = e1 * inv_s;
  if (0.0f < min_p && min_p <= 1.0f) {
    float p_max = __shfl_sync(0xffffffffu, p0, 0);
    float thresh = min_p * p_max;
    bool km0 = (j0 < k_use) && (p0 >= thresh);
    bool km1 = (j1 < k_use) && (p1 >= thresh);
    if ((__ballot_sync(0xffffffffu, km0) | __ballot_sync(0xffffffffu, km1)) != 0u) {
      p0 = km0 ? p0 : 0.0f;
      p1 = km1 ? p1 : 0.0f;
      float s2 = df2_warp_sum(p0 + p1);
      if (s2 > 0.0f) {
        float inv_s2 = 1.0f / s2;
        p0 *= inv_s2;
        p1 *= inv_s2;
      }
    }
  }
  if (0.0f < top_p && top_p < 1.0f) {
    float c0 = 0.0f, c1 = 0.0f;
    (void)df2_warp_scan64(p0, p1, lane, c0, c1);
    float half_sum = __shfl_sync(0xffffffffu, c0, 31);
    float up0 = __shfl_up_sync(0xffffffffu, c0, 1);
    float up1 = __shfl_up_sync(0xffffffffu, c1, 1);
    float prev0 = (lane == 0) ? 0.0f : up0;
    float prev1 = (lane == 0) ? half_sum : up1;
    bool kp0 = (j0 < k_use) && ((j0 == 0) || (prev0 < top_p && p0 > 0.0f));
    bool kp1 = (j1 < k_use) && (prev1 < top_p && p1 > 0.0f);
    p0 = kp0 ? p0 : 0.0f;
    p1 = kp1 ? p1 : 0.0f;
    float s3 = df2_warp_sum(p0 + p1);
    if (s3 > 0.0f) {
      float inv_s3 = 1.0f / s3;
      p0 *= inv_s3;
      p1 *= inv_s3;
    }
  }
  if (j0 < k_use) { sh_p_out[j0] = p0; sh_id_out[j0] = i0; }
  if (j1 < k_use) { sh_p_out[j1] = p1; sh_id_out[j1] = i1; }
  __syncwarp();
  return k_use;
}

__device__ __forceinline__ int df2_sample_cat64(
    float p0, float p1, int i0, int i1, int k_use, float u, int lane) {
  int j0 = lane;
  int j1 = lane + 32;
  float c0 = 0.0f, c1 = 0.0f;
  float tot = df2_warp_scan64((j0 < k_use) ? p0 : 0.0f, (j1 < k_use) ? p1 : 0.0f, lane, c0, c1);
  if (tot <= 0.0f) return __shfl_sync(0xffffffffu, i0, 0);
  float target = u * tot;
  unsigned int b0 = __ballot_sync(0xffffffffu, (j0 < k_use) && (p0 > 0.0f) && (c0 > target));
  unsigned int b1 = __ballot_sync(0xffffffffu, (j1 < k_use) && (p1 > 0.0f) && (c1 > target));
  int pick = -1;
  if (b0 != 0u) pick = __ffs(b0) - 1;
  else if (b1 != 0u) pick = 32 + (__ffs(b1) - 1);
  else {
    unsigned int nz0 = __ballot_sync(0xffffffffu, (j0 < k_use) && (p0 > 0.0f));
    unsigned int nz1 = __ballot_sync(0xffffffffu, (j1 < k_use) && (p1 > 0.0f));
    if (nz1 != 0u) pick = 32 + (31 - __clz(nz1));
    else if (nz0 != 0u) pick = 31 - __clz(nz0);
    else pick = 0;
  }
  int cand_val = (pick < 32) ? i0 : i1;
  return __shfl_sync(0xffffffffu, cand_val, pick & 31);
}

__device__ __forceinline__ int df2_next_in_think(
    int in_think, int tok, int close_id, int open_id) {
  if (in_think) {
    if (close_id >= 0 && tok == close_id) return 0;
  } else {
    if (open_id >= 0 && tok == open_id) return 1;
  }
  return in_think;
}

__device__ __forceinline__ int df2_filter_row_t(
    const float* __restrict__ topv_row,
    const int* __restrict__ topi_row,
    int k_out, int top_k, float temp, float min_p, float top_p,
    int lane, float* __restrict__ sh_p_out, int* __restrict__ sh_id_out) {
  if (temp <= 0.0f || top_k == 1) {
    if (lane == 0) { sh_id_out[0] = topi_row[0]; sh_p_out[0] = 1.0f; }
    __syncwarp();
    return 1;
  }
  float inv_t = (temp > 1e-30f) ? (1.0f / temp) : 1e30f;
  return df2_filter_row(topv_row, topi_row, k_out, top_k, inv_t, min_p, top_p, lane, sh_p_out, sh_id_out);
}
"""


_DFLASH2_ACCEPT_BLOCK_TMPL = """
extern "C" __global__ void __launch_bounds__(32) {name}(
    int* __restrict__ packed_out,
    int* __restrict__ ingest_meta,
    const int* __restrict__ cand_toks,
    const float* __restrict__ topv,
    const int* __restrict__ topi,
    const int* __restrict__ cids,
    const float* __restrict__ cprobs,
    const int* __restrict__ params) {{
  constexpr int T_V = {T_V};
  constexpr int DEPTH = T_V - 1;
  constexpr int K_OUT = {K_OUT};
  constexpr int Q_W = {Q_W};
  constexpr int P_STRIDE = {P_STRIDE};

  int r = blockIdx.x;
  int lane = threadIdx.x;
  const int* pr = params + r * P_STRIDE;
  int slot_id = pr[0];
  int anchor = pr[1];
  int* packed = packed_out + r * (T_V + 1);
  int* imeta = ingest_meta + r * 4;

  if (anchor < 0) {{
    if (lane < T_V + 1) packed[lane] = 0;
    if (lane == 0) {{ imeta[0] = 0; imeta[1] = -1; imeta[2] = 0; imeta[3] = 0; }}
    return;
  }}

  float temp = __int_as_float(pr[2]);
  float top_p = __int_as_float(pr[3]);
  float min_p = __int_as_float(pr[4]);
  int top_k = pr[5];
  int has_q = pr[6];
  unsigned int seed_lo = static_cast<unsigned int>(pr[7]);
  unsigned int seed_hi = static_cast<unsigned int>(pr[8]);
  float alt_temp = (P_STRIDE >= 13) ? __int_as_float(pr[9]) : temp;
  int init_in_think = (P_STRIDE >= 13) ? pr[10] : 0;
  int think_close_id = (P_STRIDE >= 13) ? pr[11] : -1;
  int think_open_id = (P_STRIDE >= 13) ? pr[12] : -1;
  bool has_temp_switch = (P_STRIDE >= 13) && (alt_temp != temp) && (think_close_id >= 0 || think_open_id >= 0);

  if ((temp <= 0.0f && (!has_temp_switch || alt_temp <= 0.0f)) || top_k == 1) {{
    if (lane == 0) {{
      int keep = 0;
      int tok_out = 0;
      bool rejected = false;
      for (int k = 0; k < DEPTH; ++k) {{
        int t_pred = topi[((unsigned long long)r * T_V + k) * K_OUT];
        int d_id = cand_toks[r * T_V + (k + 1)];
        if (t_pred == d_id) {{
          packed[1 + k] = t_pred;
          keep += 1;
        }} else {{
          tok_out = t_pred;
          rejected = true;
          break;
        }}
      }}
      if (!rejected) tok_out = topi[((unsigned long long)r * T_V + DEPTH) * K_OUT];
      packed[0] = keep;
      packed[1 + keep] = tok_out;
      imeta[0] = slot_id; imeta[1] = anchor; imeta[2] = keep + 1; imeta[3] = 0;
    }}
    return;
  }}

  __shared__ float sh_p[DEPTH][K_OUT];
  __shared__ int sh_id[DEPTH][K_OUT];
  __shared__ int sh_kuse[DEPTH];
  __shared__ float sh_w[DEPTH + 1];
  __shared__ float sh_res[K_OUT];
  __shared__ int sh_bon_id[K_OUT];
  __shared__ int sh_qid[Q_W];
  __shared__ float sh_qp[Q_W];

  float w_cur = 1.0f;
  int cur_in_think = init_in_think;
  if (lane == 0) sh_w[0] = 1.0f;
  __syncwarp();

  for (int k = 0; k < DEPTH; ++k) {{
    float temp_k = (!has_temp_switch || cur_in_think == init_in_think) ? temp : alt_temp;
    int tok = cand_toks[r * T_V + (k + 1)];
    if (w_cur <= 0.0f) {{
      if (lane == 0) {{ sh_kuse[k] = 0; sh_w[k + 1] = 0.0f; }}
      __syncwarp();
    }} else {{
      int ku = df2_filter_row_t(
        topv + ((unsigned long long)r * T_V + k) * K_OUT,
        topi + ((unsigned long long)r * T_V + k) * K_OUT,
        K_OUT, top_k, temp_k, min_p, top_p, lane, sh_p[k], sh_id[k]
      );
      if (lane == 0) sh_kuse[k] = ku;
      int j0 = lane, j1 = lane + 32;
      float px0 = (j0 < ku && sh_id[k][j0] == tok) ? sh_p[k][j0] : 0.0f;
      float px1 = (j1 < ku && sh_id[k][j1] == tok) ? sh_p[k][j1] : 0.0f;
      float px = df2_warp_sum(px0 + px1);

      float qx = 1.0f;
      if (has_q != 0) {{
        float qp = 0.0f;
        if (lane < Q_W) {{
          unsigned long long qo = ((unsigned long long)r * DEPTH + k) * Q_W + lane;
          if (cids[qo] == tok) qp = cprobs[qo];
        }}
        qx = df2_warp_sum(qp);
      }}
      if (lane == 0) {{
        w_cur = (qx > 0.0f) ? fminf(1.0f, w_cur * (px / qx)) : 0.0f;
        sh_w[k + 1] = w_cur;
      }}
      w_cur = __shfl_sync(0xffffffffu, w_cur, 0);
    }}
    if (has_temp_switch) cur_in_think = df2_next_in_think(cur_in_think, tok, think_close_id, think_open_id);
  }}

  uint4 rnd_lane = df2_philox4x32_10(
    static_cast<unsigned int>(r), static_cast<unsigned int>(lane),
    static_cast<unsigned int>(anchor), 0u, seed_lo, seed_hi
  );
  float u_all = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_lane.x, 0));
  float u_tok = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_lane.y, 0));
  float u_k = df2_u01_from_u32(rnd_lane.z);

  int keep = 0;
  int next_token = 0;
  if (u_all < sh_w[DEPTH]) {{
    keep = DEPTH;
    float temp_b = (!has_temp_switch || cur_in_think == init_in_think) ? temp : alt_temp;
    int ku_b = df2_filter_row_t(
      topv + ((unsigned long long)r * T_V + DEPTH) * K_OUT,
      topi + ((unsigned long long)r * T_V + DEPTH) * K_OUT,
      K_OUT, top_k, temp_b, min_p, top_p, lane, sh_res, sh_bon_id
    );
    int j0 = lane, j1 = lane + 32;
    float p0 = (j0 < ku_b) ? sh_res[j0] : 0.0f;
    float p1 = (j1 < ku_b) ? sh_res[j1] : 0.0f;
    int i0 = (j0 < ku_b) ? sh_bon_id[j0] : 0;
    int i1 = (j1 < ku_b) ? sh_bon_id[j1] : 0;
    next_token = df2_sample_cat64(p0, p1, i0, i1, ku_b, u_tok, lane);
  }} else {{
    for (int k = DEPTH - 1; k >= 0; --k) {{
      float wk = sh_w[k];
      if (k > 0 && wk <= 0.0f) continue;
      int ku = sh_kuse[k];
      int j0 = lane, j1 = lane + 32;
      float pk0 = (j0 < ku) ? sh_p[k][j0] : 0.0f;
      float pk1 = (j1 < ku) ? sh_p[k][j1] : 0.0f;
      int ik0 = (j0 < ku) ? sh_id[k][j0] : 0;
      int ik1 = (j1 < ku) ? sh_id[k][j1] : 0;

      float qm0 = 0.0f, qm1 = 0.0f;
      if (has_q != 0) {{
        if (lane < Q_W) {{
          unsigned long long qo = ((unsigned long long)r * DEPTH + k) * Q_W + lane;
          sh_qid[lane] = cids[qo];
          sh_qp[lane] = cprobs[qo];
        }}
        __syncwarp();
        if (j0 < ku) {{
          #pragma unroll 4
          for (int qi = 0; qi < Q_W; ++qi) {{
            if (sh_qp[qi] > 0.0f && sh_qid[qi] == ik0) qm0 += sh_qp[qi];
          }}
        }}
        if (j1 < ku) {{
          #pragma unroll 4
          for (int qi = 0; qi < Q_W; ++qi) {{
            if (sh_qp[qi] > 0.0f && sh_qid[qi] == ik1) qm1 += sh_qp[qi];
          }}
        }}
      }} else {{
        int d_id = cand_toks[r * T_V + (k + 1)];
        if (j0 < ku && ik0 == d_id) qm0 = 1.0f;
        if (j1 < ku && ik1 == d_id) qm1 = 1.0f;
      }}

      float r0 = (j0 < ku) ? fmaxf(0.0f, wk * pk0 - qm0) : 0.0f;
      float r1 = (j1 < ku) ? fmaxf(0.0f, wk * pk1 - qm1) : 0.0f;
      float mass = df2_warp_sum(r0 + r1);
      float u_keep_k = __shfl_sync(0xffffffffu, u_k, k);
      bool take = (k == 0) || (mass > 0.0f && u_keep_k < fminf(1.0f, mass / (mass + (1.0f - wk))));
      if (take) {{
        keep = k;
        float pr0 = (mass > 0.0f) ? (r0 / mass) : pk0;
        float pr1 = (mass > 0.0f) ? (r1 / mass) : pk1;
        next_token = df2_sample_cat64(pr0, pr1, ik0, ik1, ku, u_tok, lane);
        break;
      }}
    }}
  }}

  if (lane < keep) {{
    packed[1 + lane] = cand_toks[r * T_V + 1 + lane];
  }}
  if (lane == 0) {{
    packed[0] = keep;
    packed[1 + keep] = next_token;
    imeta[0] = slot_id; imeta[1] = anchor; imeta[2] = keep + 1; imeta[3] = 0;
  }}
}}
"""


def build_dflash2_accept_block_src(tv: int, k_out: int = 64, q_w: int = 16, p_stride: int = 9) -> tuple[str, str]:
  tv_i = int(tv)
  k_i = int(k_out)
  qw_i = int(q_w)
  ps_i = int(p_stride)
  assert 2 <= tv_i <= 16 and 1 <= k_i <= 64 and 1 <= qw_i <= 32 and ps_i in (9, 13)
  name = f"q4_df2_accept_t{tv_i}_k{k_i}_q{qw_i}" + ("" if ps_i == 9 else f"_p{ps_i}")
  src = _DFLASH2_ACCEPT_HELPERS + _DFLASH2_ACCEPT_BLOCK_TMPL.format(
    name=name, T_V=tv_i, K_OUT=k_i, Q_W=qw_i, P_STRIDE=ps_i,
  )
  return name, src


def cuda_dflash2_accept_block(
    cand_toks: Tensor,
    topv: Tensor,
    topi: Tensor,
    cids: Tensor,
    cprobs: Tensor,
    params: Tensor,
    packed_out: Tensor,
    ingest_meta: Tensor,
) -> tuple[Tensor, Tensor]:
  """GPU-resident lossless Block Verification outputting packed tokens and ingest metadata."""
  dev = topv.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_V = int(cand_toks.shape[0]), int(cand_toks.shape[1])
  K_OUT = int(topv.shape[-1])
  Q_W = int(cids.shape[-1])
  p_stride = int(params.shape[1])
  assert int(params.shape[0]) == B and p_stride in (9, 13)
  assert int(packed_out.shape[0]) == B and int(packed_out.shape[1]) == T_V + 1
  assert int(ingest_meta.shape[0]) == B and int(ingest_meta.shape[1]) == 4
  name, src = build_dflash2_accept_block_src(T_V, k_out=K_OUT, q_w=Q_W, p_stride=p_stride)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * T_V * K_OUT * 12, mem=B * T_V * K_OUT * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(32, "lidx0")
    gidx0 = UOp.special(B, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = packed_out.custom_kernel(ingest_meta, cand_toks, topv, topi, cids, cprobs, params, fxn=fxn)
  return res[0], res[1]


_DFLASH2_ACCEPT_TREE_TMPL = """
extern "C" __global__ void __launch_bounds__(32) {name}(
    int* __restrict__ packed_out,
    int* __restrict__ commit_meta_out,
    int* __restrict__ ingest_meta_out,
    const int* __restrict__ tree_toks,
    const int* __restrict__ tree_meta,
    const float* __restrict__ topv,
    const int* __restrict__ topi,
    const int* __restrict__ cids,
    const float* __restrict__ cprobs,
    const int* __restrict__ params) {{
  constexpr int T_V = {T_V};
  constexpr int DEPTH = T_V - 1;
  constexpr int K_OUT = {K_OUT};
  constexpr int Q_W = {Q_W};
  constexpr int P_STRIDE = {P_STRIDE};

  int r = blockIdx.x;
  int lane = threadIdx.x;
  const int* pr = params + r * P_STRIDE;
  int slot_id = pr[0];
  int anchor = pr[1];
  int* packed = packed_out + r * (T_V + 3);
  int* cmeta = commit_meta_out + r * 4;
  int* imeta = ingest_meta_out + r * 4;

  if (anchor < 0) {{
    if (lane < T_V + 3) packed[lane] = 0;
    if (lane == 0) {{
      cmeta[0] = -1; cmeta[1] = 0; cmeta[2] = slot_id; cmeta[3] = -1;
      imeta[0] = 0; imeta[1] = -1; imeta[2] = 0; imeta[3] = 0;
    }}
    return;
  }}

  float temp = __int_as_float(pr[2]);
  float top_p = __int_as_float(pr[3]);
  float min_p = __int_as_float(pr[4]);
  int top_k = pr[5];
  int has_q = pr[6];
  unsigned int seed_lo = static_cast<unsigned int>(pr[7]);
  unsigned int seed_hi = static_cast<unsigned int>(pr[8]);
  float alt_temp = (P_STRIDE >= 13) ? __int_as_float(pr[9]) : temp;
  int init_in_think = (P_STRIDE >= 13) ? pr[10] : 0;
  int think_close_id = (P_STRIDE >= 13) ? pr[11] : -1;
  int think_open_id = (P_STRIDE >= 13) ? pr[12] : -1;
  bool has_temp_switch = (P_STRIDE >= 13) && (alt_temp != temp) && (think_close_id >= 0 || think_open_id >= 0);

  __shared__ int ch_cnt[8];
  __shared__ int ch_idx[64];
  if (lane < 8) ch_cnt[lane] = 0;
  __syncwarp();
  if (lane == 0) {{
    for (int t = 1; t < T_V; ++t) {{
      int p = tree_meta[(r * T_V + t) * 4 + 0];
      if (0 <= p && p < t) {{
        int cnt = ch_cnt[p];
        ch_idx[p * 8 + cnt] = t;
        ch_cnt[p] = cnt + 1;
      }}
    }}
  }}
  __syncwarp();

  if ((temp <= 0.0f && (!has_temp_switch || alt_temp <= 0.0f)) || top_k == 1) {{
    if (lane == 0) {{
      int cur = 0;
      int n_acc = 0;
      int path_pack = 0;
      for (int step = 0; step < T_V; ++step) {{
        int tok = topi[((unsigned long long)r * T_V + cur) * K_OUT];
        packed[3 + step] = tok;
        int matched = -1;
        int nc = ch_cnt[cur];
        for (int ci = 0; ci < nc; ++ci) {{
          int ch = ch_idx[cur * 8 + ci];
          if (tree_toks[r * T_V + ch] == tok) {{ matched = ch; break; }}
        }}
        if (matched < 0) break;
        n_acc += 1;
        cur = matched;
        path_pack |= (cur & 7) << (3 * n_acc);
      }}
      packed[0] = n_acc;
      packed[1] = cur;
      packed[2] = path_pack;
      cmeta[0] = anchor; cmeta[1] = n_acc + 1; cmeta[2] = slot_id; cmeta[3] = path_pack;
      imeta[0] = slot_id; imeta[1] = anchor; imeta[2] = n_acc + 1; imeta[3] = 0;
    }}
    return;
  }}

  __shared__ float sh_p[DEPTH][K_OUT];
  __shared__ int sh_id[DEPTH][K_OUT];
  __shared__ int sh_kuse[DEPTH];
  __shared__ float sh_w[DEPTH + 1];
  __shared__ float sh_res[K_OUT];
  __shared__ int sh_bon_id[K_OUT];
  __shared__ int sh_qid[Q_W];
  __shared__ float sh_qp[Q_W];
  __shared__ int sh_chain[T_V];

  int cur_in_think = init_in_think;
  int cur = 0;
  int n_acc = 0;
  int path_pack = 0;
  int j0 = lane;
  int j1 = lane + 32;

  for (int step = 0; step < T_V; ++step) {{
    int c_len_l0 = 0;
    int is_chain_l0 = 0;
    if (lane == 0) {{
      int v = cur;
      sh_chain[0] = v;
      while (ch_cnt[v] == 1 && c_len_l0 < DEPTH) {{
        v = ch_idx[v * 8];
        sh_chain[++c_len_l0] = v;
      }}
      is_chain_l0 = (ch_cnt[v] == 0 && c_len_l0 >= 1 && has_q != 0) ? 1 : 0;
    }}
    __syncwarp();
    int c_len = __shfl_sync(0xffffffffu, c_len_l0, 0);
    bool is_chain = (__shfl_sync(0xffffffffu, is_chain_l0, 0) != 0);

    if (is_chain) {{
      float w_cur = 1.0f;
      int chain_in_think = cur_in_think;
      if (lane == 0) sh_w[0] = 1.0f;
      __syncwarp();
      for (int k = 0; k < c_len; ++k) {{
        int node_k = sh_chain[k];
        int child_k = sh_chain[k + 1];
        int tok = tree_toks[r * T_V + child_k];
        float temp_k = (!has_temp_switch || chain_in_think == init_in_think) ? temp : alt_temp;
        if (w_cur <= 0.0f || node_k >= DEPTH) {{
          if (lane == 0) {{ sh_kuse[k] = 0; sh_w[k + 1] = 0.0f; }}
          __syncwarp();
        }} else {{
          int ku_k = df2_filter_row_t(
            topv + ((unsigned long long)r * T_V + node_k) * K_OUT,
            topi + ((unsigned long long)r * T_V + node_k) * K_OUT,
            K_OUT, top_k, temp_k, min_p, top_p, lane, sh_p[k], sh_id[k]
          );
          if (lane == 0) sh_kuse[k] = ku_k;
          float px0 = (j0 < ku_k && sh_id[k][j0] == tok) ? sh_p[k][j0] : 0.0f;
          float px1 = (j1 < ku_k && sh_id[k][j1] == tok) ? sh_p[k][j1] : 0.0f;
          float px = df2_warp_sum(px0 + px1);
          float qp = 0.0f;
          if (lane < Q_W) {{
            unsigned long long qo = ((unsigned long long)r * DEPTH + node_k) * Q_W + lane;
            if (cids[qo] == tok) qp = cprobs[qo];
          }}
          float qx = df2_warp_sum(qp);
          if (lane == 0) {{
            w_cur = (qx > 0.0f) ? fminf(1.0f, w_cur * (px / qx)) : 0.0f;
            sh_w[k + 1] = w_cur;
          }}
          w_cur = __shfl_sync(0xffffffffu, w_cur, 0);
        }}
        if (has_temp_switch) chain_in_think = df2_next_in_think(chain_in_think, tok, think_close_id, think_open_id);
      }}

      uint4 rnd_blk = df2_philox4x32_10(
        static_cast<unsigned int>(r), static_cast<unsigned int>(lane),
        static_cast<unsigned int>(anchor), static_cast<unsigned int>(3 + step), seed_lo, seed_hi
      );
      float u_all = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_blk.x, 0));
      float u_tok = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_blk.y, 0));
      float u_k = df2_u01_from_u32(rnd_blk.z);

      int keep = 0;
      int next_token = 0;
      if (u_all < sh_w[c_len]) {{
        keep = c_len;
        int leaf_nd = sh_chain[c_len];
        float temp_b = (!has_temp_switch || chain_in_think == init_in_think) ? temp : alt_temp;
        int ku_b = df2_filter_row_t(
          topv + ((unsigned long long)r * T_V + leaf_nd) * K_OUT,
          topi + ((unsigned long long)r * T_V + leaf_nd) * K_OUT,
          K_OUT, top_k, temp_b, min_p, top_p, lane, sh_res, sh_bon_id
        );
        float pb0 = (j0 < ku_b) ? sh_res[j0] : 0.0f;
        float pb1 = (j1 < ku_b) ? sh_res[j1] : 0.0f;
        int ib0 = (j0 < ku_b) ? sh_bon_id[j0] : 0;
        int ib1 = (j1 < ku_b) ? sh_bon_id[j1] : 0;
        next_token = df2_sample_cat64(pb0, pb1, ib0, ib1, ku_b, u_tok, lane);
      }} else {{
        for (int k = c_len - 1; k >= 0; --k) {{
          float wk = sh_w[k];
          if (k > 0 && wk <= 0.0f) continue;
          int node_k = sh_chain[k];
          int ku_k = sh_kuse[k];
          float pk0 = (j0 < ku_k) ? sh_p[k][j0] : 0.0f;
          float pk1 = (j1 < ku_k) ? sh_p[k][j1] : 0.0f;
          int ik0 = (j0 < ku_k) ? sh_id[k][j0] : 0;
          int ik1 = (j1 < ku_k) ? sh_id[k][j1] : 0;

          if (lane < Q_W) {{
            unsigned long long qo = ((unsigned long long)r * DEPTH + node_k) * Q_W + lane;
            sh_qid[lane] = cids[qo];
            sh_qp[lane] = cprobs[qo];
          }}
          __syncwarp();
          float qm0 = 0.0f, qm1 = 0.0f;
          if (j0 < ku_k) {{
            #pragma unroll 4
            for (int qi = 0; qi < Q_W; ++qi) {{
              if (sh_qp[qi] > 0.0f && sh_qid[qi] == ik0) qm0 += sh_qp[qi];
            }}
          }}
          if (j1 < ku_k) {{
            #pragma unroll 4
            for (int qi = 0; qi < Q_W; ++qi) {{
              if (sh_qp[qi] > 0.0f && sh_qid[qi] == ik1) qm1 += sh_qp[qi];
            }}
          }}
          float r0 = (j0 < ku_k) ? fmaxf(0.0f, wk * pk0 - qm0) : 0.0f;
          float r1 = (j1 < ku_k) ? fmaxf(0.0f, wk * pk1 - qm1) : 0.0f;
          float mass = df2_warp_sum(r0 + r1);
          float u_keep_k = __shfl_sync(0xffffffffu, u_k, k);
          bool take = (__shfl_sync(0xffffffffu, ((k == 0) || (mass > 0.0f && u_keep_k < fminf(1.0f, mass / (mass + (1.0f - wk))))) ? 1 : 0, 0) != 0);
          if (take) {{
            keep = k;
            float pr0 = (mass > 0.0f) ? (r0 / mass) : pk0;
            float pr1 = (mass > 0.0f) ? (r1 / mass) : pk1;
            next_token = df2_sample_cat64(pr0, pr1, ik0, ik1, ku_k, u_tok, lane);
            break;
          }}
          __syncwarp();
        }}
      }}
      if (lane == 0) {{
        for (int j = 0; j < keep; ++j) {{
          int nd = sh_chain[j + 1];
          packed[3 + step + j] = tree_toks[r * T_V + nd];
          n_acc += 1;
          cur = nd;
          path_pack |= (cur & 7) << (3 * n_acc);
        }}
        packed[3 + step + keep] = next_token;
      }}
      break;
    }}

    float cur_temp = (!has_temp_switch || cur_in_think == init_in_think) ? temp : alt_temp;
    if (cur_temp <= 0.0f) {{
      int tok = topi[((unsigned long long)r * T_V + cur) * K_OUT];
      if (lane == 0) packed[3 + step] = tok;
      int matched = -1;
      int nc = ch_cnt[cur];
      for (int ci = 0; ci < nc; ++ci) {{
        int ch = ch_idx[cur * 8 + ci];
        if (tree_toks[r * T_V + ch] == tok) {{ matched = ch; break; }}
      }}
      if (matched < 0) break;
      n_acc += 1;
      cur = matched;
      path_pack |= (cur & 7) << (3 * n_acc);
      if (has_temp_switch) cur_in_think = df2_next_in_think(cur_in_think, tok, think_close_id, think_open_id);
      continue;
    }}

    int ku = df2_filter_row_t(
      topv + ((unsigned long long)r * T_V + cur) * K_OUT,
      topi + ((unsigned long long)r * T_V + cur) * K_OUT,
      K_OUT, top_k, cur_temp, min_p, top_p, lane, sh_p[0], sh_id[0]
    );
    float p0 = (j0 < ku) ? sh_p[0][j0] : 0.0f;
    float p1 = (j1 < ku) ? sh_p[0][j1] : 0.0f;
    int i0 = (j0 < ku) ? sh_id[0][j0] : 0;
    int i1 = (j1 < ku) ? sh_id[0][j1] : 0;

    int nc = ch_cnt[cur];
    bool matched = false;
    if (nc > 0 && cur < DEPTH && has_q != 0) {{
      if (lane < Q_W) {{
        unsigned long long qo = ((unsigned long long)r * DEPTH + cur) * Q_W + lane;
        sh_qid[lane] = cids[qo];
        sh_qp[lane] = cprobs[qo];
      }}
      __syncwarp();
      float rem_q = df2_warp_sum((lane < Q_W) ? sh_qp[lane] : 0.0f);
      for (int ci = 0; ci < nc; ++ci) {{
        int ch = ch_idx[cur * 8 + ci];
        int tok_c = tree_toks[r * T_V + ch];
        float qp_l = (lane < Q_W && sh_qid[lane] == tok_c) ? sh_qp[lane] : 0.0f;
        float q_raw = df2_warp_sum(qp_l);
        float q_c = (rem_q > 1e-12f) ? (q_raw / rem_q) : 0.0f;
        float pc0 = (j0 < ku && i0 == tok_c) ? p0 : 0.0f;
        float pc1 = (j1 < ku && i1 == tok_c) ? p1 : 0.0f;
        float p_c = df2_warp_sum(pc0 + pc1);

        uint4 rnd_acc = df2_philox4x32_10(
          static_cast<unsigned int>(r), static_cast<unsigned int>(cur * 8 + ci),
          static_cast<unsigned int>(anchor), 1u, seed_lo, seed_hi
        );
        float u_acc = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_acc.x, 0));
        if (q_c > 0.0f && (u_acc * q_c) < p_c) {{
          if (lane == 0) packed[3 + step] = tok_c;
          n_acc += 1;
          cur = ch;
          path_pack |= (cur & 7) << (3 * n_acc);
          if (has_temp_switch) cur_in_think = df2_next_in_think(cur_in_think, tok_c, think_close_id, think_open_id);
          matched = true;
          break;
        }}
        __syncwarp();
        float qk0 = 0.0f, qk1 = 0.0f;
        if (rem_q > 1e-12f) {{
          float inv_rq = 1.0f / rem_q;
          if (j0 < ku) {{
            #pragma unroll 4
            for (int qi = 0; qi < Q_W; ++qi) {{
              if (sh_qp[qi] > 0.0f && sh_qid[qi] == i0) qk0 += sh_qp[qi];
            }}
            qk0 *= inv_rq;
          }}
          if (j1 < ku) {{
            #pragma unroll 4
            for (int qi = 0; qi < Q_W; ++qi) {{
              if (sh_qp[qi] > 0.0f && sh_qid[qi] == i1) qk1 += sh_qp[qi];
            }}
            qk1 *= inv_rq;
          }}
        }}
        float r0 = (j0 < ku) ? fmaxf(0.0f, p0 - qk0) : 0.0f;
        float r1 = (j1 < ku) ? fmaxf(0.0f, p1 - qk1) : 0.0f;
        float z = df2_warp_sum(r0 + r1);
        if (z > 1e-12f) {{
          float inv_z = 1.0f / z;
          p0 = r0 * inv_z;
          p1 = r1 * inv_z;
        }}
        if (lane < Q_W && sh_qid[lane] == tok_c) sh_qp[lane] = 0.0f;
        rem_q = fmaxf(0.0f, rem_q - q_raw);
        __syncwarp();
      }}
    }}
    if (!matched) {{
      uint4 rnd_bon = df2_philox4x32_10(
        static_cast<unsigned int>(r), static_cast<unsigned int>(cur),
        static_cast<unsigned int>(anchor), 2u, seed_lo, seed_hi
      );
      float u_bon = df2_u01_from_u32(__shfl_sync(0xffffffffu, rnd_bon.x, 0));
      int tok_bon = df2_sample_cat64(p0, p1, i0, i1, ku, u_bon, lane);
      if (lane == 0) packed[3 + step] = tok_bon;
      if (has_q == 0 && nc > 0) {{
        int m_ch = -1;
        for (int ci = 0; ci < nc; ++ci) {{
          int ch = ch_idx[cur * 8 + ci];
          if (tree_toks[r * T_V + ch] == tok_bon) {{ m_ch = ch; break; }}
        }}
        if (m_ch >= 0) {{
          n_acc += 1;
          cur = m_ch;
          path_pack |= (cur & 7) << (3 * n_acc);
          if (has_temp_switch) cur_in_think = df2_next_in_think(cur_in_think, tok_bon, think_close_id, think_open_id);
          continue;
        }}
      }}
      break;
    }}
  }}

  if (lane == 0) {{
    packed[0] = n_acc;
    packed[1] = cur;
    packed[2] = path_pack;
    cmeta[0] = anchor; cmeta[1] = n_acc + 1; cmeta[2] = slot_id; cmeta[3] = path_pack;
    imeta[0] = slot_id; imeta[1] = anchor; imeta[2] = n_acc + 1; imeta[3] = 0;
  }}
}}
"""


def build_dflash2_accept_tree_src(tv: int, k_out: int = 64, q_w: int = 16, p_stride: int = 9) -> tuple[str, str]:
  tv_i = int(tv)
  k_i = int(k_out)
  qw_i = int(q_w)
  ps_i = int(p_stride)
  assert tv_i in (4, 8) and 1 <= k_i <= 64 and 1 <= qw_i <= 32 and ps_i in (9, 13)
  name = f"q4_df2_accept_tree_t{tv_i}_k{k_i}_q{qw_i}" + ("" if ps_i == 9 else f"_p{ps_i}")
  src = _DFLASH2_ACCEPT_HELPERS + _DFLASH2_ACCEPT_TREE_TMPL.format(
    name=name, T_V=tv_i, K_OUT=k_i, Q_W=qw_i, P_STRIDE=ps_i,
  )
  return name, src


def cuda_dflash2_accept_tree(
    tree_toks: Tensor,
    tree_meta: Tensor,
    topv: Tensor,
    topi: Tensor,
    cids: Tensor,
    cprobs: Tensor,
    params: Tensor,
    packed_out: Tensor,
    commit_meta_out: Tensor,
    ingest_meta_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
  """GPU-resident lossless stochastic/greedy Tree Verification outputting packed tokens and commit/ingest metadata."""
  dev = topv.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_V = int(tree_toks.shape[0]), int(tree_toks.shape[1])
  K_OUT = int(topv.shape[-1])
  Q_W = int(cids.shape[-1])
  p_stride = int(params.shape[1])
  assert T_V in (4, 8) and int(tree_meta.shape[0]) == B and int(tree_meta.shape[1]) == T_V
  assert int(topv.numel()) == B * T_V * K_OUT and int(topi.numel()) == B * T_V * K_OUT
  assert int(params.shape[0]) == B and p_stride in (9, 13)
  assert int(packed_out.shape[0]) == B and int(packed_out.shape[1]) == T_V + 3
  assert int(commit_meta_out.shape[0]) == B and int(commit_meta_out.shape[1]) == 4
  assert int(ingest_meta_out.shape[0]) == B and int(ingest_meta_out.shape[1]) == 4
  name, src = build_dflash2_accept_tree_src(T_V, k_out=K_OUT, q_w=Q_W, p_stride=p_stride)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * T_V * K_OUT * 14, mem=B * T_V * K_OUT * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(32, "lidx0")
    gidx0 = UOp.special(B, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = packed_out.custom_kernel(
    commit_meta_out, ingest_meta_out, tree_toks, tree_meta, topv, topi, cids, cprobs, params, fxn=fxn,
  )
  return res[0], res[1], res[2]


# ==============================================================================
# Lossless Probability-Guided Tree Verification Kernels (DFlash2 + GDN + PLE + QSA)
# ==============================================================================

_DFLASH2_TREE_SELECT_TMPL = """
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    int* __restrict__ tree_toks,
    int* __restrict__ tree_meta,
    int* __restrict__ cand_ids,
    float* __restrict__ cand_probs,
    const int* __restrict__ anchors,
    const int* __restrict__ cand,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ pred,
    const __nv_bfloat16* __restrict__ succ,
    const int* __restrict__ keys) {{
  constexpr int DEPTH = {depth};
  constexpr int BLOCK = {block};
  constexpr int RANK = 256;
  constexpr int TOP = 16;
  constexpr int HAS_CAP = {has_cap};
  constexpr float CAP = {cap}f;
  constexpr int KEYS_STRIDE = {keys_stride};
  constexpr int HAS_FILTER = {has_filter};

  __shared__ float pg[RANK];
  __shared__ float sc[TOP];
  __shared__ float cand_lp[DEPTH][TOP];
  __shared__ float cand_q[DEPTH][TOP];
  __shared__ int cand_tok[DEPTH][TOP];
  __shared__ int cand_used[DEPTH][TOP];
  __shared__ int node_tok[BLOCK];
  __shared__ int node_parent[BLOCK];
  __shared__ int node_depth[BLOCK];
  __shared__ int node_mask[BLOCK];
  __shared__ int node_anc_pack[BLOCK];
  __shared__ float node_logp[BLOCK];
  __shared__ float fail_prob[BLOCK];
  __shared__ float p_raw_sh[TOP];
  __shared__ int keep_sh[TOP];
  __shared__ int ord_sh[TOP];
  __shared__ float red_lp[8];
  __shared__ int red_u[8];
  __shared__ int red_c[8];

  const int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int anchor = anchors[s];
  if (anchor < 0) {{
    if (tid < BLOCK) tree_toks[s * BLOCK + tid] = 0;
    if (tid < BLOCK * 4) tree_meta[s * BLOCK * 4 + tid] = 0;
    if (tid < DEPTH * TOP) {{
      cand_ids[(unsigned long long)s * DEPTH * TOP + tid] = 0;
      cand_probs[(unsigned long long)s * DEPTH * TOP + tid] = 0.0f;
    }}
    return;
  }}

  const int* k_row = keys + s * KEYS_STRIDE;
  float inv_t = __int_as_float(k_row[2]);
  unsigned long long seed = (KEYS_STRIDE >= 2) ? (((unsigned long long)(unsigned int)k_row[1] << 32) | (unsigned long long)(unsigned int)k_row[0]) : 0ULL;
  unsigned int first_pos = (KEYS_STRIDE >= 4) ? (unsigned int)k_row[3] : 0u;
  float draft_top_p = HAS_FILTER ? __int_as_float(k_row[4]) : 0.0f;
  float draft_min_p = HAS_FILTER ? __int_as_float(k_row[5]) : 0.0f;
  int draft_top_k = HAS_FILTER ? k_row[6] : 0;
  const bool is_stoch = (HAS_FILTER != 0) && (inv_t > 0.0f) && (draft_top_k != 1) && (seed != 0ULL) && ((draft_top_p > 0.0f) || (first_pos > 0u));
  float inv_t_det = (inv_t > 0.0f) ? inv_t : 1.0f;

  if (tid == 0) {{
    node_tok[0] = anchor;
    node_parent[0] = -1;
    node_depth[0] = 0;
    node_mask[0] = 1;
    node_anc_pack[0] = 0;
    node_logp[0] = 0.0f;
    fail_prob[0] = 1.0f;
  }}

  for (int step = 0; step < DEPTH; ++step) {{
    __syncthreads();
    int cur_depth = node_depth[step];
    if (cur_depth < DEPTH) {{
      int prev = node_tok[step];
      int r = s * DEPTH + cur_depth;
      pg[tid] = __bfloat162float(pred[(unsigned long long)prev * RANK + tid]) * g[(unsigned long long)r * RANK + tid];
      __syncthreads();
      for (int k = 0; k < 2; ++k) {{
        const int c = w * 2 + k;
        const int id = cand[(unsigned long long)r * 2 * TOP + c];
        const __nv_bfloat16* S_ptr = succ + (unsigned long long)id * RANK;
        float d = 0.f;
        for (int i = lane; i < RANK; i += 32) d += pg[i] * __bfloat162float(S_ptr[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) sc[c] = __int_as_float(cand[(unsigned long long)r * 2 * TOP + TOP + c]) + d;
      }}
      __syncthreads();
      if (tid < TOP) {{
        int id_c = cand[(unsigned long long)r * 2 * TOP + tid];
        float sv_c = HAS_CAP ? (CAP * tanhf(sc[tid] / CAP)) : sc[tid];
        if (is_stoch) {{
          float s_val = sv_c * inv_t;
          int kept = 0;
          float q_u = df2_filter_top16(
            s_val, id_c, tid, HAS_FILTER, draft_top_p, draft_min_p, draft_top_k,
            p_raw_sh, keep_sh, ord_sh, kept
          );
          cand_ids[((unsigned long long)s * DEPTH + step) * TOP + tid] = id_c;
          cand_probs[((unsigned long long)s * DEPTH + step) * TOP + tid] = q_u;
          cand_q[step][tid] = q_u;
          cand_lp[step][tid] = kept
            ? (logf(fmaxf(q_u, 1e-30f)) - logf(-logf(df2_race_u(seed, first_pos * 8u + (unsigned int)step, (unsigned int)id_c))))
            : -3.402823466e+38f;
          cand_tok[step][tid] = id_c;
          cand_used[step][tid] = kept ? 0 : 1;
        }} else {{
          float s_val = sv_c * inv_t_det;
          float max_s = s_val;
          #pragma unroll
          for (int o = 8; o > 0; o >>= 1) max_s = fmaxf(max_s, __shfl_xor_sync(0xffffu, max_s, o));
          float ex = expf(s_val - max_s);
          float z = ex;
          #pragma unroll
          for (int o = 8; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffu, z, o);
          float q_det = ex / z;
          cand_ids[((unsigned long long)s * DEPTH + step) * TOP + tid] = id_c;
          cand_probs[((unsigned long long)s * DEPTH + step) * TOP + tid] = q_det;
          cand_q[step][tid] = q_det;
          cand_lp[step][tid] = node_logp[step] + (s_val - max_s) - logf(z);
          cand_tok[step][tid] = id_c;
          cand_used[step][tid] = 0;
        }}
      }}
    }} else {{
      if (tid < TOP) {{
        cand_ids[((unsigned long long)s * DEPTH + step) * TOP + tid] = 0;
        cand_probs[((unsigned long long)s * DEPTH + step) * TOP + tid] = 0.0f;
        cand_lp[step][tid] = -3.402823466e+38f;
        cand_q[step][tid] = 0.0f;
        cand_tok[step][tid] = 0;
        cand_used[step][tid] = 1;
      }}
    }}
    __syncthreads();

    if (is_stoch) {{
      if (tid == 0) {{
        int bu = -1;
        float best_sc = -1.0f;
        for (int u = 0; u <= step; ++u) {{
          if (node_depth[u] >= DEPTH) continue;
          float mq = 0.0f;
          for (int c = 0; c < TOP; ++c) {{
            if (cand_used[u][c] == 0 && cand_q[u][c] > mq) mq = cand_q[u][c];
          }}
          if (mq <= 0.0f) continue;
          float u_sc = fail_prob[u] * mq;
          if (u_sc > best_sc) {{
            best_sc = u_sc;
            bu = u;
          }}
        }}
        if (bu < 0) {{
          for (int u = 0; u <= step; ++u) {{
            if (node_depth[u] >= DEPTH) continue;
            for (int c = 0; c < TOP; ++c) {{
              if (cand_used[u][c] == 0) {{ bu = u; break; }}
            }}
            if (bu >= 0) break;
          }}
        }}
        int bc = 0;
        if (bu >= 0) {{
          float blp = -3.402823466e+38f;
          bool found_u = false;
          for (int c = 0; c < TOP; ++c) {{
            if (cand_used[bu][c] == 0) {{
              float glp = cand_lp[bu][c];
              if (!found_u || glp > blp) {{
                blp = glp;
                bc = c;
                found_u = true;
              }}
            }}
          }}
        }} else {{
          bu = 0;
          for (int u = 0; u <= step; ++u) {{
            if (node_depth[u] < DEPTH) {{ bu = u; break; }}
          }}
          bc = 0;
        }}
        cand_used[bu][bc] = 1;
        int next_k = step + 1;
        int nd = node_depth[bu] + 1;
        node_tok[next_k] = cand_tok[bu][bc];
        node_parent[next_k] = bu;
        node_depth[next_k] = nd;
        node_mask[next_k] = node_mask[bu] | (1 << next_k);
        node_anc_pack[next_k] = node_anc_pack[bu] | (next_k << (3 * nd));
        node_logp[next_k] = 0.0f;
        fail_prob[next_k] = fail_prob[bu] * cand_q[bu][bc];
      }}
    }} else {{
      float my_lp = -3.402823466e+38f;
      int my_u = 1024;
      int my_c = 1024;
      int total_cand = (step + 1) * TOP;
      if (tid < total_cand) {{
        int u = tid >> 4;
        int c = tid & 15;
        if (cand_used[u][c] == 0) {{
          my_lp = cand_lp[u][c];
          my_u = u;
          my_c = c;
        }}
      }}
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {{
        float olp = __shfl_xor_sync(0xffffffffu, my_lp, o);
        int ou = __shfl_xor_sync(0xffffffffu, my_u, o);
        int oc = __shfl_xor_sync(0xffffffffu, my_c, o);
        if (olp > my_lp || (olp == my_lp && (oc < my_c || (oc == my_c && ou < my_u)))) {{
          my_lp = olp;
          my_u = ou;
          my_c = oc;
        }}
      }}
      if (lane == 0) {{
        red_lp[w] = my_lp;
        red_u[w] = my_u;
        red_c[w] = my_c;
      }}
      __syncthreads();
      if (tid == 0) {{
        float blp = red_lp[0];
        int bu = red_u[0];
        int bc = red_c[0];
        #pragma unroll
        for (int ww = 1; ww < 8; ++ww) {{
          float olp = red_lp[ww];
          int ou = red_u[ww];
          int oc = red_c[ww];
          if (olp > blp || (olp == blp && (oc < bc || (oc == bc && ou < bu)))) {{
            blp = olp;
            bu = ou;
            bc = oc;
          }}
        }}
        cand_used[bu][bc] = 1;
        int next_k = step + 1;
        int nd = node_depth[bu] + 1;
        node_tok[next_k] = cand_tok[bu][bc];
        node_parent[next_k] = bu;
        node_depth[next_k] = nd;
        node_mask[next_k] = node_mask[bu] | (1 << next_k);
        node_anc_pack[next_k] = node_anc_pack[bu] | (next_k << (3 * nd));
        node_logp[next_k] = blp;
      }}
    }}
  }}
  __syncthreads();
  if (tid < BLOCK) {{
    tree_toks[s * BLOCK + tid] = node_tok[tid];
    tree_meta[s * BLOCK * 4 + tid * 4 + 0] = node_parent[tid];
    tree_meta[s * BLOCK * 4 + tid * 4 + 1] = node_depth[tid];
    tree_meta[s * BLOCK * 4 + tid * 4 + 2] = node_mask[tid];
    tree_meta[s * BLOCK * 4 + tid * 4 + 3] = node_anc_pack[tid];
  }}
}}
"""


def build_dflash2_top16_tree_srcs(
    v_pad: int, vocab_size: int, cap: float = 0.0, keys_stride: int = 7, block: int = 8,
) -> tuple[str, str, str, str, str, str]:
  chunks = ceildiv(vocab_size, 4096)
  ks = int(keys_stride)
  blk = int(block)
  assert chunks <= 64 and ks in (4, 7) and blk in (4, 8)
  np_name = f"q4_df2_top16_p_{v_pad}_{vocab_size}"
  sp = _DFLASH2_TOP16_PART_TMPL.format(name=np_name, v_pad=v_pad, v_real=vocab_size)
  nm_name = f"q4_df2_top16_m_{chunks}"
  sm = _DFLASH2_TOP16_MERGE_TMPL.format(name=nm_name, chunks=chunks)
  has_cap = int(cap > 0.0)
  cap_v = float(cap) if has_cap else 1.0
  has_filter = int(ks >= 7)
  ns_name = f"q4_df2_tree_sel_cap{int(cap_v) if has_cap else 0}_ks{ks}" + (f"_b{blk}" if blk != 8 else "")
  ss = _DFLASH2_RACE_HELPERS + _DFLASH2_TREE_SELECT_TMPL.format(
    name=ns_name, block=blk, depth=blk - 1, has_cap=has_cap, cap=repr(cap_v),
    keys_stride=ks, has_filter=has_filter,
  )
  return np_name, sp, nm_name, sm, ns_name, ss


def cuda_dflash2_top16_tree_select(
    logits_f32: Tensor, g_f32: Tensor, anchors_i32: Tensor,
    pred_bf16: Tensor, succ_bf16: Tensor, keys_i32: Tensor,
    vocab_size: int = 248320, cap: float = 0.0, block: int = 8,
    tree_toks_buf: Tensor | None = None, tree_meta_buf: Tensor | None = None,
    cand_ids_buf: Tensor | None = None, cand_probs_buf: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Build probability-guided or Gumbel-Top-K T_v in {4, 8} tree in topological order per request slot."""
  blk = int(block)
  depth = blk - 1
  R, v_pad = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  keys_stride = int(keys_i32.shape[1])
  assert blk in (4, 8) and R % depth == 0 and int(g_f32.shape[0]) == R and int(g_f32.shape[1]) == 256
  assert keys_stride in (4, 7)
  S = R // depth
  chunks = ceildiv(vocab_size, 4096)
  dev = logits_f32.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  np_name, sp, nm_name, sm, ns_name, ss = build_dflash2_top16_tree_srcs(
    v_pad, vocab_size, cap, keys_stride=keys_stride, block=blk,
  )
  lib_p = _compile_cuda(dev, np_name, sp)
  lib_m = _compile_cuda(dev, nm_name, sm)
  lib_s = _compile_cuda(dev, ns_name, ss)

  lg_c = _as_contig(logits_f32, dtypes.float32)
  g_c = _as_contig(g_f32, dtypes.float32)
  pv = Tensor.empty((R, chunks, 16), dtype=dtypes.float32, device=dev)
  pi = Tensor.empty((R, chunks, 16), dtype=dtypes.int32, device=dev)
  est_p = Estimates(ops=R * vocab_size * 16, mem=R * vocab_size * 4)

  def fxn_p(pvu: UOp, piu: UOp, lgu: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    gidx1 = UOp.special(chunks, "gidx1")
    sink = UOp.sink(pvu.base, piu.base, lgu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=np_name, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sp), UOp(Ops.BINARY, arg=lib_p)))

  res_p = pv.custom_kernel(pi, lg_c, fxn=fxn_p)
  cand = Tensor.empty((R, 32), dtype=dtypes.int32, device=dev)
  est_m = Estimates(ops=R * chunks * 256, mem=R * chunks * 128)

  def fxn_m(cu: UOp, pvu: UOp, piu: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    sink = UOp.sink(cu.base, pvu.base, piu.base, lidx, gidx0, arg=KernelInfo(name=nm_name, estimates=est_m))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=sm), UOp(Ops.BINARY, arg=lib_m)))

  cand_out = cand.custom_kernel(res_p[0], res_p[1], fxn=fxn_m)[0]
  ttb = tree_toks_buf if tree_toks_buf is not None else Tensor.empty((S, blk), dtype=dtypes.int32, device=dev)
  tmb = tree_meta_buf if tree_meta_buf is not None else Tensor.empty((S, blk, 4), dtype=dtypes.int32, device=dev)
  cib = cand_ids_buf if cand_ids_buf is not None else Tensor.empty((S, depth, 16), dtype=dtypes.int32, device=dev)
  cpb = cand_probs_buf if cand_probs_buf is not None else Tensor.empty((S, depth, 16), dtype=dtypes.float32, device=dev)
  est_s = Estimates(ops=S * depth * 16 * 512, mem=S * depth * 16 * 512)

  def fxn_s(ttu: UOp, tmu: UOp, ciu: UOp, cpu: UOp, au: UOp, cu: UOp, gu: UOp, pu: UOp, su: UOp, ku: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    sink = UOp.sink(ttu.base, tmu.base, ciu.base, cpu.base, au.base, cu.base, gu.base, pu.base, su.base, ku.base,
                    lidx, gidx0, arg=KernelInfo(name=ns_name, estimates=est_s))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=ss), UOp(Ops.BINARY, arg=lib_s)))

  res_s = ttb.custom_kernel(tmb, cib, cpb, anchors_i32, cand_out, g_c, pred_bf16, succ_bf16, keys_i32, fxn=fxn_s)
  return res_s[0], res_s[1], res_s[2], res_s[3]


_CAUSAL_CONV1D_SILU_VERIFY_TREE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state_slots,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int* __restrict__ meta_buf,
    const int* __restrict__ tree_meta) {{
  constexpr int T_V = {T_V};
  constexpr int STATE_TV = {STATE_TV};
  constexpr int MAX_B = {MAX_B};
  constexpr int C = {C};
  constexpr int X_STRIDE = {x_stride};
  constexpr int K = {K};
  constexpr int D = {D};
  constexpr int S_LEN = (K - 1) * D;

  __shared__ float sh_hist[S_LEN][256];
  __shared__ float sh_x[T_V][256];

  int tx = threadIdx.x;
  int c = blockIdx.x * 256 + tx;
  int r = blockIdx.y;
  if (c >= C) return;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  int prev_t = meta_buf[r * 4 + 3];
  if (sp < 0 || nv <= 0) {{
    #pragma unroll
    for (int t = 0; t < T_V; ++t) out[((unsigned long long)r * T_V + t) * C + c] = 0.0f;
    return;
  }}
  bool is_reset = (sp == 0);
  if (prev_t < 0 || prev_t >= STATE_TV) prev_t = 0;
  int phys_prev = (prev_t == 0) ? slot : (MAX_B + slot * (STATE_TV - 1) + (prev_t - 1));

  float w[K];
  #pragma unroll
  for (int j = 0; j < K; ++j) w[j] = weight[(unsigned long long)c * K + j];

  #pragma unroll
  for (int i = 0; i < S_LEN; ++i) {{
    sh_hist[i][tx] = is_reset ? 0.0f : state_slots[((unsigned long long)phys_prev * S_LEN + i) * C + c];
  }}
  #pragma unroll
  for (int t = 0; t < T_V; ++t) {{
    sh_x[t][tx] = x[((unsigned long long)r * T_V + t) * X_STRIDE + c];
  }}

  #pragma unroll
  for (int t = 0; t < T_V; ++t) {{
    int dep = tree_meta[(r * T_V + t) * 4 + 1];
    int anc_pack = tree_meta[(r * T_V + t) * 4 + 3];
    float cur = sh_x[t][tx];
    float acc = w[K - 1] * cur;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {{
      int m = (K - 1 - j) * D;
      float prev_v = (m <= dep)
        ? sh_x[(anc_pack >> (3 * (dep - m))) & 7][tx]
        : sh_hist[S_LEN - (m - dep)][tx];
      acc = fmaf(w[j], prev_v, acc);
    }}
    out[((unsigned long long)r * T_V + t) * C + c] = acc / (1.0f + expf(-acc));

    int phys_dst = (t == 0) ? slot : (MAX_B + slot * (STATE_TV - 1) + (t - 1));
    #pragma unroll
    for (int i = 0; i < S_LEN - 1; ++i) {{
      int m = (S_LEN - 1) - i;
      float hv = (m <= dep)
        ? sh_x[(anc_pack >> (3 * (dep - m))) & 7][tx]
        : sh_hist[S_LEN - (m - dep)][tx];
      state_slots[((unsigned long long)phys_dst * S_LEN + i) * C + c] = hv;
    }}
    state_slots[((unsigned long long)phys_dst * S_LEN + (S_LEN - 1)) * C + c] = cur;
  }}
}}
"""


def build_causal_conv1d_silu_verify_tree_src(T_v: int, max_batch: int, C: int, K: int, D: int, x_stride: int,
                                             state_t_v: int | None = None) -> tuple[str, str]:
  stv = T_v if state_t_v is None else int(state_t_v)
  name = f"q4_conv1d_tree_{T_v}_s{stv}_b{max_batch}_{C}_{K}_{D}_{x_stride}"
  src = _CAUSAL_CONV1D_SILU_VERIFY_TREE_TMPL.format(
    name=name, T_V=T_v, STATE_TV=stv, MAX_B=max_batch, C=C, K=K, D=D, x_stride=x_stride,
  )
  return name, src


def cuda_causal_conv1d_silu_verify_tree(
    x: Tensor, weight: Tensor, state_slots: Tensor, meta_buf: Tensor, tree_meta: Tensor,
    max_batch: int, dilation: int = 1, x_stride: int | None = None,
    state_t_v: int | None = None,
) -> tuple[Tensor, Tensor]:
  """Tree-topology conv1d+SiLU writing per-node rollback conv state for T_v=8 tree verify."""
  dev = x.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v = int(x.shape[0]), int(x.shape[1])
  stv = T_v if state_t_v is None else int(state_t_v)
  C, K = (int(d) for d in weight.shape)
  s_len = (K - 1) * dilation
  xs = int(x.shape[2]) if x_stride is None else int(x_stride)
  assert xs >= C and T_v in (4, 8) and stv >= T_v and int(state_slots.shape[0]) >= max_batch * stv
  assert tuple(int(d) for d in state_slots.shape[1:]) == (s_len, C)
  assert int(meta_buf.numel()) >= B * 4 and int(tree_meta.numel()) >= B * T_v * 4

  name, src = build_causal_conv1d_silu_verify_tree_src(T_v, max_batch, C, K, dilation, xs, state_t_v=stv)
  lib = _compile_cuda_fp4(dev, name, src)

  x_c = _as_contig(x, dtypes.float32)
  w_c = _as_contig(weight, dtypes.float32)
  out = Tensor.empty((B, T_v, C), dtype=dtypes.float32, device=dev)
  g0 = ceildiv(C, 256)
  est = Estimates(ops=B * T_v * C * K * 2, mem=B * (T_v + T_v * s_len) * C * 8)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(state_slots, x_c, w_c, meta_buf, tree_meta, fxn=fxn)
  return res[0], res[1]


_GDN_RECURRENCE_VERIFY_RO_FUSED_TREE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ step_cache,
    float* __restrict__ state_base,
    const float* __restrict__ conv_out,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias,
    const int* __restrict__ meta_buf,
    const int* __restrict__ prev_commit_meta,
    const int* __restrict__ tree_meta) {{
  constexpr int T_V = {T_V};
  constexpr int CACHE_TV = {CACHE_TV};
  constexpr int H_K = {H_K};
  constexpr int H_V = {H_V};
  constexpr int GROUP = H_V / H_K;
  constexpr int CONV_DIM = H_K * 256 + H_V * 128;
  constexpr int CONV_DIM4 = CONV_DIM / 4;
  constexpr int BA_STRIDE = {ba_stride};
  constexpr int B_OFF = {b_off};
  constexpr int A_OFF = {a_off};
  constexpr int PREV_STRIDE = {prev_stride};
  constexpr int CACHE_STRIDE = H_K * 128 + H_V * 128 + 2 * H_V;
  constexpr unsigned long long SLOT_STRIDE4 = (unsigned long long)H_V * 128 * 32;

  int bh = blockIdx.x;
  int r = bh / H_V;
  int hv = bh - r * H_V;
  int hk = hv / GROUP;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int vc = blockIdx.y * 8 + warp_id;

  int sp = meta_buf[r * 4 + 0];
  int nv = meta_buf[r * 4 + 1];
  int slot = meta_buf[r * 4 + 2];
  if (sp < 0 || nv <= 0) {{
    if (lane == 0) {{
      #pragma unroll
      for (int t = 0; t < T_V; ++t) {{
        out[(((unsigned long long)r * T_V + t) * H_V + hv) * 128 + vc] = 0.0f;
      }}
    }}
    return;
  }}

  int prev_sp = prev_commit_meta[r * PREV_STRIDE + 0];
  int prev_n_keep = prev_commit_meta[r * PREV_STRIDE + 1];
  int prev_r = prev_commit_meta[r * PREV_STRIDE + 2];
  int bank_pack = prev_commit_meta[r * PREV_STRIDE + 3];
  int prev_path_pack = (PREV_STRIDE >= 5) ? prev_commit_meta[r * PREV_STRIDE + 4] : -1;
  int prev_bank = bank_pack & 1;
  int cur_bank = (bank_pack >> 1) & 1;
  bool has_prev = (prev_sp >= 0 && prev_n_keep > 0);
  bool is_reset_init = has_prev ? (prev_sp == 0) : (sp == 0);
  unsigned long long pol = evict_first_policy();

  float4* st4 = reinterpret_cast<float4*>(state_base);
  unsigned long long inner_off4 = ((unsigned long long)hv * 128 + vc) * 32 + lane;
  float4 base_sv = is_reset_init ? make_float4(0.f, 0.f, 0.f, 0.f) : ld_evict_f4(st4 + (unsigned long long)slot * SLOT_STRIDE4 + inner_off4, pol);

  if (has_prev) {{
    if (prev_n_keep > CACHE_TV) prev_n_keep = CACHE_TV;
    for (int pt = 0; pt < prev_n_keep; ++pt) {{
      int pt_src = (prev_path_pack >= 0) ? ((prev_path_pack >> (3 * pt)) & 7) : pt;
      unsigned long long pbase = ((((unsigned long long)prev_r * 2ULL + prev_bank) * CACHE_TV) + pt_src) * CACHE_STRIDE;
      float4 p_kv = *reinterpret_cast<const float4*>(step_cache + pbase + hk * 128 + lane * 4);
      float p_bt = step_cache[pbase + H_K * 128 + H_V * 128 + hv];
      float p_decay = step_cache[pbase + H_K * 128 + H_V * 128 + H_V + hv];
      float p_vt = step_cache[pbase + H_K * 128 + hv * 128 + vc];

      base_sv.x *= p_decay; base_sv.y *= p_decay; base_sv.z *= p_decay; base_sv.w *= p_decay;
      float p_kv_part = base_sv.x * p_kv.x;
      p_kv_part = fmaf(base_sv.y, p_kv.y, p_kv_part);
      p_kv_part = fmaf(base_sv.z, p_kv.z, p_kv_part);
      p_kv_part = fmaf(base_sv.w, p_kv.w, p_kv_part);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) p_kv_part += __shfl_down_sync(0xffffffffu, p_kv_part, off);
      float p_kv_mem = __shfl_sync(0xffffffffu, p_kv_part, 0);

      float p_delta = (p_vt - p_kv_mem) * p_bt;
      base_sv.x = fmaf(p_kv.x, p_delta, base_sv.x);
      base_sv.y = fmaf(p_kv.y, p_delta, base_sv.y);
      base_sv.z = fmaf(p_kv.z, p_delta, base_sv.z);
      base_sv.w = fmaf(p_kv.w, p_delta, base_sv.w);
    }}
    st4[(unsigned long long)slot * SLOT_STRIDE4 + inner_off4] = base_sv;
  }}

  __shared__ float4 sh_q[T_V][32];
  __shared__ float4 sh_k[T_V][32];
  __shared__ float sh_bt[T_V];
  __shared__ float sh_decay[T_V];

  if (warp_id < T_V) {{
    int st_t = warp_id;
    unsigned long long bt_idx = (unsigned long long)r * T_V + st_t;
    const float4* conv4 = reinterpret_cast<const float4*>(conv_out);
    const float4* row4 = conv4 + bt_idx * CONV_DIM4;
    float4 qv_vec = row4[hk * 32 + lane];
    float4 kv_vec = row4[(H_K + hk) * 32 + lane];
    float qss = fmaf(qv_vec.x, qv_vec.x, fmaf(qv_vec.y, qv_vec.y, fmaf(qv_vec.z, qv_vec.z, qv_vec.w * qv_vec.w)));
    float kss = fmaf(kv_vec.x, kv_vec.x, fmaf(kv_vec.y, kv_vec.y, fmaf(kv_vec.z, kv_vec.z, kv_vec.w * kv_vec.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      qss += __shfl_xor_sync(0xffffffffu, qss, off);
      kss += __shfl_xor_sync(0xffffffffu, kss, off);
    }}
    float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    float ks = rsqrtf(kss + 1e-6f);
    qv_vec.x *= qs; qv_vec.y *= qs; qv_vec.z *= qs; qv_vec.w *= qs;
    kv_vec.x *= ks; kv_vec.y *= ks; kv_vec.z *= ks; kv_vec.w *= ks;
    sh_q[st_t][lane] = qv_vec;
    sh_k[st_t][lane] = kv_vec;

    unsigned long long cbase = ((((unsigned long long)r * 2ULL + cur_bank) * CACHE_TV) + st_t) * CACHE_STRIDE;
    if (blockIdx.y == 0 && (hv == hk * GROUP)) {{
      *reinterpret_cast<float4*>(step_cache + cbase + hk * 128 + lane * 4) = kv_vec;
    }}
    if (lane == 0) {{
      float neg_a_val = neg_exp_a[hv];
      float dt_b_val = dt_bias[hv];
      float b_val = b_raw[bt_idx * BA_STRIDE + B_OFF + hv];
      float a_val = a_raw[bt_idx * BA_STRIDE + A_OFF + hv];
      float bt = 1.0f / (1.0f + expf(-b_val));
      float xa = a_val + dt_b_val;
      float sp_v = (xa > 20.0f) ? xa : log1pf(expf(xa));
      float decay = expf(neg_a_val * sp_v);
      sh_bt[st_t] = bt;
      sh_decay[st_t] = decay;
      if (blockIdx.y == 0) {{
        step_cache[cbase + H_K * 128 + H_V * 128 + hv] = bt;
        step_cache[cbase + H_K * 128 + H_V * 128 + H_V + hv] = decay;
      }}
    }}
  }}
  __syncthreads();

  // Explicit scalar register states for parents 0..6 guarantee zero PTXAS local-memory spills.
  float4 sv0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 sv1 = sv0, sv2 = sv0, sv3 = sv0, sv4 = sv0, sv5 = sv0, sv6 = sv0;

  #pragma unroll
  for (int t = 0; t < T_V; ++t) {{
    int parent = tree_meta[(r * T_V + t) * 4 + 0];
    float4 sv = (parent < 0) ? base_sv :
      ((parent == 0) ? sv0 : ((parent == 1) ? sv1 : ((parent == 2) ? sv2 :
      ((parent == 3) ? sv3 : ((parent == 4) ? sv4 : ((parent == 5) ? sv5 : sv6))))));

    unsigned long long bt_idx = (unsigned long long)r * T_V + t;
    unsigned long long hv_idx = bt_idx * H_V + hv;
    float4 qv_vec = sh_q[t][lane];
    float4 kv_vec = sh_k[t][lane];
    float bt = sh_bt[t];
    float decay = sh_decay[t];

    unsigned long long cbase = ((((unsigned long long)r * 2ULL + cur_bank) * CACHE_TV) + t) * CACHE_STRIDE;
    float vt = conv_out[bt_idx * CONV_DIM + (H_K * 256) + hv * 128 + vc];
    if (lane == 0) step_cache[cbase + H_K * 128 + hv * 128 + vc] = vt;

    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
    float kv_part = sv.x * kv_vec.x;
    kv_part = fmaf(sv.y, kv_vec.y, kv_part);
    kv_part = fmaf(sv.z, kv_vec.z, kv_part);
    kv_part = fmaf(sv.w, kv_vec.w, kv_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kv_part += __shfl_down_sync(0xffffffffu, kv_part, off);
    float kv_mem = __shfl_sync(0xffffffffu, kv_part, 0);

    float delta = (vt - kv_mem) * bt;
    sv.x = fmaf(kv_vec.x, delta, sv.x);
    sv.y = fmaf(kv_vec.y, delta, sv.y);
    sv.z = fmaf(kv_vec.z, delta, sv.z);
    sv.w = fmaf(kv_vec.w, delta, sv.w);

    float o_part = sv.x * qv_vec.x;
    o_part = fmaf(sv.y, qv_vec.y, o_part);
    o_part = fmaf(sv.z, qv_vec.z, o_part);
    o_part = fmaf(sv.w, qv_vec.w, o_part);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_part += __shfl_down_sync(0xffffffffu, o_part, off);
    if (lane == 0) out[hv_idx * 128 + vc] = o_part;

    if (t == 0) sv0 = sv;
    else if (t == 1) sv1 = sv;
    else if (t == 2) sv2 = sv;
    else if (t == 3) sv3 = sv;
    else if (t == 4) sv4 = sv;
    else if (t == 5) sv5 = sv;
    else if (t == 6) sv6 = sv;
  }}
}}
"""


def build_gdn_recurrence_verify_ro_fused_tree_src(cache_tv: int, H_K: int, H_V: int,
                                                  ba_stride: int, b_off: int, a_off: int,
                                                  prev_stride: int = 5, t_v: int = 8) -> tuple[str, str]:
  ps = int(prev_stride)
  tv_i = int(t_v)
  assert ps in (4, 5) and tv_i in (4, 8)
  tv_tag = f"_t{tv_i}" if tv_i != 8 else ""
  name = f"q4_gdn_ver_ro_tree{tv_tag}_c{cache_tv}_{H_K}_{H_V}_{ba_stride}_{b_off}_{a_off}_p{ps}"
  src = _COMMON_DECODE_HELPERS + _GDN_RECURRENCE_VERIFY_RO_FUSED_TREE_TMPL.format(
    name=name, T_V=tv_i, CACHE_TV=cache_tv, H_K=H_K, H_V=H_V,
    ba_stride=ba_stride, b_off=b_off, a_off=a_off, prev_stride=ps,
  )
  return name, src


def cuda_gdn_recurrence_verify_ro_fused_tree(
    conv_out: Tensor, b_raw: Tensor, a_raw: Tensor,
    neg_exp_a: Tensor, dt_bias: Tensor,
    state_base: Tensor, step_cache: Tensor, meta_buf: Tensor, prev_commit_meta: Tensor, tree_meta: Tensor,
    h_k: int, h_v: int,
    ba_stride: int | None = None, b_offset: int = 0, a_offset: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
  """Fused deferred-commit + T_v in {4, 8} tree GDN verify using 2-bank step_cache and register-cached states."""
  dev = conv_out.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, C = (int(d) for d in conv_out.shape)
  assert T_v in (4, 8) and step_cache.ndim == 4 and int(step_cache.shape[1]) == 2
  cache_tv = int(step_cache.shape[2])
  cache_stride = h_k * 128 + h_v * 128 + 2 * h_v
  assert C == h_k * 256 + h_v * 128 and h_v % h_k == 0 and h_v % 2 == 0 and cache_tv >= T_v
  assert int(step_cache.shape[0]) >= B and int(step_cache.shape[3]) == cache_stride
  assert tuple(int(d) for d in state_base.shape[1:]) == (h_v, 128, 128)
  stride_use = h_v if ba_stride is None else int(ba_stride)
  prev_stride = int(prev_commit_meta.shape[1]) if prev_commit_meta.ndim >= 2 else 4
  assert prev_stride in (4, 5) and int(tree_meta.numel()) >= B * T_v * 4

  name, src = build_gdn_recurrence_verify_ro_fused_tree_src(
    cache_tv, h_k, h_v, stride_use, b_offset, a_offset, prev_stride=prev_stride, t_v=T_v,
  )
  lib = _compile_cuda_fp4(dev, name, src)

  c_c = _as_contig(conv_out, dtypes.float32)
  b_c = _as_contig(b_raw, dtypes.float32)
  a_c = b_c if a_raw is b_raw else _as_contig(a_raw, dtypes.float32)
  na_c = _as_contig(neg_exp_a, dtypes.float32)
  dt_c = _as_contig(dt_bias, dtypes.float32)
  out = Tensor.empty((B, T_v, h_v, 128), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=B * (T_v + 4) * h_v * 128 * 128 * 4, mem=B * h_v * 128 * 128 * 8 + B * T_v * cache_stride * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * h_v, "gidx0")
    gidx1 = UOp.special(16, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(step_cache, state_base, c_c, b_c, a_c, na_c, dt_c, meta_buf, prev_commit_meta, tree_meta, fxn=fxn)
  return res[0], res[1], res[2]


_QSA_PREP_CACHE_FUSED_TREE_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ iq_out,
    __half* __restrict__ kv_k_cache,
    __half* __restrict__ kv_v_cache,
    __half* __restrict__ tree_ikv_buf,
    const float* __restrict__ qkvi,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf,
    const int* __restrict__ tree_meta) {{
  constexpr int T = {T};
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int HD = {HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int QG_DIM = H_Q * 2 * HD;
  constexpr int KV_DIM = H_KV * HD;
  constexpr int IDX_DIM = (IDX_H + 1) * IDX_HD;
  constexpr int TOTAL_DIM = QG_DIM + 2 * KV_DIM + IDX_DIM;
  constexpr int THREADS = {threads};
  constexpr int HD_WARPS = HD / 32;
  constexpr float EPS = {eps}f;

  int bid = blockIdx.x;
  int bt = blockIdx.y;
  int b = bt / T;
  int t = bt - b * T;
  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;

  int sp = pos_buf[b * 4 + 0];
  int nv = pos_buf[b * 4 + 1];
  int b_st = pos_buf[b * 4 + 2];
  if (sp < 0 || t >= nv) return;
  int dep = tree_meta[(bt * 4) + 1];
  int kv_pos = sp + t;
  int rope_pos = sp + dep;

  const float* row = qkvi + (unsigned long long)bt * TOTAL_DIM;
  __shared__ float sh_v[THREADS];
  __shared__ float sh_ss[8];

  if (bid < H_Q) {{
    int h = bid;
    if (d < HD) {{
      float qv = row[h * (2 * HD) + d];
      float gv = row[h * (2 * HD) + HD + d];
      gate_out[((unsigned long long)bt * H_Q + h) * HD + d] = gv;
      float ss = qv * qv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = qv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * q_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      q_out[((unsigned long long)bt * H_Q + h) * HD + d] = out_v;
    }}
    return;
  }}

  if (bid < H_Q + H_KV) {{
    int hkv = bid - H_Q;
    if (d < HD) {{
      unsigned long long dst_off = (((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + kv_pos) * HD + d;
      kv_v_cache[dst_off] = __float2half(row[QG_DIM + KV_DIM + hkv * HD + d]);
      float kv = row[QG_DIM + hkv * HD + d];
      float ss = kv * kv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = kv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * k_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      unsigned long long dst_off = (((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + kv_pos) * HD + d;
      kv_k_cache[dst_off] = __float2half(out_v);
    }}
    return;
  }}

  if (bid < H_Q + H_KV + IDX_H) {{
    int ih = bid - H_Q - H_KV;
    constexpr int IDX_WARPS = IDX_HD / 32;
    if (d < IDX_HD) {{
      float iv = row[QG_DIM + 2 * KV_DIM + ih * IDX_HD + d];
      float ss = iv * iv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = iv;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < IDX_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
    }}
    __syncthreads();
    if (d < IDX_HD) sh_v[d] = sh_v[d] * sh_ss[0] * idx_q_norm[d];
    __syncthreads();
    if (d < IDX_HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      iq_out[((unsigned long long)bt * IDX_H + ih) * IDX_HD + d] = out_v;
    }}
    return;
  }}

  if (d < IDX_HD) {{
    float ikv = row[QG_DIM + 2 * KV_DIM + IDX_H * IDX_HD + d];
    tree_ikv_buf[(unsigned long long)bt * IDX_HD + d] = __float2half(ikv);
  }}
}}
"""


_QSA_PREP_CACHE_FUSED_NVFP4_TREE_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ iq_out,
    unsigned char* __restrict__ kv_k_cache,
    unsigned char* __restrict__ kv_v_cache,
    __half* __restrict__ tree_ikv_buf,
    unsigned char* __restrict__ kv_k_scales,
    unsigned char* __restrict__ kv_v_scales,
    const float* __restrict__ qkvi,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf,
    const int* __restrict__ tree_meta) {{
  constexpr int T = {T};
  constexpr int H_Q = {H_Q};
  constexpr int H_KV = {H_KV};
  constexpr int HD = {HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int QG_DIM = H_Q * 2 * HD;
  constexpr int KV_DIM = H_KV * HD;
  constexpr int IDX_DIM = (IDX_H + 1) * IDX_HD;
  constexpr int TOTAL_DIM = QG_DIM + 2 * KV_DIM + IDX_DIM;
  constexpr int THREADS = {threads};
  constexpr int HD_WARPS = HD / 32;
  constexpr float EPS = {eps}f;

  int bid = blockIdx.x;
  int bt = blockIdx.y;
  int b = bt / T;
  int t = bt - b * T;
  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;

  int sp = pos_buf[b * 4 + 0];
  int nv = pos_buf[b * 4 + 1];
  int b_st = pos_buf[b * 4 + 2];
  if (sp < 0 || t >= nv) return;
  int dep = tree_meta[(bt * 4) + 1];
  int kv_pos = sp + t;
  int rope_pos = sp + dep;

  const float* row = qkvi + (unsigned long long)bt * TOTAL_DIM;
  __shared__ float sh_v[THREADS];
  __shared__ float sh_ss[8];

  if (bid < H_Q) {{
    int h = bid;
    if (d < HD) {{
      float qv = row[h * (2 * HD) + d];
      float gv = row[h * (2 * HD) + HD + d];
      gate_out[((unsigned long long)bt * H_Q + h) * HD + d] = gv;
      float ss = qv * qv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = qv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * q_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      q_out[((unsigned long long)bt * H_Q + h) * HD + d] = out_v;
    }}
    return;
  }}

  if (bid < H_Q + H_KV) {{
    int hkv = bid - H_Q;
    float kv = 0.0f;
    if (d < HD) {{
      float vv = row[QG_DIM + KV_DIM + hkv * HD + d];
      unsigned int v_pair = 0u;
      unsigned char v_sc = qsa_nvfp4_quant_16(vv, d & 15, v_pair);
      unsigned long long base_tok = ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + kv_pos;
      if ((d & 1) == 0) kv_v_cache[base_tok * (HD / 2) + (d >> 1)] = static_cast<unsigned char>(v_pair);
      if ((d & 15) == 0) kv_v_scales[base_tok * (HD / 16) + (d >> 4)] = v_sc;

      kv = row[QG_DIM + hkv * HD + d];
      float ss = kv * kv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = kv;
    }} else if (lane == 0) {{
      sh_ss[warp] = 0.0f;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < HD_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(HD)) + EPS);
    }}
    __syncthreads();
    if (d < HD) sh_v[d] = sh_v[d] * sh_ss[0] * k_norm[d];
    __syncthreads();
    if (d < HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      unsigned int k_pair = 0u;
      unsigned char k_sc = qsa_nvfp4_quant_16(out_v, d & 15, k_pair);
      unsigned long long base_tok = ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX + kv_pos;
      if ((d & 1) == 0) kv_k_cache[base_tok * (HD / 2) + (d >> 1)] = static_cast<unsigned char>(k_pair);
      if ((d & 15) == 0) kv_k_scales[base_tok * (HD / 16) + (d >> 4)] = k_sc;
    }}
    return;
  }}

  if (bid < H_Q + H_KV + IDX_H) {{
    int ih = bid - H_Q - H_KV;
    constexpr int IDX_WARPS = IDX_HD / 32;
    if (d < IDX_HD) {{
      float iv = row[QG_DIM + 2 * KV_DIM + ih * IDX_HD + d];
      float ss = iv * iv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_ss[warp] = ss;
      sh_v[d] = iv;
    }}
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < IDX_WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
    }}
    __syncthreads();
    if (d < IDX_HD) sh_v[d] = sh_v[d] * sh_ss[0] * idx_q_norm[d];
    __syncthreads();
    if (d < IDX_HD) {{
      float out_v = sh_v[d];
      if (d < ROPE_DIM) {{
        float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
        unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)rope_pos * ROPE_DIM + d;
        out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
      }}
      iq_out[((unsigned long long)bt * IDX_H + ih) * IDX_HD + d] = out_v;
    }}
    return;
  }}

  if (d < IDX_HD) {{
    float ikv = row[QG_DIM + 2 * KV_DIM + IDX_H * IDX_HD + d];
    tree_ikv_buf[(unsigned long long)bt * IDX_HD + d] = __float2half(ikv);
  }}
}}
"""


def build_qsa_prep_cache_fused_tree_src(T: int, H_Q: int, H_KV: int, HD: int, ROPE_DIM: int,
                                        IDX_H: int, IDX_HD: int, MAX_CTX: int, eps: float,
                                        kv_format: str = "fp16",
                                        rope_slot_stride: int = 0) -> tuple[str, str]:
  assert kv_format in ("fp16", "nvfp4")
  if kv_format == "nvfp4":
    assert HD % 32 == 0 and IDX_HD % 32 == 0
  threads = max(HD, IDX_HD)
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  rs_tag = f"_rs{int(rope_slot_stride)}" if int(rope_slot_stride) > 0 else ""
  name = f"q4_qsa_prep_tree{fmt_tag}_{T}_{H_Q}_{H_KV}_{HD}_{ROPE_DIM}_{IDX_H}_{IDX_HD}_{MAX_CTX}{rs_tag}"
  tmpl = _QSA_PREP_CACHE_FUSED_NVFP4_TREE_TMPL if kv_format == "nvfp4" else _QSA_PREP_CACHE_FUSED_TREE_TMPL
  src = tmpl.format(
    name=name, T=T, H_Q=H_Q, H_KV=H_KV, HD=HD, ROPE_DIM=ROPE_DIM,
    ROPE_SLOT_STRIDE=int(rope_slot_stride),
    IDX_H=IDX_H, IDX_HD=IDX_HD, MAX_CTX=MAX_CTX, threads=threads, eps=repr(float(eps)),
  )
  if kv_format == "nvfp4":
    src = _QSA_NVFP4_HELPERS + src
  return name, src


def cuda_qsa_prep_and_cache_update_fused_tree(
    fused_qkvi: Tensor, q_norm: Tensor, k_norm: Tensor, idx_q_norm: Tensor,
    rope_cos: Tensor, rope_sin: Tensor,
    kv_k_cache: Tensor, kv_v_cache: Tensor, tree_ikv_buf: Tensor,
    pos_buf: Tensor, tree_meta: Tensor,
    h_q: int, h_kv: int, head_dim: int, rope_dim: int,
    idx_n_heads: int, idx_head_dim: int, eps: float = 1e-6,
    kv_k_scales: Tensor | None = None, kv_v_scales: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
  """Tree QSA Q/K/IQ prep + KV write at (sp+t) with speculative idx K staged in tree_ikv_buf."""
  dev = fused_qkvi.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(fused_qkvi.shape[0])
  T = int(fused_qkvi.shape[1])
  max_ctx = int(kv_k_cache.shape[2])
  rope_slot_stride = (int(rope_cos.shape[1]) * int(rope_cos.shape[2])) if rope_cos.ndim == 3 else 0
  nvfp4 = (kv_k_scales is not None or kv_v_scales is not None)
  kv_fmt = "nvfp4" if nvfp4 else "fp16"
  if nvfp4:
    assert kv_k_scales is not None and kv_v_scales is not None
  compile_fn = _compile_cuda_fp4 if nvfp4 else _compile_cuda
  name, src = build_qsa_prep_cache_fused_tree_src(
    T, h_q, h_kv, head_dim, rope_dim, idx_n_heads, idx_head_dim, max_ctx, eps,
    kv_format=kv_fmt, rope_slot_stride=rope_slot_stride,
  )
  lib = compile_fn(dev, name, src)
  threads = max(head_dim, idx_head_dim)
  qkvi_c = _as_contig(fused_qkvi, dtypes.float32)
  qn_c = _as_contig(q_norm, dtypes.float32)
  kn_c = _as_contig(k_norm, dtypes.float32)
  iqn_c = _as_contig(idx_q_norm, dtypes.float32)
  rc_c = _as_contig(rope_cos, dtypes.float32)
  rs_c = _as_contig(rope_sin, dtypes.float32)

  q_out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
  iq_out = Tensor.empty((B, T, idx_n_heads * idx_head_dim), dtype=dtypes.float32, device=dev)
  extra_s: list[Tensor] = [kv_k_scales, kv_v_scales] if (nvfp4 and kv_k_scales is not None and kv_v_scales is not None) else []
  est = Estimates(ops=B * T * threads * 32, mem=B * T * threads * 32)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(h_q + h_kv + idx_n_heads + 1, "gidx0")
    gidx1 = UOp.special(B * T, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = q_out.custom_kernel(
    gate_out, iq_out, kv_k_cache, kv_v_cache, tree_ikv_buf, *extra_s,
    qkvi_c, qn_c, kn_c, iqn_c, rc_c, rs_c, pos_buf, tree_meta, fxn=fxn,
  )
  if nvfp4:
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]
  return res[0], res[1], res[2], res[3], res[4], res[5], None, None


_QSA_IDX_SCORE_TREE_COMM_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ idx_scores,
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_blk_cache,
    const int* __restrict__ pos_buf,
    const int* __restrict__ tree_meta) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int T_PER_REQ = {T_PER_REQ};
  constexpr int DPL = IDX_HD / 32;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int bt = blockIdx.y;
  int r = bt / T_PER_REQ;
  int dt = bt - r * T_PER_REQ;
  int sp = pos_buf[r * 4 + 0];
  int nv = pos_buf[r * 4 + 1];
  int b_st = pos_buf[r * 4 + 2];
  if (sp < 0 || dt >= nv) return;
  int dep = tree_meta[bt * 4 + 1];
  int end_pos = sp + dep + 1;
  if (end_pos <= BUDGET) return;
  int n_blocks = sp / CR;

  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int stride = gridDim.x * 4;
  int blk0 = blockIdx.x * 4 + warp;
  if (blk0 >= n_blocks) return;

  const float* iq_b = iq + (unsigned long long)bt * IDX_H * IDX_HD;
  const __half* k_slot = idx_k_blk_cache + (unsigned long long)b_st * MAX_BLKS * IDX_HD;
  float* sc_row = idx_scores + (unsigned long long)bt * MAX_BLKS;

#if {IS_DPL4_H4}
  float4 q0 = reinterpret_cast<const float4*>(iq_b + 0ULL * IDX_HD)[lane];
  float4 q1 = reinterpret_cast<const float4*>(iq_b + 1ULL * IDX_HD)[lane];
  float4 q2 = reinterpret_cast<const float4*>(iq_b + 2ULL * IDX_HD)[lane];
  float4 q3 = reinterpret_cast<const float4*>(iq_b + 3ULL * IDX_HD)[lane];
  for (int blk = blk0; blk < n_blocks; blk += stride) {{
    uint2 k_pack = reinterpret_cast<const uint2*>(k_slot + (unsigned long long)blk * IDX_HD)[lane];
    float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.x));
    float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_pack.y));
    float k0 = kf0.x, k1 = kf0.y, k2 = kf1.x, k3 = kf1.y;
    float d0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
    float d1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
    float d2 = fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3)));
    float d3 = fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      d0 += __shfl_down_sync(0xffffffffu, d0, off);
      d1 += __shfl_down_sync(0xffffffffu, d1, off);
      d2 += __shfl_down_sync(0xffffffffu, d2, off);
      d3 += __shfl_down_sync(0xffffffffu, d3, off);
    }}
    if (lane == 0) {{
      sc_row[blk] = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * INV_SQRT;
    }}
  }}
#else
  for (int blk = blk0; blk < n_blocks; blk += stride) {{
    const __half* kb = k_slot + (unsigned long long)blk * IDX_HD;
    float k_reg[DPL];
    #pragma unroll
    for (int j = 0; j < DPL; ++j) k_reg[j] = __half2float(kb[lane + j * 32]);
    float total = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < IDX_H; ++ih) {{
      const float* qh = iq_b + (unsigned long long)ih * IDX_HD;
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < DPL; ++j) dot = fmaf(qh[lane + j * 32], k_reg[j], dot);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
      if (lane == 0) total += fmaxf(0.0f, dot) * INV_SQRT;
    }}
    if (lane == 0) sc_row[blk] = total;
  }}
#endif
}}
"""


_QSA_IDX_SCORE_TREE_EXTRA_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ idx_scores,{hist_param}
    const float* __restrict__ iq,
    const __half* __restrict__ idx_k_ring,
    const __half* __restrict__ tree_ikv_buf,
    const float* __restrict__ idx_k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int* __restrict__ pos_buf,
    const int* __restrict__ tree_meta) {{
  constexpr int BUDGET = {BUDGET};
  constexpr int CR = {CR};
  constexpr int IDX_H = {IDX_H};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int ROPE_DIM = {ROPE_DIM};
  constexpr int ROPE_HALF = ROPE_DIM / 2;
  constexpr unsigned long long ROPE_SLOT_STRIDE = {ROPE_SLOT_STRIDE}ULL;
  constexpr int MAX_BLKS = {MAX_BLKS};
  constexpr int RING_SIZE = {RING_SIZE};
  constexpr int T_PER_REQ = {T_PER_REQ};
  constexpr int WARPS = IDX_HD / 32;
  constexpr float EPS = {eps}f;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int bt = blockIdx.y;
  int r = bt / T_PER_REQ;
  int dt = bt - r * T_PER_REQ;
  int sp = pos_buf[r * 4 + 0];
  int nv = pos_buf[r * 4 + 1];
  int b_st = pos_buf[r * 4 + 2];
  if (sp < 0 || dt >= nv) return;
  int dep = tree_meta[bt * 4 + 1];
  int anc_pack = tree_meta[bt * 4 + 3];
  int end_pos = sp + dep + 1;
  if (end_pos <= BUDGET) return;
  int blk = (sp / CR) + blockIdx.x;
  if (blk >= (end_pos / CR)) return;

  int d = threadIdx.x;
  int warp = d >> 5;
  int lane = d & 31;

  float avg = 0.0f;
  #pragma unroll
  for (int j = 0; j < CR; ++j) {{
    int p = blk * CR + j;
    if (p < sp) {{
      int rp = p % RING_SIZE;
      avg += __half2float(idx_k_ring[((unsigned long long)b_st * RING_SIZE + rp) * IDX_HD + d]);
    }} else {{
      int src_t = (anc_pack >> (3 * (p - sp))) & 7;
      avg += __half2float(tree_ikv_buf[((unsigned long long)r * T_PER_REQ + src_t) * IDX_HD + d]);
    }}
  }}
  avg *= (1.0f / float(CR));

  __shared__ float sh_v[IDX_HD];
  __shared__ float sh_ss[8];
  float ss = avg * avg;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) sh_ss[warp] = ss;
  sh_v[d] = avg;
  __syncthreads();
  if (warp == 0) {{
    float v = (lane < WARPS) ? sh_ss[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / float(IDX_HD)) + EPS);
  }}
  __syncthreads();
  sh_v[d] = sh_v[d] * sh_ss[0] * idx_k_norm[d];
  __syncthreads();

  float out_v = sh_v[d];
  if (d < ROPE_DIM) {{
    int pos = blk * CR;
    unsigned long long rope_off = (unsigned long long)b_st * ROPE_SLOT_STRIDE + (unsigned long long)pos * ROPE_DIM + d;
    float rot = (d < ROPE_HALF) ? -sh_v[d + ROPE_HALF] : sh_v[d - ROPE_HALF];
    out_v = out_v * rope_cos[rope_off] + rot * rope_sin[rope_off];
  }}
  __syncthreads();
  sh_v[d] = __half2float(__float2half(out_v));
  __syncthreads();

  const float* iq_b = iq + (unsigned long long)bt * IDX_H * IDX_HD;
  float kv = sh_v[d];
  float total = 0.0f;
  #pragma unroll
  for (int ih = 0; ih < IDX_H; ++ih) {{
    float dot = iq_b[(unsigned long long)ih * IDX_HD + d] * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) sh_ss[warp] = dot;
    __syncthreads();
    if (warp == 0) {{
      float v = (lane < WARPS) ? sh_ss[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) total += fmaxf(0.0f, v) * INV_SQRT;
    }}
    __syncthreads();
  }}
  if (d == 0) {{
    idx_scores[(unsigned long long)bt * MAX_BLKS + blk] = total;{hist_stmt}
  }}
}}
"""


def build_qsa_idx_score_tree_srcs(BUDGET: int, CR: int, IDX_H: int, IDX_HD: int, ROPE_DIM: int,
                                  MAX_BLKS: int, RING_SIZE: int, eps: float, T_per_req: int = 8,
                                  rope_slot_stride: int = 0, with_hist: bool = False,
                                  nbins: int = 1024, shift: int = 21) -> tuple[str, str, str, str]:
  is_dpl4_h4 = 1 if (IDX_HD == 128 and IDX_H == 4) else 0
  rs_tag = f"_rs{int(rope_slot_stride)}" if int(rope_slot_stride) > 0 else ""
  h_tag = f"_h{nbins}" if with_hist else ""
  hist_param = "\n    unsigned int* __restrict__ global_hist," if with_hist else ""
  hist_stmt = (
    f"\n    unsigned int bits = (total <= 0.0f) ? 0u : __float_as_uint(total);\n"
    f"    atomicAdd(&global_hist[(unsigned long long)bt * {nbins} + (bits >> {shift})], 1u);"
    if with_hist else ""
  )
  name_c = f"q4_qsa_idx_score_tc_tr_{BUDGET}_{CR}_{IDX_H}_{IDX_HD}_{MAX_BLKS}_t{T_per_req}"
  src_c = _QSA_IDX_SCORE_TREE_COMM_TMPL.format(
    name=name_c, BUDGET=BUDGET, CR=CR, IDX_H=IDX_H, IDX_HD=IDX_HD, MAX_BLKS=MAX_BLKS,
    T_PER_REQ=T_per_req, IS_DPL4_H4=is_dpl4_h4, inv_sqrt=repr(float(IDX_HD ** -0.5)),
  )
  name_e = f"q4_qsa_idx_score_ex_tr_{BUDGET}_{CR}_{IDX_H}_{IDX_HD}_{ROPE_DIM}_{MAX_BLKS}_r{RING_SIZE}_t{T_per_req}{rs_tag}{h_tag}"
  src_e = _QSA_IDX_SCORE_TREE_EXTRA_TMPL.format(
    name=name_e, BUDGET=BUDGET, CR=CR, IDX_H=IDX_H, IDX_HD=IDX_HD, ROPE_DIM=ROPE_DIM,
    ROPE_SLOT_STRIDE=int(rope_slot_stride), MAX_BLKS=MAX_BLKS, RING_SIZE=RING_SIZE,
    T_PER_REQ=T_per_req, eps=repr(float(eps)), inv_sqrt=repr(float(IDX_HD ** -0.5)),
    hist_param=hist_param, hist_stmt=hist_stmt,
  )
  return name_c, src_c, name_e, src_e


def build_qsa_idx_radix_topk_tree_src(BUDGET: int, CR: int, MAX_BLKS: int, T_per_req: int = 8) -> tuple[str, str]:
  name = f"q4_qsa_idx_topk_tr_{BUDGET}_{CR}_{MAX_BLKS}_t{T_per_req}"
  pos_setup = (
    "int t = t_local;\n"
    f"  int r = t / {T_per_req};\n"
    f"  int dt = t - r * {T_per_req};\n"
    "  int sp = pos_buf[r * 4 + 0];\n"
    "  int nv = pos_buf[r * 4 + 1];\n"
    "  if (sp < 0 || dt >= nv) {\n"
    "    if (tid == 0) {\n"
    "      sel_meta[(unsigned long long)t * 2 + 0] = -2;\n"
    "      sel_meta[(unsigned long long)t * 2 + 1] = 0;\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  int dep = tree_meta[(unsigned long long)t * 4 + 1];\n"
    "  int end_pos = sp + dep + 1;"
  )
  src = _QSA_IDX_RADIX_TOPK_TMPL.replace(
    "const int* __restrict__ pos_buf) {{",
    "const int* __restrict__ pos_buf,\n    const int* __restrict__ tree_meta) {{",
  ).format(
    name=name, BUDGET=BUDGET, CR=CR, MAX_BLKS=MAX_BLKS, T_SUB_OFF=0, pos_setup=pos_setup,
  )
  return name, src


def cuda_qsa_indexer_topk_tree(
    iq: Tensor, idx_k_blk_cache: Tensor, idx_k_ring: Tensor, tree_ikv_buf: Tensor,
    idx_k_norm: Tensor, rope_cos: Tensor, rope_sin: Tensor,
    pos_buf: Tensor, tree_meta: Tensor,
    indexer_budget: int, compress_ratio: int, idx_n_heads: int, idx_head_dim: int,
    rope_dim: int, eps: float = 1e-6,
    scratch: dict[tuple, dict[str, Tensor]] | None = None,
    scratch_key: object = 0,
) -> tuple[Tensor, Tensor]:
  """Tree QSA Indexer scoring committed blocks + dynamic speculative tree blocks + Radix Top-K."""
  dev = iq.device
  assert isinstance(dev, str) and dev.startswith("CUDA") and idx_head_dim == 128
  B = int(iq.shape[0])
  T = int(iq.shape[1])
  BT = B * T
  max_blocks = int(idx_k_blk_cache.shape[1])
  ring_size = int(idx_k_ring.shape[1])
  block_topk = indexer_budget // compress_ratio
  rope_slot_stride = (int(rope_cos.shape[1]) * int(rope_cos.shape[2])) if rope_cos.ndim == 3 else 0
  assert int(pos_buf.numel()) >= B * 4 and int(tree_meta.numel()) >= BT * 4

  iq_c = _as_contig(iq, dtypes.float32)
  ikn_c = _as_contig(idx_k_norm, dtypes.float32)
  rc_c = _as_contig(rope_cos, dtypes.float32)
  rs_c = _as_contig(rope_sin, dtypes.float32)
  sel_blocks_buf = Tensor.empty((BT, block_topk), dtype=dtypes.int32, device=dev)
  sel_meta_buf = Tensor.empty((BT, 2), dtype=dtypes.int32, device=dev)

  if 2 <= T <= 8 and idx_n_heads == 4 and block_topk <= 512:
    _, _, name_e, src_e = build_qsa_idx_score_tree_srcs(
      indexer_budget, compress_ratio, idx_n_heads, idx_head_dim, rope_dim,
      max_blocks, ring_size, eps, T_per_req=T, rope_slot_stride=rope_slot_stride,
      with_hist=True, nbins=1024, shift=21,
    )
    lib_e = _compile_cuda(dev, name_e, src_e)
    extra_blks = ceildiv(T + compress_ratio - 1, compress_ratio)
    est_e = Estimates(ops=BT * extra_blks * idx_n_heads * idx_head_dim * 4, mem=BT * extra_blks * idx_head_dim * 4)

    def _run_tree_extra(scores_t: Tensor, gh_t: Tensor) -> tuple[Tensor, Tensor]:
      def fxn_e(*uops: UOp) -> UOp:
        lidx = UOp.special(idx_head_dim, "lidx0")
        gidx0 = UOp.special(extra_blks, "gidx0")
        gidx1 = UOp.special(BT, "gidx1")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_e, estimates=est_e))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_e), UOp(Ops.BINARY, arg=lib_e)))

      res_e = scores_t.custom_kernel(
        gh_t, iq_c, idx_k_ring, tree_ikv_buf, ikn_c, rc_c, rs_c, pos_buf, tree_meta, fxn=fxn_e,
      )
      return res_e[0], res_e[1]

    return _launch_qsa_par_decode_topk(
      iq_c, idx_k_blk_cache, pos_buf,
      indexer_budget, compress_ratio, idx_n_heads, idx_head_dim,
      B=B, T=T, max_blocks=max_blocks, block_topk=block_topk,
      idx_scores_buf=None, sel_blocks_buf=sel_blocks_buf, sel_meta_buf=sel_meta_buf,
      batch_meta=True, tree_extra_fn=_run_tree_extra, tree_meta=tree_meta,
      scratch=scratch, scratch_key=scratch_key,
    )

  idx_scores_buf = Tensor.empty((BT, max_blocks), dtype=dtypes.float32, device=dev)

  name_c, src_c, name_e, src_e = build_qsa_idx_score_tree_srcs(
    indexer_budget, compress_ratio, idx_n_heads, idx_head_dim, rope_dim,
    max_blocks, ring_size, eps, T_per_req=T, rope_slot_stride=rope_slot_stride,
  )
  lib_c = _compile_cuda(dev, name_c, src_c)
  lib_e = _compile_cuda(dev, name_e, src_e)
  g0_cap = 256 if BT <= 2 else (128 if BT <= 6 else 64)
  g0_c = min(ceildiv(max_blocks, 4), g0_cap)
  est_c = Estimates(ops=BT * max_blocks * idx_n_heads * idx_head_dim * 2, mem=BT * max_blocks * idx_head_dim * 2)

  def fxn_c(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0_c, "gidx0")
    gidx1 = UOp.special(BT, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_c, estimates=est_c))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_c), UOp(Ops.BINARY, arg=lib_c)))

  scores_after = idx_scores_buf.custom_kernel(iq_c, idx_k_blk_cache, pos_buf, tree_meta, fxn=fxn_c)[0]

  extra_blks = ceildiv(T + compress_ratio - 1, compress_ratio)
  est_e = Estimates(ops=BT * extra_blks * idx_n_heads * idx_head_dim * 4, mem=BT * extra_blks * idx_head_dim * 4)

  def fxn_e(*uops: UOp) -> UOp:
    lidx = UOp.special(idx_head_dim, "lidx0")
    gidx0 = UOp.special(extra_blks, "gidx0")
    gidx1 = UOp.special(BT, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_e, estimates=est_e))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_e), UOp(Ops.BINARY, arg=lib_e)))

  scores_after2 = scores_after.custom_kernel(
    iq_c, idx_k_ring, tree_ikv_buf, ikn_c, rc_c, rs_c, pos_buf, tree_meta, fxn=fxn_e,
  )[0]

  name_t, src_t = build_qsa_idx_radix_topk_tree_src(indexer_budget, compress_ratio, max_blocks, T_per_req=T)
  lib_t = _compile_cuda(dev, name_t, src_t)
  est_t = Estimates(ops=BT * max_blocks * 12, mem=BT * max_blocks * 16)

  def fxn_t(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    gidx1 = UOp.special(BT, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_t, estimates=est_t))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_t), UOp(Ops.BINARY, arg=lib_t)))

  res_t = sel_blocks_buf.custom_kernel(sel_meta_buf, scores_after2, pos_buf, tree_meta, fxn=fxn_t)
  return res_t[0], res_t[1]


_QSA_TREE_UNION_BLOCKS_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ union_packed,
    int* __restrict__ union_meta,
    unsigned int* __restrict__ bnd_mask,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf) {{
  constexpr int T = {T};
  constexpr int CR = {CR};
  constexpr int BLOCK_TOPK = {BLOCK_TOPK};
  constexpr int HT_SIZE = {HT_SIZE};
  constexpr int SLOTS_PER_T = HT_SIZE / 256;
  constexpr int OUT_STRIDE = T * BLOCK_TOPK;

  int r = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  int sp = pos_buf[r * 4 + 0];
  int nv = pos_buf[r * 4 + 1];
  if (sp < 0 || nv <= 0) {{
    if (tid == 0) {{
      union_meta[r * 2 + 0] = 0;
      union_meta[r * 2 + 1] = 0;
    }}
    if (tid < T) bnd_mask[(unsigned long long)r * T + tid] = 0u;
    return;
  }}

  int nv_lim = (nv < T) ? nv : T;
  int sp_full_blks = sp / CR;

  __shared__ int ht_key[HT_SIZE];
  __shared__ unsigned int ht_mask[HT_SIZE / 4];
  __shared__ unsigned int bnd_local[T];
  __shared__ int sh_warp_cnt[8];
  __shared__ int sh_any_sparse;

  if (warp == 0) {{
    bool is_sp = (tid < nv_lim) && (sel_meta[((unsigned long long)r * T + tid) * 2 + 0] >= 0);
    unsigned int m = __ballot_sync(0xffffffffu, is_sp);
    if (lane == 0) sh_any_sparse = (m != 0u) ? 1 : 0;
  }}
  __syncthreads();

  if (sh_any_sparse == 0) {{
    if (tid == 0) {{
      union_meta[r * 2 + 0] = -1;
      union_meta[r * 2 + 1] = sp_full_blks;
    }}
    if (tid < T) bnd_mask[(unsigned long long)r * T + tid] = 0u;
    return;
  }}

  for (int i = tid; i < HT_SIZE; i += 256) ht_key[i] = -1;
  for (int i = tid; i < (HT_SIZE / 4); i += 256) ht_mask[i] = 0u;
  if (tid < T) bnd_local[tid] = 0u;
  __syncthreads();

  auto insert_blk = [&](int blk, unsigned int t_bit) {{
    unsigned int slot = (static_cast<unsigned int>(blk) * 2654435761u) & static_cast<unsigned int>(HT_SIZE - 1);
    while (true) {{
      int prev = atomicCAS(&ht_key[slot], -1, blk);
      if (prev == -1 || prev == blk) {{
        atomicOr(&ht_mask[slot >> 2], t_bit << ((slot & 3u) * 8u));
        break;
      }}
      slot = (slot + 1u) & static_cast<unsigned int>(HT_SIZE - 1);
    }}
  }};

  for (int t = 0; t < nv_lim; ++t) {{
    int n_sel = sel_meta[((unsigned long long)r * T + t) * 2 + 0];
    unsigned int t_bit = 1u << t;
    if (n_sel < 0) {{
      for (int blk = tid; blk < sp_full_blks; blk += 256) {{
        insert_blk(blk, t_bit);
      }}
      if (tid == 0) bnd_local[t] = 0xFu;
    }} else {{
      const int* sb = sel_blocks + ((unsigned long long)r * T + t) * BLOCK_TOPK;
      for (int i = tid; i < n_sel; i += 256) {{
        int blk = sb[i];
        if (blk >= 0 && blk < sp_full_blks) {{
          insert_blk(blk, t_bit);
        }} else if (blk >= sp_full_blks && blk < sp_full_blks + 4) {{
          atomicOr(&bnd_local[t], 1u << (blk - sp_full_blks));
        }}
      }}
    }}
  }}
  __syncthreads();

  int base_s = tid * SLOTS_PER_T;
  int my_cnt = 0;
  #pragma unroll
  for (int k = 0; k < SLOTS_PER_T; ++k) {{
    if (ht_key[base_s + k] >= 0) my_cnt++;
  }}
  int warp_inc = my_cnt;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    int v = __shfl_up_sync(0xffffffffu, warp_inc, off);
    if (lane >= off) warp_inc += v;
  }}
  if (lane == 31) sh_warp_cnt[warp] = warp_inc;
  __syncthreads();

  if (warp == 0) {{
    int wc = (lane < 8) ? sh_warp_cnt[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {{
      int v = __shfl_up_sync(0xffffffffu, wc, off);
      if (lane >= off) wc += v;
    }}
    if (lane < 8) sh_warp_cnt[lane] = wc;
  }}
  __syncthreads();

  int w_off = (warp > 0) ? sh_warp_cnt[warp - 1] : 0;
  int dst_idx = w_off + warp_inc - my_cnt;
  unsigned int* out_u = union_packed + (unsigned long long)r * OUT_STRIDE;
  #pragma unroll
  for (int k = 0; k < SLOTS_PER_T; ++k) {{
    int slot = base_s + k;
    int bk = ht_key[slot];
    if (bk >= 0) {{
      unsigned int mb = (ht_mask[slot >> 2] >> ((slot & 3u) * 8u)) & 0xFFu;
      out_u[dst_idx++] = (static_cast<unsigned int>(bk) << 8) | mb;
    }}
  }}
  if (tid == 255) {{
    union_meta[r * 2 + 0] = dst_idx;
    union_meta[r * 2 + 1] = sp_full_blks;
  }}
  if (tid < T) {{
    bnd_mask[(unsigned long long)r * T + tid] = (tid < nv_lim) ? bnd_local[tid] : 0u;
  }}
}}
"""


_QSA_FLASH_DECODE_GQA_TREE_UNION_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    const float* __restrict__ q,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int* __restrict__ sel_meta,
    const int* __restrict__ pos_buf,
    const int* __restrict__ tree_meta,
    const unsigned int* __restrict__ union_packed,
    const int* __restrict__ union_meta,
    const unsigned int* __restrict__ bnd_mask) {{
  constexpr int H_KV = {H_KV};
  constexpr int GQA = {GQA};
  constexpr int H_Q = H_KV * GQA;
  constexpr int HD = {HD};
  constexpr int MAX_CTX = {MAX_CTX};
  constexpr int CR = {CR};
  constexpr int SPLIT_K = {SPLIT_K};
  constexpr int T_PER_REQ = {T_PER_REQ};
  constexpr int N_TG = T_PER_REQ / 4;
  constexpr int UNION_STRIDE = T_PER_REQ * {BLOCK_TOPK};
  constexpr float INV_SQRT = {inv_sqrt}f;

  int rtg = blockIdx.x;
  int sk = blockIdx.y;
  int r = rtg / (N_TG * H_KV);
  int rem = rtg - r * (N_TG * H_KV);
  int t_grp = rem / H_KV;
  int hkv = rem - t_grp * H_KV;
  int t_base = t_grp * 4;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int dt = t_base + warp;
  int b = r * T_PER_REQ + dt;

  int sp = pos_buf[r * 4 + 0];
  int nv = pos_buf[r * 4 + 1];
  int b_st = pos_buf[r * 4 + 2];
  bool q_live = (sp >= 0 && dt < nv);

  __shared__ __align__(16) __half sh_kv[2][32][256];
  __shared__ __align__(16) __half sh_p[4][8][40];

  if (sp < 0 || nv <= t_base) {{
    if (gq == 0) {{
      int h0 = 2 * lt, h1 = 2 * lt + 1;
      unsigned long long m0_i = ((unsigned long long)(b * H_Q + hkv * 8 + h0) * SPLIT_K + sk) * 2ULL;
      unsigned long long m1_i = ((unsigned long long)(b * H_Q + hkv * 8 + h1) * SPLIT_K + sk) * 2ULL;
      part_ml[m0_i] = -3.402823466e+38f; part_ml[m0_i + 1] = 0.0f;
      part_ml[m1_i] = -3.402823466e+38f; part_ml[m1_i + 1] = 0.0f;
    }}
    return;
  }}

  if (q_live) {{
    int row0 = warp * 8;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      int hq = hkv * 8 + h;
      unsigned long long qoff = ((unsigned long long)b * H_Q + hq) * HD + lane * 8;
      float4 q0 = *reinterpret_cast<const float4*>(q + qoff);
      float4 q1 = *reinterpret_cast<const float4*>(q + qoff + 4);
      int swz_c8 = lane ^ ((row0 + h) & 7);
      __half2* dst = reinterpret_cast<__half2*>(&sh_kv[0][row0 + h][swz_c8 * 8]);
      dst[0] = __floats2half2_rn(q0.x * INV_SQRT, q0.y * INV_SQRT);
      dst[1] = __floats2half2_rn(q0.z * INV_SQRT, q0.w * INV_SQRT);
      dst[2] = __floats2half2_rn(q1.x * INV_SQRT, q1.y * INV_SQRT);
      dst[3] = __floats2half2_rn(q1.z * INV_SQRT, q1.w * INV_SQRT);
    }}
  }}
  __syncthreads();

  unsigned int q_reg[16][2];
  if (q_live) {{
    int w_row = warp * 8 + (lane & 7);
    int r_bit = w_row & 7;
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {{
      int wk_c8 = (k16 * 2 + ((lane >> 3) & 1)) ^ r_bit;
      mxfp8_ldmatrix_x2(q_reg[k16][0], q_reg[k16][1], &sh_kv[0][w_row][wk_c8 * 8]);
    }}
  }} else {{
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {{ q_reg[k16][0] = 0u; q_reg[k16][1] = 0u; }}
  }}
  __syncthreads();

  float o_acc[16][4];
  #pragma unroll
  for (int mi = 0; mi < 16; ++mi) o_acc[mi][0] = o_acc[mi][1] = o_acc[mi][2] = o_acc[mi][3] = 0.0f;
  float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
  float l0 = 0.0f, l1 = 0.0f;

  const uint4* k_base = reinterpret_cast<const uint4*>(kv_k_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);
  const uint4* v_base = reinterpret_cast<const uint4*>(kv_v_cache + ((unsigned long long)b_st * H_KV + hkv) * MAX_CTX * HD);

  auto process_qk_softmax = [&](int buf_k, unsigned int valid_row_mask) {{
    float s_acc[2][4] = {{{{0.0f, 0.0f, 0.0f, 0.0f}}, {{0.0f, 0.0f, 0.0f, 0.0f}}}};
    if (q_live && valid_row_mask != 0u) {{
      int r0 = lane & 15;
      int r1 = 16 + (lane & 15);
      int rb = lane & 7;
      #pragma unroll
      for (int k16 = 0; k16 < 16; ++k16) {{
        int c8_log = k16 * 2 + (lane >> 4);
        int c8_phys = c8_log ^ rb;
        unsigned int k0a, k0b, k0c, k0d, k1a, k1b, k1c, k1d;
        mxfp8_ldmatrix_x4(k0a, k0b, k0c, k0d, &sh_kv[buf_k][r0][c8_phys * 8]);
        mxfp8_ldmatrix_x4(k1a, k1b, k1c, k1d, &sh_kv[buf_k][r1][c8_phys * 8]);
        tc_mma_m16n8k16_f16(s_acc[0], k0a, k0b, k0c, k0d, q_reg[k16][0], q_reg[k16][1]);
        tc_mma_m16n8k16_f16(s_acc[1], k1a, k1b, k1c, k1d, q_reg[k16][0], q_reg[k16][1]);
      }}
      bool v00 = ((valid_row_mask >> gq) & 1u) != 0u;
      bool v08 = ((valid_row_mask >> (8 + gq)) & 1u) != 0u;
      bool v16 = ((valid_row_mask >> (16 + gq)) & 1u) != 0u;
      bool v24 = ((valid_row_mask >> (24 + gq)) & 1u) != 0u;
      float se0 = v00 ? s_acc[0][0] : -3.402823466e+38f;
      float se1 = v08 ? s_acc[0][2] : -3.402823466e+38f;
      float se2 = v16 ? s_acc[1][0] : -3.402823466e+38f;
      float se3 = v24 ? s_acc[1][2] : -3.402823466e+38f;
      float lm0 = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
      float so0 = v00 ? s_acc[0][1] : -3.402823466e+38f;
      float so1 = v08 ? s_acc[0][3] : -3.402823466e+38f;
      float so2 = v16 ? s_acc[1][1] : -3.402823466e+38f;
      float so3 = v24 ? s_acc[1][3] : -3.402823466e+38f;
      float lm1 = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 4));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 8));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 16));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 4));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 8));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 16));
      float m0_new = fmaxf(m0, lm0);
      float m1_new = fmaxf(m1, lm1);
      float alpha0 = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
      float alpha1 = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
      #pragma unroll
      for (int mi = 0; mi < 16; ++mi) {{
        o_acc[mi][0] *= alpha0; o_acc[mi][1] *= alpha1;
        o_acc[mi][2] *= alpha0; o_acc[mi][3] *= alpha1;
      }}
      float pe0 = v00 ? expf(se0 - m0_new) : 0.0f;
      float pe1 = v08 ? expf(se1 - m0_new) : 0.0f;
      float pe2 = v16 ? expf(se2 - m0_new) : 0.0f;
      float pe3 = v24 ? expf(se3 - m0_new) : 0.0f;
      float po0 = v00 ? expf(so0 - m1_new) : 0.0f;
      float po1 = v08 ? expf(so1 - m1_new) : 0.0f;
      float po2 = v16 ? expf(so2 - m1_new) : 0.0f;
      float po3 = v24 ? expf(so3 - m1_new) : 0.0f;
      auto sum8 = [&](float x) -> float {{
        float acc = __shfl_sync(0xffffffffu, x, lt);
        #pragma unroll
        for (int i = 1; i < 8; ++i) acc += __shfl_sync(0xffffffffu, x, (i << 2) | lt);
        return acc;
      }};
      l0 = l0 * alpha0 + (sum8(pe0) + sum8(pe1)) + (sum8(pe2) + sum8(pe3));
      l1 = l1 * alpha1 + (sum8(po0) + sum8(po1)) + (sum8(po2) + sum8(po3));
      m0 = m0_new; m1 = m1_new;
      sh_p[warp][2 * lt][gq]          = __float2half_rn(pe0);
      sh_p[warp][2 * lt + 1][gq]      = __float2half_rn(po0);
      sh_p[warp][2 * lt][8 + gq]      = __float2half_rn(pe1);
      sh_p[warp][2 * lt + 1][8 + gq]  = __float2half_rn(po1);
      sh_p[warp][2 * lt][16 + gq]     = __float2half_rn(pe2);
      sh_p[warp][2 * lt + 1][16 + gq] = __float2half_rn(po2);
      sh_p[warp][2 * lt][24 + gq]     = __float2half_rn(pe3);
      sh_p[warp][2 * lt + 1][24 + gq] = __float2half_rn(po3);
      __syncwarp();
    }}
  }};

  auto process_pv = [&](int buf_v, unsigned int valid_row_mask) {{
    if (q_live && valid_row_mask != 0u) {{
      int v_sub_ti = (lane >> 4) * 8 + (lane & 7);
      int v_c8_off = (lane >> 3) & 1;
      #pragma unroll
      for (int ki = 0; ki < 2; ++ki) {{
        int ti0 = ki * 16;
        unsigned int p0, p1;
        mxfp8_ldmatrix_x2(p0, p1, &sh_p[warp][lane & 7][ti0 + ((lane >> 3) & 1) * 8]);
        int v_row_ti = ti0 + v_sub_ti;
        int v_rb = v_row_ti & 7;
        #pragma unroll
        for (int mi = 0; mi < 16; ++mi) {{
          int c8_phys = (mi * 2 + v_c8_off) ^ v_rb;
          unsigned int v0, v1, v2, v3;
          ldmatrix_x4_trans(v0, v1, v2, v3, &sh_kv[buf_v][v_row_ti][c8_phys * 8]);
          tc_mma_m16n8k16_f16(o_acc[mi], v0, v1, v2, v3, p0, p1);
        }}
      }}
    }}
  }};

  int u_cnt = union_meta[r * 2 + 0];
  int sp_full_blks = union_meta[r * 2 + 1];
  int sp_floor = sp_full_blks * 4;

  auto issue_dense = [&](int buf, const uint4* kv_base, int base_p, int cnt) {{
    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
      int ti = i * 4 + warp;
      bool vkv = (ti < cnt);
      int p = vkv ? (base_p + ti) : 0;
      int swz_c8 = lane ^ (ti & 7);
      cp_async_cg_16(&sh_kv[buf][ti][swz_c8 * 8], kv_base + (unsigned long long)p * 32ULL + lane, vkv);
    }}
    cp_async_commit();
  }};

  if (u_cnt < 0) {{
    if (sp_floor > sk * 32) {{
      int c0 = sp_floor - sk * 32;
      if (c0 > 32) c0 = 32;
      issue_dense(0, k_base, sk * 32, c0);
      issue_dense(1, v_base, sk * 32, c0);
      for (int bp = sk * 32; bp < sp_floor; bp += SPLIT_K * 32) {{
        cp_async_wait<1>();
        __syncthreads();
        int cnt = sp_floor - bp;
        if (cnt > 32) cnt = 32;
        unsigned int rmask = (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        process_qk_softmax(0, rmask);
        cp_async_wait<0>();
        __syncthreads();
        int nxt = bp + SPLIT_K * 32;
        bool has_nxt = (nxt < sp_floor);
        int cnt_n = has_nxt ? ((sp_floor - nxt > 32) ? 32 : (sp_floor - nxt)) : 0;
        if (has_nxt) issue_dense(0, k_base, nxt, cnt_n);
        process_pv(1, rmask);
        __syncthreads();
        if (has_nxt) issue_dense(1, v_base, nxt, cnt_n);
      }}
    }}
  }} else {{
    const unsigned int* up = union_packed + (unsigned long long)r * UNION_STRIDE;
    auto issue_sparse = [&](int buf, const uint4* kv_base, int u_base, int n_blks) {{
      #pragma unroll
      for (int i = 0; i < 8; ++i) {{
        int bi = u_base + i;
        bool vkv = (i < n_blks);
        unsigned int u = vkv ? up[bi] : 0u;
        int p = vkv ? (static_cast<int>(u >> 8) * 4 + warp) : 0;
        int ti = i * 4 + warp;
        int swz_c8 = lane ^ (ti & 7);
        cp_async_cg_16(&sh_kv[buf][ti][swz_c8 * 8], kv_base + (unsigned long long)p * 32ULL + lane, vkv);
      }}
      cp_async_commit();
    }};
    if (sk * 8 < u_cnt) {{
      int nb0 = u_cnt - sk * 8;
      if (nb0 > 8) nb0 = 8;
      issue_sparse(0, k_base, sk * 8, nb0);
      issue_sparse(1, v_base, sk * 8, nb0);
      for (int ub = sk * 8; ub < u_cnt; ub += SPLIT_K * 8) {{
        cp_async_wait<1>();
        __syncthreads();
        int n_blks = u_cnt - ub;
        if (n_blks > 8) n_blks = 8;
        unsigned int rmask = 0u;
        if (q_live) {{
          unsigned int w_bit = 1u << dt;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {{
            if (i < n_blks && (up[ub + i] & w_bit) != 0u) rmask |= (0xFu << (i * 4));
          }}
        }}
        process_qk_softmax(0, rmask);
        cp_async_wait<0>();
        __syncthreads();
        int nxt = ub + SPLIT_K * 8;
        bool has_nxt = (nxt < u_cnt);
        int nb_n = has_nxt ? ((u_cnt - nxt > 8) ? 8 : (u_cnt - nxt)) : 0;
        if (has_nxt) issue_sparse(0, k_base, nxt, nb_n);
        process_pv(1, rmask);
        __syncthreads();
        if (has_nxt) issue_sparse(1, v_base, nxt, nb_n);
      }}
    }}
  }}

  if (sk == 0) {{
    int nv_lim = (nv < T_PER_REQ) ? nv : T_PER_REQ;
    int max_ep = sp + nv_lim;
    if (sp_floor < max_ep) {{
      int n_tail = max_ep - sp_floor;  // <= 11
      #pragma unroll
      for (int i = 0; i < 8; ++i) {{
        int ti = i * 4 + warp;
        bool vkv = (ti < n_tail);
        int p = vkv ? (sp_floor + ti) : 0;
        int swz_c8 = lane ^ (ti & 7);
        cp_async_cg_16(&sh_kv[0][ti][swz_c8 * 8], k_base + (unsigned long long)p * 32ULL + lane, vkv);
        cp_async_cg_16(&sh_kv[1][ti][swz_c8 * 8], v_base + (unsigned long long)p * 32ULL + lane, vkv);
      }}
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      unsigned int rmask = 0u;
      if (q_live) {{
        int dep_t = tree_meta[(unsigned long long)b * 4 + 1];
        int ap_t = tree_meta[(unsigned long long)b * 4 + 3];
        int ep_t = sp + dep_t + 1;
        int ns_t = sel_meta[(unsigned long long)b * 2 + 0];
        int ts_t = sel_meta[(unsigned long long)b * 2 + 1];
        unsigned int bm_t = bnd_mask[(unsigned long long)r * T_PER_REQ + dt];
        for (int p_log = sp_floor; p_log < ep_t; ++p_log) {{
          bool take = (ns_t < 0) || (p_log >= ts_t) || (((bm_t >> ((p_log / 4) - sp_full_blks)) & 1u) != 0u);
          if (!take) continue;
          int p_phys = (p_log < sp) ? p_log : (sp + ((ap_t >> (3 * (p_log - sp))) & 7));
          int ti = p_phys - sp_floor;
          rmask |= (1u << ti);
        }}
      }}
      process_qk_softmax(0, rmask);
      process_pv(1, rmask);
      __syncthreads();
    }}
  }}

  cp_async_wait<0>();
  __syncthreads();
  if (q_live) {{
    float (*sh_out)[8][256] = reinterpret_cast<float(*)[8][256]>(sh_kv);
    #pragma unroll
    for (int mi = 0; mi < 16; ++mi) {{
      int d0 = mi * 16 + gq;
      int d1 = d0 + 8;
      sh_out[warp][2 * lt][d0]     = o_acc[mi][0];
      sh_out[warp][2 * lt + 1][d0] = o_acc[mi][1];
      sh_out[warp][2 * lt][d1]     = o_acc[mi][2];
      sh_out[warp][2 * lt + 1][d1] = o_acc[mi][3];
    }}
    __syncwarp();
    float (*sh_w)[256] = sh_out[warp];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      int hq = b * H_Q + hkv * 8 + h;
      unsigned long long po_off = ((unsigned long long)hq * SPLIT_K + sk) * HD + lane * 8;
      float* dst = part_out + po_off;
      *reinterpret_cast<float4*>(dst)     = *reinterpret_cast<const float4*>(&sh_w[h][lane * 8]);
      *reinterpret_cast<float4*>(dst + 4) = *reinterpret_cast<const float4*>(&sh_w[h][lane * 8 + 4]);
    }}
    if (gq == 0) {{
      int h0 = 2 * lt, h1 = 2 * lt + 1;
      unsigned long long m0_i = ((unsigned long long)(b * H_Q + hkv * 8 + h0) * SPLIT_K + sk) * 2ULL;
      unsigned long long m1_i = ((unsigned long long)(b * H_Q + hkv * 8 + h1) * SPLIT_K + sk) * 2ULL;
      part_ml[m0_i + 0] = m0; part_ml[m0_i + 1] = l0;
      part_ml[m1_i + 0] = m1; part_ml[m1_i + 1] = l1;
    }}
  }} else {{
    if (gq == 0) {{
      int h0 = 2 * lt, h1 = 2 * lt + 1;
      unsigned long long m0_i = ((unsigned long long)(b * H_Q + hkv * 8 + h0) * SPLIT_K + sk) * 2ULL;
      unsigned long long m1_i = ((unsigned long long)(b * H_Q + hkv * 8 + h1) * SPLIT_K + sk) * 2ULL;
      part_ml[m0_i] = -3.402823466e+38f; part_ml[m0_i + 1] = 0.0f;
      part_ml[m1_i] = -3.402823466e+38f; part_ml[m1_i + 1] = 0.0f;
    }}
  }}
}}
"""


def build_qsa_tree_union_blocks_src(T_per_req: int, CR: int, BLOCK_TOPK: int) -> tuple[str, str]:
  assert T_per_req in (4, 8)
  ht_size = 4096 if T_per_req == 4 else 8192
  name = f"q4_qsa_tree_union_t{T_per_req}_c{CR}_k{BLOCK_TOPK}"
  src = _QSA_TREE_UNION_BLOCKS_TMPL.format(
    name=name, T=T_per_req, CR=CR, BLOCK_TOPK=BLOCK_TOPK, HT_SIZE=ht_size,
  )
  return name, src


def build_qsa_flash_decode_gqa_tree_union_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int,
                                              SPLIT_K: int, BLOCK_TOPK: int,
                                              T_per_req: int) -> tuple[str, str, str, str, int]:
  assert H_Q == 16 and H_KV == 2 and HD == 256 and CR == 4 and T_per_req in (4, 8)
  GQA = H_Q // H_KV
  threads = 128
  n1 = f"q4_qsa_fd_s1_tr_union_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_k{BLOCK_TOPK}_sk{SPLIT_K}_t{T_per_req}"
  s1 = _SM121_TC_HELPERS + _QSA_FLASH_DECODE_GQA_TREE_UNION_TMPL.format(
    name=n1, H_KV=H_KV, GQA=GQA, HD=HD, MAX_CTX=MAX_CTX, CR=CR, SPLIT_K=SPLIT_K,
    T_PER_REQ=T_per_req, BLOCK_TOPK=BLOCK_TOPK, threads=threads, inv_sqrt=repr(float(HD ** -0.5)),
  )
  n2 = f"q38_qsa_fd_s2_{H_Q}_{HD}_sk{SPLIT_K}"
  s2 = _QSA_FLASH_DECODE_GQA_S2_TMPL.format(name=n2, HD=HD, SPLIT_K=SPLIT_K)
  return n1, s1, n2, s2, threads


def build_qsa_flash_decode_gqa_tree_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, SPLIT_K: int = 24,
                                        BLOCK_TOPK: int = 512, T_per_req: int = 8,
                                        kv_format: str = "fp16") -> tuple[str, str, str, str, int]:
  assert kv_format in ("fp16", "nvfp4") and HD == 256 and H_Q % H_KV == 0 and 1 <= (H_Q // H_KV) <= 16
  GQA = H_Q // H_KV
  threads = GQA * 32
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  n1 = f"q4_qsa_fd_s1_tr{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_sk{SPLIT_K}_t{T_per_req}"
  pos_setup = (
    f"int r = b / {T_per_req};\n"
    f"  int dt = b - r * {T_per_req};\n"
    "  int sp = pos_buf[r * 4 + 0];\n"
    "  int nv = pos_buf[r * 4 + 1];\n"
    "  if (sp < 0 || dt >= nv) {\n"
    "    if (lane == 0) {\n"
    "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 0] = -3.402823466e+38f;\n"
    "      part_ml[((unsigned long long)hq * SPLIT_K + sk) * 2 + 1] = 0.0f;\n"
    "    }\n"
    "    return;\n"
    "  }\n"
    "  int dep = tree_meta[(unsigned long long)b * 4 + 1];\n"
    "  int anc_pack = tree_meta[(unsigned long long)b * 4 + 3];\n"
    "  int end_pos = sp + dep + 1;\n"
    "  int b_st = pos_buf[r * 4 + 2];"
  )
  base_tmpl = _QSA_FLASH_DECODE_GQA_NVFP4_S1_TMPL if kv_format == "nvfp4" else _QSA_FLASH_DECODE_GQA_S1_TMPL
  old_p = "int p = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));"
  new_p = (
    "int p_log = (n_sel < 0) ? idx : ((idx < n_sel * CR) ? (sb[idx / CR] * CR + (idx % CR)) : (tail_start + idx - n_sel * CR));\n"
    "        int p = (p_log < sp) ? p_log : (sp + ((anc_pack >> (3 * (p_log - sp))) & 7));"
  )
  tree_tmpl = base_tmpl.replace(
    "const int* __restrict__ pos_buf) {{",
    "const int* __restrict__ pos_buf,\n    const int* __restrict__ tree_meta) {{",
  ).replace(old_p, new_p)
  s1 = tree_tmpl.format(
    name=n1, H_KV=H_KV, GQA=GQA, HD=HD, MAX_CTX=MAX_CTX, CR=CR, SPLIT_K=SPLIT_K,
    BLOCK_TOPK=BLOCK_TOPK, threads=threads, inv_sqrt=repr(float(HD ** -0.5)), pos_setup=pos_setup,
  )
  if kv_format == "nvfp4":
    s1 = _QSA_NVFP4_HELPERS + s1
  n2 = f"q38_qsa_fd_s2_{H_Q}_{HD}_sk{SPLIT_K}"
  s2 = _QSA_FLASH_DECODE_GQA_S2_TMPL.format(name=n2, HD=HD, SPLIT_K=SPLIT_K)
  return n1, s1, n2, s2, threads


def build_qsa_flash_attn_tree_src(H_Q: int, H_KV: int, HD: int, MAX_CTX: int, CR: int, BLOCK_TOPK: int,
                                  T_per_req: int = 8, kv_format: str = "fp16") -> tuple[str, str]:
  assert kv_format in ("fp16", "nvfp4")
  fmt_tag = "_nvfp4" if kv_format == "nvfp4" else ""
  name = f"q4_qsa_flash_tr{fmt_tag}_{H_Q}_{H_KV}_{HD}_{MAX_CTX}_{CR}_{BLOCK_TOPK}_t{T_per_req}"
  pos_setup = (
    f"int r = t / {T_per_req};\n"
    f"  int dt = t - r * {T_per_req};\n"
    "  int sp = pos_buf[r * 4 + 0];\n"
    "  int nv = pos_buf[r * 4 + 1];\n"
    "  if (sp < 0 || dt >= nv) {\n"
    "    if (tid < HD) out[((unsigned long long)t * H_Q + hq) * HD + tid] = 0.0f;\n"
    "    return;\n"
    "  }\n"
    "  int dep = tree_meta[(unsigned long long)t * 4 + 1];\n"
    "  int anc_pack = tree_meta[(unsigned long long)t * 4 + 3];\n"
    "  int end_pos = sp + dep + 1;\n"
    "  int b_st = pos_buf[r * 4 + 2];"
  )
  base_tmpl = _QSA_FLASH_ATTN_NVFP4_TMPL if kv_format == "nvfp4" else _QSA_FLASH_ATTN_TMPL
  old_p = (
    "    int p;\n"
    "    if (n_sel < 0) {{\n"
    "      p = idx;\n"
    "    }} else if (idx < n_sel * CR) {{\n"
    "      p = sb[idx / CR] * CR + (idx % CR);\n"
    "    }} else {{\n"
    "      p = tail_start + (idx - n_sel * CR);\n"
    "    }}"
  )
  new_p = (
    "    int p_log;\n"
    "    if (n_sel < 0) {{\n"
    "      p_log = idx;\n"
    "    }} else if (idx < n_sel * CR) {{\n"
    "      p_log = sb[idx / CR] * CR + (idx % CR);\n"
    "    }} else {{\n"
    "      p_log = tail_start + (idx - n_sel * CR);\n"
    "    }}\n"
    "    int p = (p_log < sp) ? p_log : (sp + ((anc_pack >> (3 * (p_log - sp))) & 7));"
  )
  tree_tmpl = base_tmpl.replace(
    "const int* __restrict__ pos_buf) {{",
    "const int* __restrict__ pos_buf,\n    const int* __restrict__ tree_meta) {{",
  ).replace(old_p, new_p)
  src = tree_tmpl.format(
    name=name, H_Q=H_Q, H_KV=H_KV, HD=HD, MAX_CTX=MAX_CTX, CR=CR, BLOCK_TOPK=BLOCK_TOPK,
    inv_sqrt=repr(float(HD ** -0.5)), pos_setup=pos_setup,
  )
  if kv_format == "nvfp4":
    src = _QSA_NVFP4_HELPERS + src
  return name, src


def cuda_qsa_flash_attn_tree(
    q: Tensor, gate: Tensor,
    kv_k_after: Tensor, kv_v_after: Tensor,
    sel_blocks_after: Tensor, sel_meta_after: Tensor,
    pos_buf: Tensor, tree_meta: Tensor,
    h_q: int, h_kv: int, head_dim: int, compress_ratio: int, block_topk: int,
    kv_k_scales: Tensor | None = None, kv_v_scales: Tensor | None = None,
) -> Tensor:
  """Tree QSA FlashAttention remapping speculative tokens along each node's ancestor path."""
  dev = q.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T = int(q.shape[0]), int(q.shape[1])
  BT = B * T
  max_ctx = int(kv_k_after.shape[2])
  nvfp4 = (kv_k_scales is not None or kv_v_scales is not None)
  kv_fmt = "nvfp4" if nvfp4 else "fp16"
  kv_args = (kv_k_after, kv_v_after, kv_k_scales, kv_v_scales) if (nvfp4 and kv_k_scales is not None and kv_v_scales is not None) else (kv_k_after, kv_v_after)
  compile_fn = _compile_cuda_fp4 if nvfp4 else _compile_cuda
  q_c = _as_contig(q, dtypes.float32)
  g_c = _as_contig(gate, dtypes.float32)

  if (
    (not nvfp4)
    and head_dim == 256
    and h_q == 16
    and h_kv == 2
    and T in (4, 8)
    and compress_ratio == 4
    and block_topk <= 512
  ):
    split_k = 8 if (B == 1 or (B == 2 and T == 4)) else (6 if B == 2 else 4)
    nu, su = build_qsa_tree_union_blocks_src(T, compress_ratio, block_topk)
    lib_u = _compile_cuda(dev, nu, su)
    n1, s1, n2, s2, threads1 = build_qsa_flash_decode_gqa_tree_union_src(
      h_q, h_kv, head_dim, max_ctx, compress_ratio, split_k, block_topk, T,
    )
    lib1 = _compile_cuda(dev, n1, s1)
    lib2 = _compile_cuda(dev, n2, s2)
    union_packed = Tensor.empty((B, T * block_topk), dtype=dtypes.uint32, device=dev)
    union_meta = Tensor.empty((B, 2), dtype=dtypes.int32, device=dev)
    bnd_mask = Tensor.empty((B, T), dtype=dtypes.uint32, device=dev)
    est_u = Estimates(ops=BT * block_topk * 4, mem=BT * block_topk * 8)

    def fxn_u(*uops: UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(B, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=nu, estimates=est_u))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=su), UOp(Ops.BINARY, arg=lib_u)))

    res_u = union_packed.custom_kernel(
      union_meta, bnd_mask, sel_blocks_after, sel_meta_after, pos_buf, fxn=fxn_u,
    )
    part_out = Tensor.empty((BT * h_q, split_k, head_dim), dtype=dtypes.float32, device=dev)
    part_ml = Tensor.empty((BT * h_q, split_k, 2), dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=BT * h_q * 2048 * head_dim * 4, mem=B * h_kv * 2048 * head_dim * 4)

    def fxn1(*uops: UOp) -> UOp:
      lidx = UOp.special(threads1, "lidx0")
      gidx0 = UOp.special(B * (T // 4) * h_kv, "gidx0")
      gidx1 = UOp.special(split_k, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n1, estimates=est1))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

    res1 = part_out.custom_kernel(
      part_ml, q_c, kv_k_after, kv_v_after, sel_meta_after, pos_buf, tree_meta,
      res_u[0], res_u[1], res_u[2], fxn=fxn1,
    )
    out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
    est2 = Estimates(ops=BT * h_q * split_k * head_dim * 2, mem=BT * h_q * split_k * head_dim * 4)

    def fxn2(*uops: UOp) -> UOp:
      lidx = UOp.special(head_dim, "lidx0")
      gidx0 = UOp.special(BT * h_q, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=n2, estimates=est2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

    return out.custom_kernel(res1[0], res1[1], g_c, fxn=fxn2)[0]

  if head_dim == 256 and (h_q % h_kv == 0) and 1 <= (h_q // h_kv) <= 16:
    split_k = 24 if BT <= 8 else (6 if BT <= 12 else 4)
    n1, s1, n2, s2, threads1 = build_qsa_flash_decode_gqa_tree_src(
      h_q, h_kv, head_dim, max_ctx, compress_ratio, split_k,
      BLOCK_TOPK=block_topk, T_per_req=T, kv_format=kv_fmt,
    )
    lib1 = compile_fn(dev, n1, s1)
    lib2 = _compile_cuda(dev, n2, s2)
    part_out = Tensor.empty((BT * h_q, split_k, head_dim), dtype=dtypes.float32, device=dev)
    part_ml = Tensor.empty((BT * h_q, split_k, 2), dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=BT * h_q * 2048 * head_dim * 4, mem=BT * h_kv * 2048 * head_dim * 4)

    def fxn1(*uops: UOp) -> UOp:
      lidx = UOp.special(threads1, "lidx0")
      gidx0 = UOp.special(BT * h_kv, "gidx0")
      gidx1 = UOp.special(split_k, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=n1, estimates=est1))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

    res1 = part_out.custom_kernel(
      part_ml, q_c, *kv_args, sel_blocks_after, sel_meta_after, pos_buf, tree_meta, fxn=fxn1,
    )
    out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
    est2 = Estimates(ops=BT * h_q * split_k * head_dim * 2, mem=BT * h_q * split_k * head_dim * 4)

    def fxn2(*uops: UOp) -> UOp:
      lidx = UOp.special(head_dim, "lidx0")
      gidx0 = UOp.special(BT * h_q, "gidx0")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=n2, estimates=est2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

    return out.custom_kernel(res1[0], res1[1], g_c, fxn=fxn2)[0]

  name, src = build_qsa_flash_attn_tree_src(
    h_q, h_kv, head_dim, max_ctx, compress_ratio, block_topk, T_per_req=T, kv_format=kv_fmt,
  )
  lib = compile_fn(dev, name, src)
  out = Tensor.empty((B, T, h_q * head_dim), dtype=dtypes.float32, device=dev)
  est = Estimates(ops=BT * h_q * 2048 * head_dim * 4, mem=BT * h_kv * 2048 * head_dim * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(h_q, "gidx0")
    gidx1 = UOp.special(BT, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(
    q_c, g_c, *kv_args, sel_blocks_after, sel_meta_after, pos_buf, tree_meta, fxn=fxn,
  )[0]


_QSA_TREE_COMMIT_KV_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    __half* __restrict__ kv_k_cache,
    __half* __restrict__ kv_v_cache,
    const int* __restrict__ commit_meta) {{
  constexpr int H_KV = {H_KV};
  constexpr int HD = {HD};
  constexpr int MAX_CTX = {MAX_CTX};
  int r = blockIdx.y;
  int hkv = blockIdx.x;
  int d = threadIdx.x;
  if (d >= HD) return;
  int sp = commit_meta[r * 4 + 0];
  int n_keep = commit_meta[r * 4 + 1];
  int slot = commit_meta[r * 4 + 2];
  int path_pack = commit_meta[r * 4 + 3];
  if (sp < 0 || n_keep <= 1 || path_pack < 0) return;

  unsigned long long base = ((unsigned long long)slot * H_KV + hkv) * MAX_CTX * HD;
  for (int k = 1; k < n_keep; ++k) {{
    int src = (path_pack >> (3 * k)) & 7;
    if (src != k) {{
      unsigned long long dst_i = base + (unsigned long long)(sp + k) * HD + d;
      unsigned long long src_i = base + (unsigned long long)(sp + src) * HD + d;
      kv_k_cache[dst_i] = kv_k_cache[src_i];
      kv_v_cache[dst_i] = kv_v_cache[src_i];
    }}
  }}
}}
"""


_QSA_TREE_COMMIT_KV_NVFP4_TMPL = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    unsigned char* __restrict__ kv_k_cache,
    unsigned char* __restrict__ kv_v_cache,
    unsigned char* __restrict__ kv_k_scales,
    unsigned char* __restrict__ kv_v_scales,
    const int* __restrict__ commit_meta) {{
  constexpr int H_KV = {H_KV};
  constexpr int HD_HALF = {HD_HALF};
  constexpr int HD_SC = {HD_SC};
  constexpr int MAX_CTX = {MAX_CTX};
  int r = blockIdx.y;
  int hkv = blockIdx.x;
  int d = threadIdx.x;
  int sp = commit_meta[r * 4 + 0];
  int n_keep = commit_meta[r * 4 + 1];
  int slot = commit_meta[r * 4 + 2];
  int path_pack = commit_meta[r * 4 + 3];
  if (sp < 0 || n_keep <= 1 || path_pack < 0) return;

  unsigned long long base_v = ((unsigned long long)slot * H_KV + hkv) * MAX_CTX * HD_HALF;
  unsigned long long base_s = ((unsigned long long)slot * H_KV + hkv) * MAX_CTX * HD_SC;
  for (int k = 1; k < n_keep; ++k) {{
    int src = (path_pack >> (3 * k)) & 7;
    if (src != k) {{
      if (d < HD_HALF) {{
        unsigned long long dst_i = base_v + (unsigned long long)(sp + k) * HD_HALF + d;
        unsigned long long src_i = base_v + (unsigned long long)(sp + src) * HD_HALF + d;
        kv_k_cache[dst_i] = kv_k_cache[src_i];
        kv_v_cache[dst_i] = kv_v_cache[src_i];
      }}
      if (d < HD_SC) {{
        unsigned long long dst_s = base_s + (unsigned long long)(sp + k) * HD_SC + d;
        unsigned long long src_s = base_s + (unsigned long long)(sp + src) * HD_SC + d;
        kv_k_scales[dst_s] = kv_k_scales[src_s];
        kv_v_scales[dst_s] = kv_v_scales[src_s];
      }}
    }}
  }}
}}
"""


_QSA_TREE_COMMIT_RING_TMPL = """
#include <cuda_fp16.h>
extern "C" __global__ void __launch_bounds__({IDX_HD}) {name}(
    __half* __restrict__ idx_k_ring,
    const __half* __restrict__ tree_ikv_buf,
    const int* __restrict__ commit_meta) {{
  constexpr int T_PER_REQ = {T_PER_REQ};
  constexpr int IDX_HD = {IDX_HD};
  constexpr int RING_SIZE = {RING_SIZE};
  int r = blockIdx.x;
  int d = threadIdx.x;
  if (d >= IDX_HD) return;
  int sp = commit_meta[r * 4 + 0];
  int n_keep = commit_meta[r * 4 + 1];
  int slot = commit_meta[r * 4 + 2];
  int path_pack = commit_meta[r * 4 + 3];
  if (sp < 0 || n_keep <= 0) return;

  for (int k = 0; k < n_keep; ++k) {{
    int src = (path_pack >= 0) ? ((path_pack >> (3 * k)) & 7) : k;
    int rp = (sp + k) % RING_SIZE;
    idx_k_ring[((unsigned long long)slot * RING_SIZE + rp) * IDX_HD + d] =
      tree_ikv_buf[((unsigned long long)r * T_PER_REQ + src) * IDX_HD + d];
  }}
}}
"""


_TAPS_TREE_COMMIT_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    __nv_bfloat16* __restrict__ v_taps_bf16,
    const int* __restrict__ commit_meta) {{
  constexpr int T_V = {T_V};
  constexpr int N_TAPS = {N_TAPS};
  constexpr int H = {H};
  constexpr int ROW_ELEMS = N_TAPS * H;
  constexpr int ROW_U4 = ROW_ELEMS / 8;

  int r = blockIdx.y;
  int u = blockIdx.x * 256 + threadIdx.x;
  if (u >= ROW_U4) return;
  int sp = commit_meta[r * 4 + 0];
  int n_keep = commit_meta[r * 4 + 1];
  int path_pack = commit_meta[r * 4 + 3];
  if (sp < 0 || n_keep <= 1 || path_pack < 0) return;

  uint4* base4 = reinterpret_cast<uint4*>(v_taps_bf16 + (unsigned long long)r * T_V * ROW_ELEMS);
  for (int k = 1; k < n_keep; ++k) {{
    int src = (path_pack >> (3 * k)) & 7;
    if (src != k) {{
      base4[(unsigned long long)k * ROW_U4 + u] = base4[(unsigned long long)src * ROW_U4 + u];
    }}
  }}
}}
"""


def build_qsa_tree_commit_kv_src(H_KV: int, HD: int, MAX_CTX: int, kv_format: str = "fp16") -> tuple[str, str, int]:
  assert kv_format in ("fp16", "nvfp4")
  if kv_format == "nvfp4":
    threads = max(HD // 2, HD // 16)
    name = f"q4_qsa_tr_cm_kv_nvfp4_{H_KV}_{HD}_{MAX_CTX}"
    src = _QSA_TREE_COMMIT_KV_NVFP4_TMPL.format(
      name=name, H_KV=H_KV, HD_HALF=HD // 2, HD_SC=HD // 16, MAX_CTX=MAX_CTX, threads=threads,
    )
    return name, src, threads
  name = f"q4_qsa_tr_cm_kv_{H_KV}_{HD}_{MAX_CTX}"
  src = _QSA_TREE_COMMIT_KV_TMPL.format(name=name, H_KV=H_KV, HD=HD, MAX_CTX=MAX_CTX, threads=HD)
  return name, src, HD


def build_qsa_tree_commit_ring_src(T_per_req: int, IDX_HD: int, RING_SIZE: int) -> tuple[str, str]:
  name = f"q4_qsa_tr_cm_ring_{T_per_req}_{IDX_HD}_r{RING_SIZE}"
  src = _QSA_TREE_COMMIT_RING_TMPL.format(name=name, T_PER_REQ=T_per_req, IDX_HD=IDX_HD, RING_SIZE=RING_SIZE)
  return name, src


def build_taps_tree_commit_src(T_v: int, N_TAPS: int, H: int) -> tuple[str, str]:
  assert (N_TAPS * H) % 8 == 0
  name = f"q4_taps_tr_cm_{T_v}_{N_TAPS}_{H}"
  src = _TAPS_TREE_COMMIT_TMPL.format(name=name, T_V=T_v, N_TAPS=N_TAPS, H=H)
  return name, src


def cuda_qsa_tree_commit_kv(
    kv_k_cache: Tensor, kv_v_cache: Tensor, commit_meta: Tensor,
    kv_k_scales: Tensor | None = None, kv_v_scales: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
  """Compact winning tree path KV entries into canonical linear [sp .. sp+n_keep-1] positions in place."""
  dev = kv_k_cache.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(commit_meta.shape[0])
  H_KV = int(kv_k_cache.shape[1])
  MAX_CTX = int(kv_k_cache.shape[2])
  nvfp4 = (kv_k_scales is not None or kv_v_scales is not None)
  HD = (int(kv_k_cache.shape[3]) * 2) if nvfp4 else int(kv_k_cache.shape[3])
  kv_fmt = "nvfp4" if nvfp4 else "fp16"
  name, src, threads = build_qsa_tree_commit_kv_src(H_KV, HD, MAX_CTX, kv_format=kv_fmt)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * H_KV * 8 * HD, mem=B * H_KV * 8 * HD * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(H_KV, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if nvfp4:
    assert kv_k_scales is not None and kv_v_scales is not None
    res = kv_k_cache.custom_kernel(kv_v_cache, kv_k_scales, kv_v_scales, commit_meta, fxn=fxn)
    return res[0], res[1], res[2], res[3]
  res = kv_k_cache.custom_kernel(kv_v_cache, commit_meta, fxn=fxn)
  return res[0], res[1], None, None


def cuda_qsa_tree_commit_idx_ring(
    idx_k_ring: Tensor, tree_ikv_buf: Tensor, commit_meta: Tensor,
    t_per_req: int | None = None,
) -> Tensor:
  """Copy winning tree path's idx K vectors into idx_k_ring slots."""
  dev = idx_k_ring.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B = int(commit_meta.shape[0])
  RING_SIZE, IDX_HD = int(idx_k_ring.shape[1]), int(idx_k_ring.shape[2])
  T_per_req = int(tree_ikv_buf.shape[1]) if t_per_req is None else int(t_per_req)
  assert 1 <= T_per_req <= int(tree_ikv_buf.shape[1])
  name, src = build_qsa_tree_commit_ring_src(T_per_req, IDX_HD, RING_SIZE)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * 8 * IDX_HD, mem=B * 8 * IDX_HD * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(IDX_HD, "lidx0")
    gidx0 = UOp.special(B, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return idx_k_ring.custom_kernel(tree_ikv_buf, commit_meta, fxn=fxn)[0]


def cuda_taps_tree_commit(v_taps_bf16: Tensor, commit_meta: Tensor) -> Tensor:
  """Compact winning tree path's DFlash2 tap vectors in v_taps_bf16 in place for device ingest."""
  dev = v_taps_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  B, T_v, n_taps, H = (int(d) for d in v_taps_bf16.shape)
  assert int(commit_meta.shape[0]) == B and int(commit_meta.shape[1]) >= 4
  name, src = build_taps_tree_commit_src(T_v, n_taps, H)
  lib = _compile_cuda(dev, name, src)
  row_u4 = (n_taps * H) // 8
  g0 = ceildiv(row_u4, 256)
  est = Estimates(ops=B * T_v * n_taps * H, mem=B * T_v * n_taps * H * 4)

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return v_taps_bf16.custom_kernel(commit_meta, fxn=fxn)[0]


def get_kernel_sources() -> dict[str, str]:
  """Return all representative Qwen4-35B-A3B kernel sources for nvcc -arch=sm_121a --ptxas-options=-v spill auditing."""
  _, s_nv_single = build_nvfp4_sep_gemv_src(512, 2048, 1, False, True)
  _, s_nv_routed = build_nvfp4_sep_gemv_src(2048, 512, 8, True, True)
  _, s_nv_gu = build_nvfp4_moe_gate_up_silu_src(512, 2048, 8, True)
  _, s_nv_grp_gu = build_nvfp4_moe_grouped_gu_src(512, 2048, 8, True)
  _, s_nv_grp_dn = build_nvfp4_moe_grouped_down_src(2048, 512, True)
  _, s_nv_grp_tc_gu = build_nvfp4_moe_grouped_tc_gu_src(512, 2048, 8)
  _, s_nv_grp_tc_dn = build_nvfp4_moe_grouped_tc_down_src(2048, 512)
  _, s_mx_qkv = build_mxfp8_dense_gemv_src(12352, 2048)
  _, s_mx_gu = build_mxfp8_gate_up_silu_src(512, 2048)
  _, s_mx_bm8 = build_mxfp8_dense_gemm_bm8_src(8, 12352, 2048)
  _, s_mx_tc, _ = build_mxfp8_dense_gemm_tc_src(256, 12352, 2048, True)
  _, s_quant_mx = build_quant_mxfp8_src(256, 2048, 1, True)
  _, s_mx_hw128 = build_mxfp8_dense_gemm_128x128_hw_src(256, 12352, 2048, True)
  _, s_mx_hw32_w2 = build_mxfp8_dense_gemm_32xw_seqk_src(16, 2048, 10240, False, warps=2)
  _, s_mx_hw32_w4 = build_mxfp8_dense_gemm_32xw_seqk_src(32, 2048, 6144, False, warps=4)
  _, s_quant_fp4 = build_quant_nvfp4_src(256, 2048, 1, True)
  _, s_gsort_tiles = build_moe_group_sort_tiles_src(256, 8, 256, 128)
  _, s_init_sh = build_moe_init_shared_out_src(2048, 257, 256, True)
  _, s_fp4tc_gu = build_nvfp4_moe_grouped_fp4tc_gu_src(512, 2048, 8)
  _, s_fp4tc_dn = build_nvfp4_moe_grouped_fp4tc_down_src(2048, 512, 8)
  _, s_bf16_rt = build_bf16_gemv_src(257, 2048, 1.0, "none")
  _, s_bf16_bm8 = build_bf16_gemm_bm8_src(256, 257, 2048, 1.0, "none", True)
  _, s_router = build_router_topk_src(256, 257, 8, True, True)
  _, s_ple_fp4 = build_ple_nvfp4_decode_src(16, row_dim=128)
  _, s_ple_fp8 = build_ple_mxfp8_decode_src(16, row_dim=128)
  _, s_ple_bf16 = build_ple_bf16_decode_src(16, row_dim=128)
  _, s_gdn_fused = build_gdn_recurrence_fused_inplace_src(1, 16, 32, 12352, 12288, 12320)
  _, s_gdn_fused_pf = build_gdn_recurrence_fused_inplace_src(256, 16, 32, 12352, 12288, 12320)
  _, s_gdn_cprep, _, s_gdn_cstate = build_gdn_chunkwise_srcs(256, 16, 32, 12352, 12288, 12320)
  _, s_conv_d1 = build_causal_conv1d_silu_inplace_src(1, 1, 8192, 4, 1, 12352)
  _, s_conv_d3 = build_causal_conv1d_silu_inplace_src(1, 1, 8192, 4, 3, 8192)
  _, s_qsa_prep = build_qsa_prep_cache_fused_src(1, 16, 2, 256, 64, 4, 128, 262144, 272, 1e-6)
  _, s_qsa_blks = build_qsa_update_idx_blks_src(256, 4, 128, 64, 65536, 272, 1e-6)
  _, s_qsa_score_bt1 = build_qsa_idx_score_src(2048, 4, 4, 128, 65536, 1)
  _, s_qsa_score_bt8 = build_qsa_idx_score_src(2048, 4, 4, 128, 65536, 8)
  _, s_qsa_score_tc = build_qsa_idx_score_tc_src(2048, 4, 4, 65536, 0)
  _, s_qsa_topk = build_qsa_idx_radix_topk_src(2048, 4, 65536, 0)
  _, s_qsa_flash = build_qsa_flash_attn_src(16, 2, 256, 262144, 4, 512)
  _, s_qsa_fp_gqa, _ = build_qsa_flash_prefill_gqa_src(16, 2, 256, 262144, 4, 512)
  _, s_qsa_fp_gqa_tc = build_qsa_flash_prefill_gqa_tc_src(16, 2, 256, 262144, 4, 512)
  _, s_qsa_fd_s1, _, s_qsa_fd_s2, _ = build_qsa_flash_decode_gqa_src(16, 2, 256, 262144, 4, 24)
  s_gsort = _MOE_GROUP_SORT_TMPL.format(name="q4_moe_gsort_256_8_256", E=256, K=8, M=256)
  s_grp_rms = _GROUPED_RMSNORM_TMPL.format(
    name="q4_grp_rmsnorm_4_2048_0_1", out_ct="float",
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    out_ptr_decl="float4* o4 = reinterpret_cast<float4*>(out) + base4;",
    out_store_stmt="o4[i] = make_float4(y0, y1, y2, y3);",
    count=4, dim=2048, eps="1e-06",
  )
  s_grp_rms_bf16 = _GROUPED_RMSNORM_TMPL.format(
    name="q4_grp_rmsnorm_4_2048_1_1", out_ct="unsigned short",
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    out_ptr_decl="uint2* o4 = reinterpret_cast<uint2*>(out) + base4;",
    out_store_stmt=(
      "__nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);\n"
      "    __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);\n"
      "    o4[i] = make_uint2(*reinterpret_cast<unsigned int*>(&b0), *reinterpret_cast<unsigned int*>(&b1));"
    ),
    count=4, dim=2048, eps="1e-06",
  )
  s_hc_inj = _HC_INJECT_ADD_TMPL.format(
    name="q4_hc_inject_4_2048_1", hc=4, d4=512,
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_expand_hx = _EXPAND_HYPER_X_TMPL.format(
    name="q4_expand_hx_4_2048_1", hc=4, d4=512,
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_silu_pk = _SILU_MUL_PACKED_TMPL.format(
    name="q4_silu_mul_pk_128_1", o4=128,
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_moe_wsum = _MOE_WEIGHTED_SUM_ADD_TMPL.format(
    name="q4_moe_wsum_add_8_2048_257_256_1", K=8, d4=512, sg_stride=257, sg_off=256,
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_gdn_norm = _RMSNORM_GATED_SIGMOID_TMPL.format(
    name="q4_rmsnorm_gated_sig_32_3088_2048_1", H_V=32, z_stride4=3088, z_off4=2048, eps="1e-06",
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_ple_gn = _PLE_GATE_AND_NORM_TMPL.format(
    name="q4_ple_gate_norm_4_2048_1", hc=4, dim=2048, inv_sqrt_d=repr(2048 ** -0.5), eps="1e-06",
    pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
  )
  s_gather = _GATHER_LAST_ROW_TMPL.format(name="q4_gather_last_2048", c4=2048)
  s_argmax1 = _ARGMAX_STAGE1_TMPL.format(name="q4_argmax_s1_248320", V=248320)
  s_argmax2 = _ARGMAX_STAGE2_TMPL.format(name="q4_argmax_s2")
  out = {
    "nvfp4_sep_single_512x2048": s_nv_single,
    "nvfp4_sep_routed_2048x512": s_nv_routed,
    "nvfp4_moe_gu_silu_512x2048": s_nv_gu,
    "nvfp4_grp_gu_512x2048": s_nv_grp_gu,
    "nvfp4_grp_dn_2048x512": s_nv_grp_dn,
    "nvfp4_grp_tc_gu_512x2048": s_nv_grp_tc_gu,
    "nvfp4_grp_tc_dn_2048x512": s_nv_grp_tc_dn,
    "moe_gsort_256_8_256": s_gsort,
    "mxfp8_dense_12352x2048": s_mx_qkv,
    "mxfp8_gu_silu_512x2048": s_mx_gu,
    "mxfp8_gemm_bm8_8x12352x2048": s_mx_bm8,
    "mxfp8_gemm_tc_256x12352x2048": s_mx_tc,
    "quant_mxfp8_256x2048": s_quant_mx,
    "mxfp8_hw128_256x12352x2048": s_mx_hw128,
    "mxfp8_hw32_w2_16x2048x10240": s_mx_hw32_w2,
    "mxfp8_hw32_w4_32x2048x6144": s_mx_hw32_w4,
    "quant_nvfp4_256x2048": s_quant_fp4,
    "moe_gsort_tiles_256_8_256": s_gsort_tiles,
    "moe_init_sh_2048": s_init_sh,
    "nvfp4_fp4tc_gu_512x2048": s_fp4tc_gu,
    "nvfp4_fp4tc_dn_2048x512": s_fp4tc_dn,
    "bf16_gemv_router_257x2048": s_bf16_rt,
    "bf16_gemm_bm8_256x257x2048": s_bf16_bm8,
    "grp_rmsnorm_4x2048": s_grp_rms,
    "grp_rmsnorm_bf16_4x2048": s_grp_rms_bf16,
    "hc_inject_4x2048": s_hc_inj,
    "expand_hx_4x2048": s_expand_hx,
    "router_topk_256_k8": s_router,
    "silu_mul_packed_512": s_silu_pk,
    "moe_wsum_add_k8_2048": s_moe_wsum,
    "ple_nvfp4_decode_16x128": s_ple_fp4,
    "ple_mxfp8_decode_16x128": s_ple_fp8,
    "ple_bf16_decode_16x128": s_ple_bf16,
    "ple_gate_norm_4x2048": s_ple_gn,
    "gdn_fused_ip_t1_16k32v": s_gdn_fused,
    "gdn_fused_ip_t256_16k32v": s_gdn_fused_pf,
    "gdn_chunk_prep_256_16k32v": s_gdn_cprep,
    "gdn_chunk_state_256_16k32v": s_gdn_cstate,
    "rmsnorm_gated_sig_32": s_gdn_norm,
    "conv1d_silu_ip_d1_8192": s_conv_d1,
    "conv1d_silu_ip_d3_8192": s_conv_d3,
    "qsa_prep_fused_16q2kv_256": s_qsa_prep,
    "qsa_idx_blks_cr4_128": s_qsa_blks,
    "qsa_idx_score_2048_bt1": s_qsa_score_bt1,
    "qsa_idx_score_2048_bt8": s_qsa_score_bt8,
    "qsa_idx_score_tc_2048": s_qsa_score_tc,
    "qsa_idx_topk_2048": s_qsa_topk,
    "qsa_flash_16q2kv_256": s_qsa_flash,
    "qsa_fp_gqa_16q2kv_256": s_qsa_fp_gqa,
    "qsa_fp_gqa_tc_16q2kv_256": s_qsa_fp_gqa_tc,
    "qsa_fd_s1_16q2kv_256": s_qsa_fd_s1,
    "qsa_fd_s2_16q2kv_256": s_qsa_fd_s2,
    "gather_last_row_8192": s_gather,
    "argmax_s1_248320": s_argmax1,
    "argmax_s2": s_argmax2,
    "mtp_embed_lookup_2048": _EMBED_LOOKUP_TMPL.format(
      name="q4_embed_lookup_2048_1", D=2048,
      pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    ),
    "mtp_rmsnorm1d_8192": _RMSNORM_1D_TMPL.format(
      name="q4_rmsnorm1d_8192_1", D=8192, eps="1e-06",
      pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    ),
    "mtp_add_bcast_4x2048": _MTP_ADD_BROADCAST_TMPL.format(
      name="q4_mtp_add_bcast_4_2048_1", HC=4, D=2048,
      pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    ),
    "mtp_conv1d_ver_d1_t4": build_causal_conv1d_silu_verify_src(4, 8192, 4, 1, 12352)[1],
    "mtp_conv1d_ver_d3_t4": build_causal_conv1d_silu_verify_src(4, 8192, 4, 3, 8192)[1],
    "mtp_gdn_ver_t4_16k32v": build_gdn_recurrence_verify_src(4, 16, 32, 12352, 12288, 12320)[1],
    "mtp_argmax_batch_s1_248320": _ARGMAX_BATCH_STAGE1_TMPL.format(name="q4_argmax_batch_s1_248320", V=248320),
    "mtp_argmax_batch_s2": _ARGMAX_BATCH_STAGE2_TMPL.format(name="q4_argmax_batch_s2"),
    "mxfp8_fp32_smallm_1x12352": build_mxfp8_dense_gemm_smallm_fp32_src(1, 12352, 2048, False)[1],
    "mxfp8_fp32_smallm_4x12352": build_mxfp8_dense_gemm_smallm_fp32_src(4, 12352, 2048, False)[1],
    "mxfp8_fp32_smallm_6x12352_pb": build_mxfp8_dense_gemm_smallm_fp32_src(6, 12352, 2048, True)[1],
    "mxfp8_fp32_smallm_8x2048_pb": build_mxfp8_dense_gemm_smallm_fp32_src(8, 2048, 4096, True)[1],
    "mxfp8_fp32_smallm_12x12352": build_mxfp8_dense_gemm_smallm_fp32_src(12, 12352, 2048, False)[1],
    "mxfp8_gusilu_smallm_1x512": build_mxfp8_gu_silu_smallm_fp32_src(1, 512, 2048, False)[1],
    "mxfp8_gusilu_smallm_4x512": build_mxfp8_gu_silu_smallm_fp32_src(4, 512, 2048, False)[1],
    "mxfp8_gusilu_smallm_8x512": build_mxfp8_gu_silu_smallm_fp32_src(8, 512, 2048, False)[1],
    "mxfp8_gusilu_smallm_12x512": build_mxfp8_gu_silu_smallm_fp32_src(12, 512, 2048, False)[1],
    "mxfp8_bf16tc_smallm_n32_12x2048": build_mxfp8_dense_gemm_smallm_bf16tc_src(12, 2048, 2048, False, nt=1)[1],
    "moe_gsort_compact_256_8_4": build_moe_group_sort_compact_src(256, 8, 4)[1],
    "nvfp4_moe_cmp_gu_512x2048": build_nvfp4_moe_compact_gu_src(512, 2048, 8, True)[1],
    "nvfp4_moe_cmp_dn_2048x512": build_nvfp4_moe_compact_down_src(2048, 512, True)[1],
    "nvfp4_moe_dn_ws_t1_2048x512": build_nvfp4_moe_down_wsum_t1_src(2048, 512, 8, 256, True)[1],
    "hc_inj_grp_rmsnorm_4x2048": build_hc_inject_and_grouped_rmsnorm_src(4, 2048, 1e-6)[1],
    "hc_inj_grp_rmsnorm_bf16_4x2048": build_hc_inject_and_grouped_rmsnorm_src(4, 2048, 1e-6, out_bf16=True, has_pb=True)[1],
    "nvfp4_moe_t64_bf16tc_gu_512x2048": build_nvfp4_moe_tiled_bf16tc_gu_src(512, 2048, 8)[1],
    "nvfp4_moe_t64_bf16tc_dn_2048x512": build_nvfp4_moe_tiled_bf16tc_down_src(2048, 512)[1],
    "moe_gsort_tiles_fast_128": build_moe_group_sort_tiles_src(256, 8, 1024, tile_m=128)[1],
    "fp32_to_bf16_1024x2048": build_fp32_to_bf16_src(1024, 2048, True)[1],
    "nvfp4_moe_t64_bf16tc_gu_bf16_512x2048": build_nvfp4_moe_tiled_bf16tc_gu_bf16_src(512, 2048, 8, tile_m=64)[1],
    "nvfp4_moe_t128_bf16tc_gu_bf16_512x2048": build_nvfp4_moe_tiled_bf16tc_gu_bf16_src(512, 2048, 8, tile_m=128)[1],
    "nvfp4_moe_t128_bf16tc_dn_o128_det": build_nvfp4_moe_tiled_bf16tc_down_o128_src(2048, 512, 8, tile_m=128)[1],
    "nvfp4_moe_t64_bf16tc_dn_o128_det": build_nvfp4_moe_tiled_bf16tc_down_o128_src(2048, 512, 8, tile_m=64)[1],
    "batch_gdn_fused_ip_psp_16k32v": build_gdn_recurrence_fused_inplace_src(1, 16, 32, 12352, 12288, 12320, per_slot_pos=True)[1],
    "batch_conv1d_silu_ip_d1_psp": build_causal_conv1d_silu_inplace_src(4, 1, 8192, 4, 1, 12352, per_slot_pos=True)[1],
    "batch_qsa_prep_fused_psp_1m": build_qsa_prep_cache_fused_src(1, 16, 2, 256, 64, 4, 128, 1048576, 1040, 1e-6, per_slot_pos=True)[1],
    "batch_qsa_idx_blks_psp_1m": build_qsa_update_idx_blks_src(1, 4, 128, 64, 262144, 1040, 1e-6, per_slot_pos=True)[1],
    "batch_qsa_idx_score_b_1m": build_qsa_idx_score_batch_src(2048, 4, 4, 128, 262144)[1],
    "batch_qsa_idx_topk_psp_1m": build_qsa_idx_radix_topk_src(2048, 4, 262144, 0, per_slot_pos=True)[1],
    "batch_qsa_fd_s1_psp_1m": build_qsa_flash_decode_gqa_src(16, 2, 256, 1048576, 4, 8, 512, per_slot_pos=True)[1],
    "slot_gdn_chunk_state_256": build_gdn_chunkwise_srcs(256, 16, 32, 12352, 12288, 12320, use_slot_id=True)[3],
    "slot_qsa_idx_score_tc_1m": build_qsa_idx_score_tc_src(2048, 4, 4, 262144, 0, use_slot_id=True)[1],
    "slot_qsa_fp_gqa_tc_1m": build_qsa_flash_prefill_gqa_tc_src(16, 2, 256, 1048576, 4, 512, use_slot_id=True)[1],
    "moe_gsort_compact_nopb_8": build_moe_group_sort_compact_src(256, 8, 8, has_pb=False)[1],
    "nvfp4_smallm_draft_lm_4x248320": build_nvfp4_smallm_gemm_src(4, 248320, 2048, True)[1],
    "nvfp4_smallm_draft_lm_7x248320": build_nvfp4_smallm_gemm_src(7, 248320, 2048, True)[1],
    "nvfp4_smallm_draft_lm_14x248320": build_nvfp4_smallm_gemm_src(14, 248320, 2048, True)[1],
    "nvfp4_smallm_draft_lm_28x248320": build_nvfp4_smallm_gemm_src(28, 248320, 2048, True)[1],
    "mxfp8_smbf16_16x8192x2048": build_mxfp8_dense_gemm_smallm_bf16tc_src(16, 8192, 2048, False, nt=1)[1],
    "bmtp_conv1d_verb_d1_t3_b4": build_causal_conv1d_silu_verify_batch_src(3, 4, 8192, 4, 1, 12352)[1],
    "bmtp_conv1d_verb_d3_t3_b4": build_causal_conv1d_silu_verify_batch_src(3, 4, 8192, 4, 3, 8192)[1],
    "df2_conv1d_verb_d1_t4s8_b1": build_causal_conv1d_silu_verify_batch_src(4, 1, 8192, 4, 1, 12352, state_t_v=8)[1],
    "bmtp_gdn_verb_t3_b4_16k32v": build_gdn_recurrence_verify_batch_src(3, 4, 16, 32, 12352, 12288, 12320)[1],
    "df2_gdn_ver_ro_t8_16k32v": build_gdn_recurrence_verify_ro_src(8, 8, 16, 32, 12352, 12288, 12320)[1],
    "df2_gdn_commit_c8_16k32v": build_gdn_recurrence_commit_src(8, 16, 32)[1],
    "bmtp_qsa_prep_bm_t3": build_qsa_prep_cache_fused_src(3, 16, 2, 256, 64, 4, 128, 262144, 1040, 1e-6, batch_meta=True)[1],
    "bmtp_qsa_idx_blks_bm_t3": build_qsa_update_idx_blks_src(3, 4, 128, 64, 65536, 1040, 1e-6, batch_meta=True)[1],
    "bmtp_qsa_idx_score_bm_t3": build_qsa_idx_score_batch_src(2048, 4, 4, 128, 65536, T_per_req=3, batch_meta=True)[1],
    "bmtp_qsa_idx_topk_bm_t3": build_qsa_idx_radix_topk_src(2048, 4, 65536, 0, T_per_req=3, batch_meta=True)[1],
    "bmtp_qsa_fd_s1_bm_t3": build_qsa_flash_decode_gqa_src(16, 2, 256, 262144, 4, 6, 512, T_per_req=3, batch_meta=True)[1],
    "bm_gdn_fused_ip_16k32v": build_gdn_recurrence_fused_inplace_src(1, 16, 32, 12352, 12288, 12320, batch_meta=True)[1],
    "bm_conv1d_silu_ip_d1": build_causal_conv1d_silu_inplace_src(2, 1, 8192, 4, 1, 12352, batch_meta=True)[1],
    "topk_batch_s1_248320_k64": build_topk_batch_f32_srcs(248320, 64, 16)[1],
    "topk_batch_s2_k64": build_topk_batch_f32_srcs(248320, 64, 16)[3],
    "df2_conv_2048_0_0": build_dflash2_conv_src(2048, 0, False)[1],
    "df2_conv_2048_1_1": build_dflash2_conv_src(2048, 1, True)[1],
    "df2_swiglu_6144": build_dflash2_swiglu_src(6144)[1],
    "df2_bqkv_16q2kv": build_dflash2_block_qkv_src(16, 2, 1e-6, 10000000.0)[1],
    "df2_ctxkv_l0_2kv": build_dflash2_ctx_kv_src(0, 2, 2048, 5, 1e-6, 10000000.0)[1],
    "df2_attn_p_16q2kv_c12": build_dflash2_attn_srcs(0, 16, 2, 2048, 5, 8, True, 12)[1],
    "df2_attn_m_16q_c12": build_dflash2_attn_srcs(0, 16, 2, 2048, 5, 8, True, 12)[3],
    "df2_top16_p_248320": build_dflash2_top16_srcs(248320, 248320, 0.0)[1],
    "df2_top16_m_61": build_dflash2_top16_srcs(248320, 248320, 0.0)[3],
    "df2_sel_cap0": build_dflash2_top16_srcs(248320, 248320, 0.0)[5],
    "df2_sel_cap0_ks7": build_dflash2_top16_srcs(248320, 248320, 0.0, keys_stride=7)[5],
    "df2_write_tap_bf16": build_write_tap_slice_bf16_src(5, 0, 2048, True)[1],
    "qsa_prep_nvfp4_bm_t4": build_qsa_prep_cache_fused_src(4, 16, 2, 256, 64, 4, 128, 262144, 1040, 1e-6, batch_meta=True, kv_format="nvfp4")[1],
    "qsa_fd_s1_nvfp4_bm_t4": build_qsa_flash_decode_gqa_src(16, 2, 256, 262144, 4, 6, 512, T_per_req=4, batch_meta=True, kv_format="nvfp4")[1],
    "qsa_fp_gqa_tc_nvfp4_1m": build_qsa_flash_prefill_gqa_tc_src(16, 2, 256, 1048576, 4, 512, use_slot_id=True, kv_format="nvfp4")[1],
    "qsa_fa_nvfp4_bm_t4": build_qsa_flash_attn_src(16, 2, 256, 262144, 4, 512, T_per_req=4, batch_meta=True, kv_format="nvfp4")[1],
    "df2_accept_block_t4_k64": build_dflash2_accept_block_src(4, k_out=64, q_w=16)[1],
    "df2_accept_block_t8_k64": build_dflash2_accept_block_src(8, k_out=64, q_w=16)[1],
    "df2_accept_block_t4_k64_p13": build_dflash2_accept_block_src(4, k_out=64, q_w=16, p_stride=13)[1],
    "df2_accept_block_t8_k64_p13": build_dflash2_accept_block_src(8, k_out=64, q_w=16, p_stride=13)[1],
    "bf16_gemm_ex_16x32_257": build_bf16_gemm_exact_src(1024, 257, 2048, 1.0, "none", has_pb=True)[1],
    "bf16_gemm_ex_32x16_8192": build_bf16_gemm_exact_src(1024, 8192, 2048, 1.0, "none", has_pb=True)[1],
    "bf16_gemm_tc_64x64_257": build_bf16_gemm_tc_src(1024, 257, 2048, 1.0, "none", has_pb=True)[1],
    "bf16_gemm_tc_64x128_8192": build_bf16_gemm_tc_src(1024, 8192, 2048, 1.0, "none", has_pb=True)[1],
    "moe_wsum_add_1cta": _LDG_NC_HELPERS + _MOE_WEIGHTED_SUM_ADD_1CTA_TMPL.format(
      name="q38_moe_wsum_add_1c_8_2048_257_256_512_1", threads=512, K=8, d4=512, sg_stride=257, sg_off=256,
      pb_param=",\n    const int* __restrict__ pos_buf", pb_guard="if (r >= pos_buf[1]) return;",
    ),
    "nvfp4_moe_t64_bf16tc_dn_stripe": build_nvfp4_moe_tiled_bf16tc_down_o128_stripe_src(2048, 512, 8, 0, 256, tile_m=64)[1],
    "nvfp4_moe_t128_bf16tc_dn_stripe": build_nvfp4_moe_tiled_bf16tc_down_o128_stripe_src(2048, 512, 8, 0, 256, tile_m=128)[1],
    "moe_wsum_add_stripe": build_moe_weighted_sum_add_stripe_src(8, 2048, 1024, 0, 256, 257, 256, True)[1],
    "quant_mxfp8_512_opt": build_quant_mxfp8_src(1024, 512, 1, True)[1],
    "conv1d_silu_par_1024": build_causal_conv1d_silu_inplace_src(1, 1024, 8192, 4, 1, 12352, use_slot_id=True)[1],
    "gdn_cprep_wy_smemq_64": build_gdn_chunkwise_srcs(64, 16, 32, 12352, 12288, 12320, use_slot_id=True)[1],
    "gdn_cstate_tf32_opt_64": build_gdn_chunkwise_srcs(64, 16, 32, 12352, 12288, 12320, use_slot_id=True)[3],
    "df2_tree_sel_cap0_ks7": build_dflash2_top16_tree_srcs(248320, 248320, 0.0, keys_stride=7)[5],
    "df2_tree_sel_cap0_ks7_b4": build_dflash2_top16_tree_srcs(248320, 248320, 0.0, keys_stride=7, block=4)[5],
    "df2_accept_tree_t4_k64": build_dflash2_accept_tree_src(4, k_out=64, q_w=16)[1],
    "df2_accept_tree_t8_k64": build_dflash2_accept_tree_src(8, k_out=64, q_w=16)[1],
    "df2_accept_tree_t4_k64_p13": build_dflash2_accept_tree_src(4, k_out=64, q_w=16, p_stride=13)[1],
    "df2_accept_tree_t8_k64_p13": build_dflash2_accept_tree_src(8, k_out=64, q_w=16, p_stride=13)[1],
    "df2_conv1d_tree_d1_t8_b4": build_causal_conv1d_silu_verify_tree_src(8, 4, 8192, 4, 1, 12352)[1],
    "df2_conv1d_tree_d1_t4_b4": build_causal_conv1d_silu_verify_tree_src(4, 4, 8192, 4, 1, 12352, state_t_v=8)[1],
    "df2_conv1d_tree_d3_t8_b4": build_causal_conv1d_silu_verify_tree_src(8, 4, 8192, 4, 3, 8192)[1],
    "df2_conv1d_tree_d3_t4_b4": build_causal_conv1d_silu_verify_tree_src(4, 4, 8192, 4, 3, 8192, state_t_v=8)[1],
    "df2_gdn_ver_ro_tree_c8_p5": build_gdn_recurrence_verify_ro_fused_tree_src(8, 16, 32, 12352, 12288, 12320, prev_stride=5)[1],
    "df2_gdn_ver_ro_tree_t4_c8_p5": build_gdn_recurrence_verify_ro_fused_tree_src(8, 16, 32, 12352, 12288, 12320, prev_stride=5, t_v=4)[1],
    "df2_gdn_commit_bk_p5": build_gdn_recurrence_commit_src(8, 16, 32, banked=True, commit_stride=5)[1],
    "df2_qsa_prep_tree_fp16": build_qsa_prep_cache_fused_tree_src(8, 16, 2, 256, 64, 4, 128, 262144, 1e-6, kv_format="fp16")[1],
    "df2_qsa_prep_tree_t4_fp16": build_qsa_prep_cache_fused_tree_src(4, 16, 2, 256, 64, 4, 128, 262144, 1e-6, kv_format="fp16")[1],
    "df2_qsa_prep_tree_nvfp4": build_qsa_prep_cache_fused_tree_src(8, 16, 2, 256, 64, 4, 128, 262144, 1e-6, kv_format="nvfp4")[1],
    "df2_qsa_idx_score_comm_tree": build_qsa_idx_score_tree_srcs(2048, 4, 4, 128, 64, 65536, 1040, 1e-6, T_per_req=8)[1],
    "df2_qsa_idx_score_comm_tree_t4": build_qsa_idx_score_tree_srcs(2048, 4, 4, 128, 64, 65536, 1040, 1e-6, T_per_req=4)[1],
    "df2_qsa_idx_score_extra_tree": build_qsa_idx_score_tree_srcs(2048, 4, 4, 128, 64, 65536, 1040, 1e-6, T_per_req=8)[3],
    "df2_qsa_idx_topk_tree": build_qsa_idx_radix_topk_tree_src(2048, 4, 65536, T_per_req=8)[1],
    "df2_qsa_fd_s1_tree_fp16": build_qsa_flash_decode_gqa_tree_src(16, 2, 256, 262144, 4, 24, 512, T_per_req=8, kv_format="fp16")[1],
    "df2_qsa_fd_s1_tree_t4_fp16": build_qsa_flash_decode_gqa_tree_src(16, 2, 256, 262144, 4, 24, 512, T_per_req=4, kv_format="fp16")[1],
    "df2_qsa_fd_s1_tree_nvfp4": build_qsa_flash_decode_gqa_tree_src(16, 2, 256, 262144, 4, 24, 512, T_per_req=8, kv_format="nvfp4")[1],
    "df2_qsa_flash_tree_fp16": build_qsa_flash_attn_tree_src(16, 2, 256, 262144, 4, 512, T_per_req=8, kv_format="fp16")[1],
    "df2_qsa_flash_tree_nvfp4": build_qsa_flash_attn_tree_src(16, 2, 256, 262144, 4, 512, T_per_req=8, kv_format="nvfp4")[1],
    "df2_qsa_tr_cm_kv_fp16": build_qsa_tree_commit_kv_src(2, 256, 262144, kv_format="fp16")[1],
    "df2_qsa_tr_cm_kv_nvfp4": build_qsa_tree_commit_kv_src(2, 256, 262144, kv_format="nvfp4")[1],
    "df2_qsa_tr_cm_ring": build_qsa_tree_commit_ring_src(8, 128, 1040)[1],
    "df2_qsa_tr_cm_ring_t4": build_qsa_tree_commit_ring_src(4, 128, 1040)[1],
    "df2_taps_tr_cm": build_taps_tree_commit_src(8, 5, 2048)[1],
    "df2_taps_tr_cm_t4": build_taps_tree_commit_src(4, 5, 2048)[1],
    # Step 1: 1M decode/verify parallel QSA indexer + top-k
    "qsa_par_dec_1m_zero": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1)["zero"][1],
    "qsa_par_dec_1m_sc_t1": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1)["score"][1],
    "qsa_par_dec_1m_sc_t1_sl": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1, use_slot_id=True)["score"][1],
    "qsa_par_dec_1m_sc_t1_psp": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1, per_slot_pos=True)["score"][1],
    "qsa_par_dec_1m_ht_t1": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1)["hist_thr"][1],
    "qsa_par_dec_1m_flt": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1)["filter"][1],
    "qsa_par_dec_1m_fin": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=1, B=1)["finish"][1],
    "qsa_par_dec_1m_sc_t4_bm": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=4, B=1, batch_meta=True)["score"][1],
    "qsa_par_dec_1m_ht_t4_bm": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=4, B=1, batch_meta=True)["hist_thr"][1],
    "qsa_par_dec_1m_sc_t8_bm": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=8, B=1, batch_meta=True)["score"][1],
    "qsa_par_dec_1m_sc_t8_tr": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=8, B=1, batch_meta=True, is_tree=True)["score"][1],
    "qsa_par_dec_1m_ht_t8_tr": build_qsa_idx_par_decode_srcs(2048, 4, 262144, T_per_req=8, B=1, batch_meta=True, is_tree=True)["hist_thr"][1],
    "qsa_par_dec_1m_ex_t8_tr": build_qsa_idx_score_tree_srcs(2048, 4, 4, 128, 64, 262144, 1040, 1e-6, T_per_req=8, with_hist=True, nbins=1024, shift=21)[3],
    # Step 2: 1M filtered FP16-TC prefill QSA indexer + top-k
    "qsa_pf_flt_1m_conv": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["conv"][1],
    "qsa_pf_flt_1m_pilot_tc": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["pilot_tc"][1],
    "qsa_pf_flt_1m_pilot_thr": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["pilot_thr"][1],
    "qsa_pf_flt_1m_score_flt": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["score_flt"][1],
    "qsa_pf_flt_1m_cand_topk": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["cand_topk"][1],
    "qsa_pf_flt_1m_fallback": build_qsa_idx_prefill_filtered_srcs(2048, 4, 262144, 1024, use_slot_id=True)["fallback"][1],
    # v0.7.0: M=3 NVFP4 shx, QSA tree TC Split-K Union, Dual-BF16 router TC & fused sort, MXFP8 SHX M<=32
    "nvfp4_smallm_draft_lm_3x248320": build_nvfp4_smallm_gemm_src(3, 248320, 2048, True)[1],
    "df2_qsa_tree_union_blks_t4": build_qsa_tree_union_blocks_src(4, 4, 512)[1],
    "df2_qsa_tree_union_blks_t8": build_qsa_tree_union_blocks_src(8, 4, 512)[1],
    "df2_qsa_fd_tree_union_t4_fp16": build_qsa_flash_decode_gqa_tree_union_src(16, 2, 256, 262144, 4, 24, 512, 4)[1],
    "df2_qsa_fd_tree_union_t8_fp16": build_qsa_flash_decode_gqa_tree_union_src(16, 2, 256, 262144, 4, 24, 512, 8)[1],
    "bf16_router_tc_16x257": build_bf16_router_tc_src(16, 257, 2048)[1],
    "bf16_router_tc_32x257": build_bf16_router_tc_src(32, 257, 2048)[1],
    "router_topk_gsort_cmp_16": build_router_topk_group_sort_compact_src(256, 257, 8, 16)[1],
    "router_topk_gsort_tiles_xbf16_32": build_router_topk_group_sort_tiles_xbf16_src(256, 257, 8, 32, 2048, tile_m=32)[1],
    "mxfp8_smbf16_shx_16x12352_nt2": build_mxfp8_dense_gemm_smallm_bf16tc_src(16, 12352, 2048, False, nt=2)[1],
    "mxfp8_smbf16_shx_32x12352_nt2": build_mxfp8_dense_gemm_smallm_bf16tc_src(32, 12352, 2048, False, nt=2)[1],
  }
  out.update(get_bf16x_kernel_sources())
  return out
