"""Standalone lossless 12-bit bf16x compression and Blackwell Tensor Core GEMM kernels.

Covers both the 248,320-vocab LM head and the 81x 4-stream Hyper-Connections
GatedResidual projections (down_inj + up_mix).
"""

from __future__ import annotations

from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import ceildiv
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops

from cuda_runtime import _as_contig, _compile_cuda


_TC_MMA_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned int tc_pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ void ldmatrix_x4(unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void tc_mma_m16n8k16(float (&d)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
                                                unsigned int b0, unsigned int b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""


_BF16X_HELPER = """
template <unsigned int M_MUL>
__device__ __forceinline__ unsigned int bf16x_mad_imm(unsigned int a, unsigned int c) {
  unsigned int d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M_MUL), "r"(c));
  return d;
}
__device__ __forceinline__ uint4 bf16x_dec(unsigned int s0, unsigned int s1, unsigned int e, unsigned int hb) {
  const unsigned int e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100u) & 0x807F807Fu) | bf16x_mad_imm<128u>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322u) & 0x807F807Fu) | bf16x_mad_imm<8u>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100u) & 0x807F807Fu) | bf16x_mad_imm<128u>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322u) & 0x807F807Fu) | bf16x_mad_imm<8u>(e2 & 0x00F000F0u, hb);
  return o;
}
__device__ __forceinline__ uint4 bf16x_ldg(unsigned int h, const void* r_ptr, const void* s_ptr, const void* e_ptr) {
  uint4 v;
  asm volatile(
    "{\\n\\t.reg .pred p;\\n\\tsetp.lt.s32 p, %4, 0;\\n\\t"
    "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\\n\\t"
    "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\\n\\t"
    "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\\n\\t}"
    : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
    : "r"(h), "l"(r_ptr), "l"(s_ptr), "l"(e_ptr));
  return v;
}
"""


_BF16X_PACK_P1_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint2* __restrict__ sm_out,
    unsigned int* __restrict__ exp_out,
    unsigned int* __restrict__ hdr_out,
    unsigned int* __restrict__ raw_cnt,
    const unsigned short* __restrict__ w) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr unsigned long long TOTAL_TILES = {T}ULL;

  unsigned long long tile_idx = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)(threadIdx.x >> 5);
  if (tile_idx >= TOTAL_TILES) return;
  int lane = threadIdx.x & 31;
  int lt = lane & 3;
  unsigned long long n8 = tile_idx / (unsigned long long)KT;
  int p = (int)(tile_idx % (unsigned long long)KT);
  int row = (int)n8 * 8 + (lane >> 2);

  unsigned short b[8];
  int min_e = 255, max_e = 0;
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    int col = p * 32 + 16 * (j >> 2) + 2 * lt + (j & 1) + 8 * ((j >> 1) & 1);
    unsigned short v = (row < O) ? w[(unsigned long long)row * I + col] : 0u;
    b[j] = v;
    int e = (int)((v >> 7) & 0xFFu);
    if (e < min_e) min_e = e;
    if (e > max_e) max_e = e;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    min_e = min(min_e, __shfl_xor_sync(0xffffffffu, min_e, off));
    max_e = max(max_e, __shfl_xor_sync(0xffffffffu, max_e, off));
  }}

  if (max_e - min_e < 16) {{
    unsigned int s0 = 0u, s1 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      unsigned int sm0 = (((unsigned int)b[j] >> 8) & 0x80u) | ((unsigned int)b[j] & 0x7Fu);
      unsigned int sm1 = (((unsigned int)b[j + 4] >> 8) & 0x80u) | ((unsigned int)b[j + 4] & 0x7Fu);
      s0 |= sm0 << (j * 8);
      s1 |= sm1 << (j * 8);
    }}
    unsigned int d0 = ((unsigned int)((b[0] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d1 = ((unsigned int)((b[1] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d2 = ((unsigned int)((b[2] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d3 = ((unsigned int)((b[3] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d4 = ((unsigned int)((b[4] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d5 = ((unsigned int)((b[5] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d6 = ((unsigned int)((b[6] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d7 = ((unsigned int)((b[7] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int ep = d0 | (d2 << 4) | (d4 << 8) | (d6 << 12)
                    | (d1 << 16) | (d3 << 20) | (d5 << 24) | (d7 << 28);
    sm_out[tile_idx * 32ULL + lane] = make_uint2(s0, s1);
    exp_out[tile_idx * 32ULL + lane] = ep;
    if (lane == 0) hdr_out[tile_idx] = ((unsigned int)min_e << 23) | ((unsigned int)min_e << 7);
  }} else {{
    sm_out[tile_idx * 32ULL + lane] = make_uint2(0u, 0u);
    exp_out[tile_idx * 32ULL + lane] = 0u;
    if (lane == 0) {{
      unsigned int r_idx = atomicAdd(raw_cnt, 1u);
      hdr_out[tile_idx] = 0x80000000u | r_idx;
    }}
  }}
}}
"""


_BF16X_PACK_P2_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint4* __restrict__ raw_out,
    const unsigned int* __restrict__ hdr_in,
    const unsigned short* __restrict__ w) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr unsigned long long TOTAL_TILES = {T}ULL;

  unsigned long long tile_idx = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)(threadIdx.x >> 5);
  if (tile_idx >= TOTAL_TILES) return;
  unsigned int h = hdr_in[tile_idx];
  if ((int)h >= 0) return;

  int lane = threadIdx.x & 31;
  int lt = lane & 3;
  unsigned long long n8 = tile_idx / (unsigned long long)KT;
  int p = (int)(tile_idx % (unsigned long long)KT);
  int row = (int)n8 * 8 + (lane >> 2);
  unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);

  unsigned short b[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    int col = p * 32 + 16 * (j >> 2) + 2 * lt + (j & 1) + 8 * ((j >> 1) & 1);
    b[j] = (row < O) ? w[(unsigned long long)row * I + col] : 0u;
  }}
  uint4 rv;
  rv.x = (unsigned int)b[0] | ((unsigned int)b[1] << 16);
  rv.y = (unsigned int)b[2] | ((unsigned int)b[3] << 16);
  rv.z = (unsigned int)b[4] | ((unsigned int)b[5] << 16);
  rv.w = (unsigned int)b[6] | ((unsigned int)b[7] << 16);
  raw_out[r_idx * 32ULL + lane] = rv;
}}
"""


_DENSE_BF16X_GEMM_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    {out_ct}* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int N8 = {N8};
  constexpr int KT = {KT};
  constexpr int WARPS = {warps};
  constexpr int THREADS = {threads};
  constexpr int MT = {MT};
  constexpr int NT = {NT};
  constexpr int TC = {TC};
  constexpr int CHUNKS = KT / TC;
  constexpr int ROWS = {ROWS};
  constexpr int K_CHUNK = TC * 32;
  constexpr int SH_STRIDE = K_CHUNK + 8;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE_MUL = QKV_MODE ? 3 : 1;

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
  int nb0 = (blockIdx.x * WARPS + warp) * NT;
  int col0_cta = blockIdx.x * (WARPS * NT * 8);
  int src_idx = QKV_MODE ? ((col0_cta >= K_OFF && col0_cta < V_OFF) ? 1 : ((col0_cta >= V_OFF && col0_cta < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][SH_STRIDE];

  unsigned long long tile0[NT];
  #pragma unroll
  for (int j = 0; j < NT; j++) {{
    int n_clamped = nb0 + j;
    if (n_clamped >= N8) n_clamped = N8 - 1;
    tile0[j] = (unsigned long long)n_clamped * (unsigned long long)KT;
  }}

  auto heads = [&](int c) -> unsigned int {{
    if (lane >= NT * TC || c >= CHUNKS) return 0u;
    int j = lane / TC;
    int t = lane % TC;
    return hdr_buf[tile0[j] + (unsigned long long)(c * TC + t)];
  }};

  auto load_tiles = [&](uint4 (&v)[NT][TC], unsigned int hh, int c) {{
    #pragma unroll
    for (int j = 0; j < NT; j++) {{
      #pragma unroll
      for (int t = 0; t < TC; t++) {{
        unsigned int h = __shfl_sync(0xffffffffu, hh, j * TC + t);
        unsigned long long ti = tile0[j] + (unsigned long long)(c * TC + t);
        unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
        v[j][t] = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
      }}
    }}
  }};

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * K_CHUNK;
    int x_loads = active_rows * {x_loads_per_row};
    for (int q = tid; q < x_loads; q += THREADS) {{
      {x_stage_body}
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; mi++)
    #pragma unroll
    for (int j = 0; j < NT; j++) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 cur[NT][TC], nxt[NT][TC];
  unsigned int hc = heads(0);
  unsigned int hn = heads(1);
  load_tiles(cur, hc, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; c++) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) {{
      load_tiles(nxt, hn, c + 1);
      stage_x(cur_buf ^ 1, c + 1);
    }}
    unsigned int hcur = hc;
    #pragma unroll
    for (int t = 0; t < TC; t++) {{
      uint4 bw[NT];
      #pragma unroll
      for (int j = 0; j < NT; j++) {{
        unsigned int h = __shfl_sync(0xffffffffu, hcur, j * TC + t);
        uint4 v = cur[j][t];
        bw[j] = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
      }}
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        int k_sub = t * 32 + s * 16;
        #pragma unroll
        for (int mi = 0; mi < MT; mi++) {{
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq][k_sub]);
          unsigned int a0 = sx0[lt], a2 = sx0[4 + lt];
          unsigned int a1 = 0u, a3 = 0u;
          if constexpr (ROWS > 8) {{
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq + 8][k_sub]);
            a1 = sx1[lt]; a3 = sx1[4 + lt];
          }}
          #pragma unroll
          for (int j = 0; j < NT; j++) {{
            unsigned int b0 = (s == 0) ? bw[j].x : bw[j].z;
            unsigned int b1 = (s == 0) ? bw[j].y : bw[j].w;
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) {{
      #pragma unroll
      for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int t = 0; t < TC; t++) cur[j][t] = nxt[j][t];
      hc = hn;
      hn = heads(c + 2);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; mi++) {{
    int gm0 = m0 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < NT; j++) {{
      int col = (nb0 + j) * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        {store_gm0}
      }}
      if constexpr (ROWS > 8) {{
        if (gm1 < m_eff) {{
          {store_gm1}
        }}
      }}
    }}
  }}
}}
"""


_DENSE_BF16X_PREFILL_128x128_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    {out_ct}* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int N8 = {N8};
  constexpr int KT = {KT};
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE_MUL = QKV_MODE ? 3 : 1;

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
  int active_rows = m_eff - m0;
  if (active_rows > 128) active_rows = 128;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int wm = warp >> 2;
  int wn = warp & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][128][40];
  __shared__ __align__(16) __nv_bfloat16 sh_w[2][128][40];

  int n_idx0 = (n0 >> 3) + warp * 2;
  int n_idx1 = n_idx0 + 1;
  if (n_idx0 >= N8) n_idx0 = N8 - 1;
  if (n_idx1 >= N8) n_idx1 = N8 - 1;
  unsigned long long base0 = (unsigned long long)n_idx0 * (unsigned long long)KT;
  unsigned long long base1 = (unsigned long long)n_idx1 * (unsigned long long)KT;

  auto stage_x = [&](int buf, int k) {{
    int k_base = k * 32;
    int x_loads = active_rows * {x_loads_per_row};
    for (int q = tid; q < x_loads; q += 256) {{
      {x_stage_body}
    }}
  }};

  auto load_w = [&](uint4 &v0, uint4 &v1, unsigned int &h0, unsigned int &h1, int k) {{
    unsigned long long ti0 = base0 + (unsigned long long)k;
    unsigned long long ti1 = base1 + (unsigned long long)k;
    h0 = hdr_buf[ti0];
    h1 = hdr_buf[ti1];
    unsigned long long r0 = (unsigned long long)(h0 & 0x7FFFFFFFu);
    unsigned long long r1 = (unsigned long long)(h1 & 0x7FFFFFFFu);
    v0 = bf16x_ldg(h0, raw_buf + r0 * 32ULL + lane, sm_buf + ti0 * 32ULL + lane, exp_buf + ti0 * 32ULL + lane);
    v1 = bf16x_ldg(h1, raw_buf + r1 * 32ULL + lane, sm_buf + ti1 * 32ULL + lane, exp_buf + ti1 * 32ULL + lane);
  }};

  auto store_w = [&](int buf, uint4 v0, uint4 v1, unsigned int h0, unsigned int h1) {{
    uint4 bw0 = ((int)h0 < 0) ? v0 : bf16x_dec(v0.x, v0.y, v0.z, h0);
    uint4 bw1 = ((int)h1 < 0) ? v1 : bf16x_dec(v1.x, v1.y, v1.z, h1);
    unsigned int* d0 = reinterpret_cast<unsigned int*>(&sh_w[buf][warp * 16 + gq][0]);
    d0[lt] = bw0.x; d0[4 + lt] = bw0.y; d0[8 + lt] = bw0.z; d0[12 + lt] = bw0.w;
    unsigned int* d1 = reinterpret_cast<unsigned int*>(&sh_w[buf][warp * 16 + 8 + gq][0]);
    d1[lt] = bw1.x; d1[4 + lt] = bw1.y; d1[8 + lt] = bw1.z; d1[12 + lt] = bw1.w;
  }};

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; mi++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 nw0, nw1;
  unsigned int nh0, nh1;
  stage_x(0, 0);
  load_w(nw0, nw1, nh0, nh1, 0);
  store_w(0, nw0, nw1, nh0, nh1);
  __syncthreads();

  for (int k = 0; k < KT; k++) {{
    int st = k & 1;
    if (k + 1 < KT) {{
      stage_x(st ^ 1, k + 1);
      load_w(nw0, nw1, nh0, nh1, k + 1);
    }}
    #pragma unroll
    for (int k16 = 0; k16 < 2; k16++) {{
      unsigned int b0[4], b1[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        ldmatrix_x2(b0[j], b1[j], &sh_w[st][wn * 32 + j * 8 + (lane & 7)][k16 * 16 + (((lane >> 3) & 1) * 8)]);
      }}
      #pragma unroll
      for (int mi = 0; mi < 4; mi++) {{
        unsigned int a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &sh_x[st][wm * 64 + mi * 16 + (lane & 15)][k16 * 16 + ((lane >> 4) * 8)]);
        #pragma unroll
        for (int j = 0; j < 4; j++) {{
          tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0[j], b1[j]);
        }}
      }}
    }}
    if (k + 1 < KT) {{
      store_w(st ^ 1, nw0, nw1, nh0, nh1);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < 4; mi++) {{
    int gm0 = m0 + wm * 64 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int col = n0 + wn * 32 + j * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        {store_gm0}
      }}
      if constexpr (ROWS > 8) {{
        if (gm1 < m_eff) {{
          {store_gm1}
        }}
      }}
    }}
  }}
}}
"""


def pack_bf16_to_bf16x(w_buf: Tensor, O: int, I: int) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
  """Losslessly pack contiguous (O, I) BF16 weights into 12-bit bf16x tiles on GPU."""
  assert I % 32 == 0 and O > 0 and w_buf.nbytes() == O * I * 2
  dev = w_buf.device
  assert isinstance(dev, str)
  w_c = w_buf.contiguous() if w_buf.uop.contiguous_view_offset() != 0 else w_buf
  N8 = ceildiv(O, 8)
  KT = I // 32
  T = N8 * KT
  g0 = ceildiv(T, 8)

  name_p1 = f"q38_bf16x_pack_p1_{O}_{I}"
  src_p1 = _BF16X_PACK_P1_BODY.format(name=name_p1, O=O, I=I, KT=KT, T=T)
  lib_p1 = _compile_cuda(dev, name_p1, src_p1)
  est_p1 = Estimates(ops=T * 256 * 6, mem=O * I * 2 + T * 388)

  sm_buf = Tensor.empty((T, 32, 2), dtype=dtypes.uint32, device=dev)
  exp_buf = Tensor.empty((T, 32), dtype=dtypes.uint32, device=dev)
  hdr_buf = Tensor.empty((T,), dtype=dtypes.uint32, device=dev)
  raw_cnt = Tensor.zeros((1,), dtype=dtypes.uint32, device=dev).realize()

  def fxn_p1(sm_u: UOp, exp_u: UOp, hdr_u: UOp, cnt_u: UOp, w_u: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(sm_u.base, exp_u.base, hdr_u.base, cnt_u.base, w_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name_p1, estimates=est_p1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p1), UOp(Ops.BINARY, arg=lib_p1)))

  res_p1 = sm_buf.custom_kernel(exp_buf, hdr_buf, raw_cnt, w_c, fxn=fxn_p1)
  sm_out, exp_out, hdr_out, cnt_out = res_p1[0], res_p1[1], res_p1[2], res_p1[3]
  Tensor.realize(sm_out, exp_out, hdr_out, cnt_out)
  n_raw = int(cnt_out.item())

  raw_buf = Tensor.zeros((max(n_raw, 1), 32, 4), dtype=dtypes.uint32, device=dev)
  if n_raw > 0:
    name_p2 = f"q38_bf16x_pack_p2_{O}_{I}"
    src_p2 = _BF16X_PACK_P2_BODY.format(name=name_p2, O=O, I=I, KT=KT, T=T)
    lib_p2 = _compile_cuda(dev, name_p2, src_p2)
    est_p2 = Estimates(ops=n_raw * 256, mem=T * 4 + n_raw * 1024)

    def fxn_p2(raw_u: UOp, hdr_u: UOp, w_u: UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      sink = UOp.sink(raw_u.base, hdr_u.base, w_u.base, lidx, gidx0,
                      arg=KernelInfo(name=name_p2, estimates=est_p2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p2), UOp(Ops.BINARY, arg=lib_p2)))

    raw_buf = raw_buf.custom_kernel(hdr_out, w_c, fxn=fxn_p2)[0]
  Tensor.realize(raw_buf)
  return sm_out, exp_out, hdr_out, raw_buf, O, I


def cuda_dense_bf16x_gemm(sm_buf: Tensor, exp_buf: Tensor, hdr_buf: Tensor, raw_buf: Tensor, x: Tensor,
                          M: int, O: int, I: int, pos_buf: Tensor | None = None,
                          qkv_mode: bool = False, k_off: int = 3072, v_off: int = 4096, g_off: int = 5120,
                          out_dtype: DType = dtypes.float32, out_buf: Tensor | None = None) -> Tensor:
  assert I % 32 == 0 and O > 0 and M > 0
  dev = sm_buf.device
  assert isinstance(dev, str)
  N8 = ceildiv(O, 8)
  KT = I // 32
  use_pf128 = (M >= 128 and O >= 128
               and (not qkv_mode or (k_off % 128 == 0 and v_off % 128 == 0 and g_off % 128 == 0)))
  if use_pf128:
    threads = 256
    k_chunk_elems = 32
  else:
    if M <= 16:
      MT = 1
      warps = 3 if (not qkv_mode and O <= 4096 and N8 % 3 == 0) else (4 if O <= 16384 else 8)
      NT = 1
      TC = 4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1)
    elif M <= 32:
      MT = 2
      warps = 3 if (not qkv_mode and O <= 4096 and N8 % 3 == 0) else (4 if O <= 16384 else 8)
      NT = 1
      TC = 4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1)
    else:
      MT = 4
      warps = 8
      NT = 2
      TC = 2 if KT % 2 == 0 else 1
    threads = warps * 32
    cta_cols = warps * NT * 8
    assert (not qkv_mode) or (k_off % cta_cols == 0 and v_off % cta_cols == 0 and g_off % cta_cols == 0)
    k_chunk_elems = TC * 32
  has_pb = pos_buf is not None
  out_bf16 = (out_dtype == dtypes.bfloat16)
  in_dt = x.dtype if x.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) else dtypes.float32
  in_tag = "f16" if in_dt == dtypes.half else ("bf16" if in_dt == dtypes.bfloat16 else "f32")
  extra_header = "#include <cuda_fp16.h>" if in_dt == dtypes.half else ""
  if in_dt == dtypes.bfloat16:
    x_ct = "uint4"
    x_loads_per_row = k_chunk_elems // 8
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 8;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      *reinterpret_cast<uint4*>(&sh_x[buf][r][kc]) = x[row_x * (I / 8) + ((k_base + kc) >> 3)];")
  elif in_dt == dtypes.half:
    x_ct = "uint2"
    x_loads_per_row = k_chunk_elems // 4
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 4;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);\n"
      "      uint2 raw = x[row_x * (I / 4) + ((k_base + kc) >> 2)];\n"
      "      const __half2* hp = reinterpret_cast<const __half2*>(&raw);\n"
      "      float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);\n"
      "      dst[0] = __floats2bfloat162_rn(f0.x, f0.y); dst[1] = __floats2bfloat162_rn(f1.x, f1.y);")
  else:
    x_ct = "float"
    x_loads_per_row = k_chunk_elems // 4
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 4;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      float4 xv = *reinterpret_cast<const float4*>(x + row_x * I + k_base + kc);\n"
      "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);\n"
      "      dst[0] = __floats2bfloat162_rn(xv.x, xv.y); dst[1] = __floats2bfloat162_rn(xv.z, xv.w);")
  out_ct = "__nv_bfloat16" if out_bf16 else "float"
  if out_bf16:
    if O % 2 == 0:
      store_gm0 = "if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm0 * O + col]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);"
      store_gm1 = "if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm1 * O + col]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);"
    else:
      store_gm0 = ("if (col < O) out[(unsigned long long)gm0 * O + col] = __float2bfloat16_rn(acc[mi][j][0]);\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = __float2bfloat16_rn(acc[mi][j][1]);")
      store_gm1 = ("if (col < O) out[(unsigned long long)gm1 * O + col] = __float2bfloat16_rn(acc[mi][j][2]);\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = __float2bfloat16_rn(acc[mi][j][3]);")
  else:
    if O % 2 == 0:
      store_gm0 = "if (col + 1 < O) *reinterpret_cast<float2*>(&out[(unsigned long long)gm0 * O + col]) = make_float2(acc[mi][j][0], acc[mi][j][1]);"
      store_gm1 = "if (col + 1 < O) *reinterpret_cast<float2*>(&out[(unsigned long long)gm1 * O + col]) = make_float2(acc[mi][j][2], acc[mi][j][3]);"
    else:
      store_gm0 = ("if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mi][j][0];\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mi][j][1];")
      store_gm1 = ("if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mi][j][2];\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mi][j][3];")

  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  if use_pf128:
    name = f"q38_bf16x_pf128_{in_tag}_{'bf16' if out_bf16 else 'f32'}_{M}_{O}_{I}_{int(has_pb)}_{int(qkv_mode)}"
    src = _TC_MMA_HELPER + _BF16X_HELPER + _DENSE_BF16X_PREFILL_128x128_BODY.format(
      extra_header=extra_header, name=name, out_ct=out_ct, x_ct=x_ct, pb_param=pb_param,
      M=M, O=O, I=I, N8=N8, KT=KT, qkv_mode=int(qkv_mode),
      k_off=k_off, v_off=v_off, g_off=g_off, m_eff_expr=m_eff_expr,
      x_loads_per_row=x_loads_per_row, x_stage_body=x_stage_body,
      store_gm0=store_gm0, store_gm1=store_gm1)
    g0 = ceildiv(O, 128)
    g1 = ceildiv(M, 128)
  else:
    rows_tile = 8 if (MT == 1 and M <= 8) else (MT * 16)
    name = f"q38_bf16x_{in_tag}_{'bf16' if out_bf16 else 'f32'}_{M}_{O}_{I}_w{warps}_r{rows_tile}_nt{NT}_tc{TC}_{int(has_pb)}_{int(qkv_mode)}"
    src = _TC_MMA_HELPER + _BF16X_HELPER + _DENSE_BF16X_GEMM_BODY.format(
      extra_header=extra_header, name=name, out_ct=out_ct, x_ct=x_ct, pb_param=pb_param,
      M=M, O=O, I=I, N8=N8, KT=KT, warps=warps, threads=threads, MT=MT, NT=NT, TC=TC, ROWS=rows_tile,
      qkv_mode=int(qkv_mode), k_off=k_off, v_off=v_off, g_off=g_off, m_eff_expr=m_eff_expr,
      x_loads_per_row=x_loads_per_row, x_stage_body=x_stage_body,
      store_gm0=store_gm0, store_gm1=store_gm1)
    g0 = ceildiv(N8, warps * NT)
    g1 = ceildiv(M, rows_tile)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * O * I * 2, mem=int(O * I * 1.54) + M * (3 if qkv_mode else 1) * I * in_dt.itemsize + M * O * (2 if out_bf16 else 4))
  x_c = _as_contig(x, in_dt)
  out_dt_actual = dtypes.bfloat16 if out_bf16 else dtypes.float32
  if out_buf is not None:
    assert tuple(int(d) for d in out_buf.shape) == (M, O) and out_buf.dtype == out_dt_actual and out_buf.device == dev
    out = out_buf
  else:
    out = Tensor.empty((M, O), dtype=out_dt_actual, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, x_c, *extra, fxn=fxn)[0]


_BF16X_HC_DOWN_INJ_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ mix_mid,
    {inj_param}
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int LR = {LR};
  constexpr int HC = {HC};
  constexpr int HAS_INJ = {has_inj};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr int MT = {MT};
  constexpr int ROWS = MT * 16;
  constexpr int K_GROUPS = (KT + 3) / 4;
  constexpr float INV_HC = 1.0f / float(HC);

  int m0 = blockIdx.y * ROWS;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > ROWS) active_rows = ROWS;

  int n8 = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  unsigned long long tile_base = (unsigned long long)n8 * (unsigned long long)KT;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][136];
  __shared__ float sh_red[4][MT][32][4];

  auto stage_x = [&](int buf, int g) {{
    int k_base = g * 128;
    int k_rem = I - k_base;
    int k_loads = (k_rem >= 128) ? 32 : (k_rem / 4);
    int total = active_rows * k_loads;
    for (int q = tid; q < total; q += 128) {{
      int r = q / k_loads;
      int kc = (q - r * k_loads) * 4;
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)(m0 + r) * I + k_base + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  auto load_tile = [&](uint4 &v, unsigned int &h, int g) {{
    int kt_idx = g * 4 + warp;
    if (kt_idx < KT) {{
      unsigned long long ti = tile_base + (unsigned long long)kt_idx;
      h = hdr_buf[ti];
      unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
      v = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
    }} else {{
      h = 0u;
      v = make_uint4(0u, 0u, 0u, 0u);
    }}
  }};

  float acc[MT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  uint4 cur_v, nxt_v;
  unsigned int cur_h = 0u, nxt_h = 0u;
  load_tile(cur_v, cur_h, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int g = 0; g < K_GROUPS; ++g) {{
    int cur_buf = g & 1;
    if (g + 1 < K_GROUPS) {{
      load_tile(nxt_v, nxt_h, g + 1);
      stage_x(cur_buf ^ 1, g + 1);
    }}
    if (g * 4 + warp < KT) {{
      uint4 bw = ((int)cur_h < 0) ? cur_v : bf16x_dec(cur_v.x, cur_v.y, cur_v.z, cur_h);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {{
        int k_sub = warp * 32 + s * 16;
        unsigned int b0 = (s == 0) ? bw.x : bw.z;
        unsigned int b1 = (s == 0) ? bw.y : bw.w;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {{
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(acc[mi], a0, a1, a2, a3, b0, b1);
        }}
      }}
    }}
    if (g + 1 < K_GROUPS) {{
      cur_v = nxt_v;
      cur_h = nxt_h;
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    sh_red[warp][mi][lane][0] = acc[mi][0];
    sh_red[warp][mi][lane][1] = acc[mi][1];
    sh_red[warp][mi][lane][2] = acc[mi][2];
    sh_red[warp][mi][lane][3] = acc[mi][3];
  }}
  __syncthreads();

  if (warp == 0) {{
    int col = n8 * 8 + 2 * lt;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {{
      float v0 = sh_red[0][mi][lane][0] + sh_red[1][mi][lane][0] + sh_red[2][mi][lane][0] + sh_red[3][mi][lane][0];
      float v1 = sh_red[0][mi][lane][1] + sh_red[1][mi][lane][1] + sh_red[2][mi][lane][1] + sh_red[3][mi][lane][1];
      float v2 = sh_red[0][mi][lane][2] + sh_red[1][mi][lane][2] + sh_red[2][mi][lane][2] + sh_red[3][mi][lane][2];
      float v3 = sh_red[0][mi][lane][3] + sh_red[1][mi][lane][3] + sh_red[2][mi][lane][3] + sh_red[3][mi][lane][3];
      int gm0 = m0 + mi * 16 + gq;
      int gm1 = gm0 + 8;

      auto write_val = [&](int gm, int c, float raw_v) {{
        if (gm >= m_eff || c >= O) return;
        float sv = raw_v * INV_HC;
        if (c < LR) {{
          mix_mid[(unsigned long long)gm * LR + c] = sv / (1.0f + expf(-sv));
        }} else if (HAS_INJ && c < LR + HC) {{
          {inj_store}
        }}
      }};
      write_val(gm0, col, v0);
      write_val(gm0, col + 1, v1);
      write_val(gm1, col, v2);
      write_val(gm1, col + 1, v3);
    }}
  }}
}}
"""


_BF16X_HC_UP_MIX_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ mix_mid,
    const {xn_ct}* __restrict__ xn{pb_param}) {{
  constexpr int M = {M};
  constexpr int D = {D};
  constexpr int HC = {HC};
  constexpr int O = D * HC;
  constexpr int I = {LR};
  constexpr int N8 = O / 8;
  constexpr int KT = I / 32;
  constexpr int WARPS = {warps};
  constexpr int THREADS = {threads};
  constexpr int MT = {MT};
  constexpr int NT = {NT};
  constexpr int TC = {TC};
  constexpr int CHUNKS = KT / TC;
  constexpr int N_BUFS = (CHUNKS == 1) ? 1 : 2;
  constexpr int ROWS = {ROWS};
  constexpr int K_CHUNK = TC * 32;
  constexpr int SH_STRIDE = K_CHUNK + 8;
  constexpr float INV_HC = 1.0f / float(HC);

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
  int nb0 = (blockIdx.x * WARPS + warp) * NT;

  __shared__ __align__(16) __nv_bfloat16 sh_x[N_BUFS][ROWS][SH_STRIDE];

  unsigned long long tile0[NT];
  #pragma unroll
  for (int j = 0; j < NT; ++j) {{
    int n_clamped = nb0 + j;
    if (n_clamped >= N8) n_clamped = N8 - 1;
    tile0[j] = (unsigned long long)n_clamped * (unsigned long long)KT;
  }}

  auto heads = [&](int c) -> unsigned int {{
    if (lane >= NT * TC || c >= CHUNKS) return 0u;
    int j = lane / TC;
    int t = lane % TC;
    return hdr_buf[tile0[j] + (unsigned long long)(c * TC + t)];
  }};

  auto load_tiles = [&](uint4 (&v)[NT][TC], unsigned int hh, int c) {{
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      #pragma unroll
      for (int t = 0; t < TC; ++t) {{
        unsigned int h = __shfl_sync(0xffffffffu, hh, j * TC + t);
        unsigned long long ti = tile0[j] + (unsigned long long)(c * TC + t);
        unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
        v[j][t] = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
      }}
    }}
  }};

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * K_CHUNK;
    int x_loads_per_row = K_CHUNK / 4;
    int x_loads = active_rows * x_loads_per_row;
    for (int q = tid; q < x_loads; q += THREADS) {{
      int r = q / x_loads_per_row;
      int kc = (q - r * x_loads_per_row) * 4;
      float4 xv = *reinterpret_cast<const float4*>(mix_mid + (unsigned long long)(m0 + r) * I + k_base + kc);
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

  uint4 cur[NT][TC];
  uint4 nxt[NT][TC];
  unsigned int hc = heads(0);
  unsigned int hn = (CHUNKS > 1) ? heads(1) : 0u;
  load_tiles(cur, hc, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = (N_BUFS == 1) ? 0 : (c & 1);
    if constexpr (CHUNKS > 1) {{
      if (c + 1 < CHUNKS) {{
        load_tiles(nxt, hn, c + 1);
        stage_x(cur_buf ^ 1, c + 1);
      }}
    }}
    unsigned int hcur = hc;
    #pragma unroll
    for (int t = 0; t < TC; ++t) {{
      uint4 bw[NT];
      #pragma unroll
      for (int j = 0; j < NT; ++j) {{
        unsigned int h = __shfl_sync(0xffffffffu, hcur, j * TC + t);
        uint4 v = cur[j][t];
        bw[j] = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
      }}
      #pragma unroll
      for (int s = 0; s < 2; ++s) {{
        int k_sub = t * 32 + s * 16;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {{
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq][k_sub]);
          unsigned int a0 = sx0[lt], a2 = sx0[4 + lt];
          unsigned int a1 = 0u, a3 = 0u;
          if constexpr (ROWS > 8) {{
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq + 8][k_sub]);
            a1 = sx1[lt]; a3 = sx1[4 + lt];
          }}
          #pragma unroll
          for (int j = 0; j < NT; ++j) {{
            unsigned int b0 = (s == 0) ? bw[j].x : bw[j].z;
            unsigned int b1 = (s == 0) ? bw[j].y : bw[j].w;
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if constexpr (CHUNKS > 1) {{
      if (c + 1 < CHUNKS) {{
        #pragma unroll
        for (int j = 0; j < NT; ++j)
          #pragma unroll
          for (int t = 0; t < TC; ++t) cur[j][t] = nxt[j][t];
        hc = hn;
        hn = heads(c + 2);
        __syncthreads();
      }}
    }}
  }}

  int s0 = (lt & 1) * 2;
  int s1 = s0 + 1;
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    int gm0 = m0 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      int d = (nb0 + j) * 2 + (lt >> 1);
      bool valid_d = (d < D);
      float p0 = 0.0f;
      if (gm0 < m_eff && valid_d) {{
        float mw0 = 1.0f / (1.0f + expf(-acc[mi][j][0]));
        float mw1 = 1.0f / (1.0f + expf(-acc[mi][j][1]));
        unsigned long long xb = (unsigned long long)gm0 * O + d;
        p0 = mw0 * ({xn_read_s0}) + mw1 * ({xn_read_s1});
      }}
      p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
      if (gm0 < m_eff && valid_d && (lt & 1) == 0) {{
        out[(unsigned long long)gm0 * D + d] = p0 * INV_HC;
      }}

      if constexpr (ROWS > 8) {{
        float p1 = 0.0f;
        if (gm1 < m_eff && valid_d) {{
          float mw2 = 1.0f / (1.0f + expf(-acc[mi][j][2]));
          float mw3 = 1.0f / (1.0f + expf(-acc[mi][j][3]));
          unsigned long long xb = (unsigned long long)gm1 * O + d;
          p1 = mw2 * ({xn_read_s0}) + mw3 * ({xn_read_s1});
        }}
        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
        if (gm1 < m_eff && valid_d && (lt & 1) == 0) {{
          out[(unsigned long long)gm1 * D + d] = p1 * INV_HC;
        }}
      }}
    }}
  }}
}}
"""


_BF16X_HC_DOWN_INJ_M1_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ mix_mid,
    {inj_param}
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int LR = {LR};
  constexpr int HC = {HC};
  constexpr int I = {I};
  constexpr int HAS_INJ = {has_inj};
  constexpr int KT = {KT};
  constexpr int WARPS = {warps};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int SM_ROWS = (M < 16) ? M : 16;
  constexpr float INV_HC = 1.0f / float(HC);

  int n8 = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  unsigned long long tile_base = (unsigned long long)n8 * (unsigned long long)KT;

  auto load_t = [&](int kt, uint4 &v, unsigned int &h) {{
    unsigned long long ti = tile_base + (unsigned long long)kt;
    h = hdr_buf[ti];
    unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
    v = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
  }};

  float acc[MT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
  uint4 cur_v, nxt_v;
  unsigned int cur_h = 0u, nxt_h = 0u;
  if (warp < KT) load_t(warp, cur_v, cur_h);

  for (int kt = warp; kt < KT; kt += WARPS) {{
    int nxt_kt = kt + WARPS;
    if (nxt_kt < KT) load_t(nxt_kt, nxt_v, nxt_h);
    uint4 bw = ((int)cur_h < 0) ? cur_v : bf16x_dec(cur_v.x, cur_v.y, cur_v.z, cur_h);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {{
      unsigned int b0 = (s == 0) ? bw.x : bw.z;
      unsigned int b1 = (s == 0) ? bw.y : bw.w;
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        int r0 = mt * 16 + gq;
        int r1 = r0 + 8;
        if (M > mt * 16 && r0 < M) {{
          unsigned long long kb = (unsigned long long)r0 * I + kt * 32 + s * 16;
          float2 x0 = *reinterpret_cast<const float2*>(x + kb + lt * 2);
          float2 x2 = *reinterpret_cast<const float2*>(x + kb + 8 + lt * 2);
          __nv_bfloat162 bf0 = __floats2bfloat162_rn(x0.x, x0.y);
          __nv_bfloat162 bf2 = __floats2bfloat162_rn(x2.x, x2.y);
          a0 = *reinterpret_cast<unsigned int*>(&bf0);
          a2 = *reinterpret_cast<unsigned int*>(&bf2);
        }}
        if (M > mt * 16 + 8 && r1 < M) {{
          unsigned long long kb1 = (unsigned long long)r1 * I + kt * 32 + s * 16;
          float2 x1 = *reinterpret_cast<const float2*>(x + kb1 + lt * 2);
          float2 x3 = *reinterpret_cast<const float2*>(x + kb1 + 8 + lt * 2);
          __nv_bfloat162 bf1 = __floats2bfloat162_rn(x1.x, x1.y);
          __nv_bfloat162 bf3 = __floats2bfloat162_rn(x3.x, x3.y);
          a1 = *reinterpret_cast<unsigned int*>(&bf1);
          a3 = *reinterpret_cast<unsigned int*>(&bf3);
        }}
        tc_mma_m16n8k16(acc[mt], a0, a1, a2, a3, b0, b1);
      }}
    }}
    cur_v = nxt_v;
    cur_h = nxt_h;
  }}

  __shared__ float sh_red[WARPS][SM_ROWS][8];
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
      int m = mt * 16 + m_loc;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) s += sh_red[w][m_loc][col_in];
      int c = n8 * 8 + col_in;
      if (c < O) {{
        float sv = s * INV_HC;
        if (c < LR) {{
          mix_mid[(unsigned long long)m * LR + c] = sv / (1.0f + expf(-sv));
        }} else if (HAS_INJ && c < LR + HC) {{
          {inj_store}
        }}
      }}
    }}
    if (mt + 1 < MT) __syncthreads();
  }}
}}
"""


_BF16X_HC_DOWN_INJ_KS_S1_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ part,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr int N8 = {N8};
  constexpr int NT = {NT};
  constexpr int SK = {SK};
  constexpr int KT_SL = KT / SK;
  constexpr int WARPS = {warps};
  constexpr int MT = (M > 16) ? 2 : 1;
  constexpr int SM_ROWS = (M < 16) ? M : 16;

  int n8_base = blockIdx.x * NT;
  int sk = blockIdx.y;
  int kt0 = sk * KT_SL;
  int kt1 = kt0 + KT_SL;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  auto load_t = [&](int n8, int kt, uint4 &v, unsigned int &h) {{
    if (n8 < N8 && kt < kt1) {{
      unsigned long long ti = (unsigned long long)n8 * (unsigned long long)KT + (unsigned long long)kt;
      h = hdr_buf[ti];
      unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
      v = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
    }} else {{
      h = 0x80000000u;
      v = make_uint4(0u, 0u, 0u, 0u);
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt)
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni)
      acc[mt][ni][0] = acc[mt][ni][1] = acc[mt][ni][2] = acc[mt][ni][3] = 0.0f;

  uint4 cur_v[NT], nxt_v[NT];
  unsigned int cur_h[NT], nxt_h[NT];
  if (warp < KT_SL) {{
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) load_t(n8_base + ni, kt0 + warp, cur_v[ni], cur_h[ni]);
  }}
  for (int kt = kt0 + warp; kt < kt1; kt += WARPS) {{
    int nxt_kt = kt + WARPS;
    if (nxt_kt < kt1) {{
      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) load_t(n8_base + ni, nxt_kt, nxt_v[ni], nxt_h[ni]);
    }}
    uint4 bw[NT];
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      bw[ni] = ((int)cur_h[ni] < 0) ? cur_v[ni] : bf16x_dec(cur_v[ni].x, cur_v[ni].y, cur_v[ni].z, cur_h[ni]);
    }}
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {{
      int r0 = mt * 16 + gq;
      int r1 = r0 + 8;
      unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u, a2_0 = 0u, a2_1 = 0u, a3_0 = 0u, a3_1 = 0u;
      if (M > mt * 16 && r0 < M) {{
        unsigned long long kb = (unsigned long long)r0 * I + kt * 32;
        {x_load_r0}
      }}
      if (M > mt * 16 + 8 && r1 < M) {{
        unsigned long long kb = (unsigned long long)r1 * I + kt * 32;
        {x_load_r1}
      }}
      #pragma unroll
      for (int ni = 0; ni < NT; ++ni) {{
        tc_mma_m16n8k16(acc[mt][ni], a0_0, a1_0, a2_0, a3_0, bw[ni].x, bw[ni].y);
        tc_mma_m16n8k16(acc[mt][ni], a0_1, a1_1, a2_1, a3_1, bw[ni].z, bw[ni].w);
      }}
    }}
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{ cur_v[ni] = nxt_v[ni]; cur_h[ni] = nxt_h[ni]; }}
  }}

  __shared__ float sh_red[WARPS][SM_ROWS][NT * 8];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {{
    int rows_mt = M - mt * 16;
    if (rows_mt > 16) rows_mt = 16;
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {{
      int c_off = ni * 8 + 2 * lt;
      if (gq < rows_mt) {{
        sh_red[warp][gq][c_off] = acc[mt][ni][0];
        sh_red[warp][gq][c_off + 1] = acc[mt][ni][1];
      }}
      if (M > mt * 16 + 8 && gq + 8 < rows_mt) {{
        sh_red[warp][gq + 8][c_off] = acc[mt][ni][2];
        sh_red[warp][gq + 8][c_off + 1] = acc[mt][ni][3];
      }}
    }}
    __syncthreads();
    int tot_c = rows_mt * NT * 8;
    for (int q = tid; q < tot_c; q += {threads}) {{
      int m_loc = q / (NT * 8);
      int col_in = q - m_loc * (NT * 8);
      int m = mt * 16 + m_loc;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) s += sh_red[w][m_loc][col_in];
      int c = n8_base * 8 + col_in;
      if (c < O) part[((unsigned long long)sk * M + m) * O + c] = s;
    }}
    if (mt + 1 < MT) __syncthreads();
  }}
}}
"""


_BF16X_HC_DOWN_INJ_KS_S2_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ mix_mid,
    {inj_param}
    const float* __restrict__ part) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int LR = {LR};
  constexpr int HC = {HC};
  constexpr int HAS_INJ = {has_inj};
  constexpr int SK = {SK};
  constexpr float INV_HC = 1.0f / float(HC);

  int tid = threadIdx.x;
  int m = blockIdx.x;
  for (int c = tid; c < O; c += 256) {{
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < SK; ++k) s += part[((unsigned long long)k * M + m) * O + c];
    float sv = s * INV_HC;
    if (c < LR) {{
      mix_mid[(unsigned long long)m * LR + c] = sv / (1.0f + expf(-sv));
    }} else if (HAS_INJ && c < LR + HC) {{
      {inj_store}
    }}
  }}
}}
"""


_BF16X_HC_DOWN_INJ_PF_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ mix_mid,
    {inj_param}
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int LR = {LR};
  constexpr int HC = {HC};
  constexpr int HAS_INJ = {has_inj};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr int N8 = (O + 7) / 8;
  constexpr int WM = {WM};
  constexpr int WN = {WN};
  constexpr int MT = {MT};
  constexpr int NT = {NT};
  constexpr int ROWS = WM * MT * 16;
  constexpr int N8_CTA = WN * NT;
  constexpr int CHUNKS = KT / 2;
  constexpr int THREADS = WM * WN * 32;
  constexpr float INV_HC = 1.0f / float(HC);

  int n8_block = blockIdx.x * N8_CTA;
  int m0 = blockIdx.y * ROWS;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > ROWS) active_rows = ROWS;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp / WN;
  int wn = warp - wm * WN;
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = n8_block + wn * NT;

  unsigned long long tile0[NT];
  bool valid_n[NT];
  #pragma unroll
  for (int j = 0; j < NT; ++j) {{
    int n8 = nb0 + j;
    valid_n[j] = (n8 < N8);
    tile0[j] = valid_n[j] ? ((unsigned long long)n8 * (unsigned long long)KT) : 0ULL;
  }}

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][72];

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * 64;
    {stage_x_body}
  }};

  auto load_headers = [&](int c) -> unsigned int {{
    if (lane >= NT * 2 || c >= CHUNKS) return 0u;
    int j = lane >> 1;
    int t = lane & 1;
    return valid_n[j] ? hdr_buf[tile0[j] + (unsigned long long)(c * 2 + t)] : 0u;
  }};

  auto load_tiles = [&](uint4 (&v)[NT][2], unsigned int hh, int c) {{
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      if (valid_n[j]) {{
        #pragma unroll
        for (int t = 0; t < 2; ++t) {{
          unsigned int h = __shfl_sync(0xffffffffu, hh, j * 2 + t);
          unsigned long long ti = tile0[j] + (unsigned long long)(c * 2 + t);
          unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
          v[j][t] = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
        }}
      }}
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    #pragma unroll
    for (int j = 0; j < NT; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 cur[NT][2], nxt[NT][2];
  unsigned int hc = load_headers(0);
  unsigned int hn = load_headers(1);
  load_tiles(cur, hc, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) {{
      load_tiles(nxt, hn, c + 1);
      stage_x(cur_buf ^ 1, c + 1);
    }}
    unsigned int hcur = hc;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {{
      #pragma unroll
      for (int j = 0; j < NT; ++j) {{
        if (!valid_n[j]) continue;
        unsigned int h = __shfl_sync(0xffffffffu, hcur, j * 2 + t);
        uint4 v = cur[j][t];
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z;
          unsigned int b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < MT; ++mi) {{
            int r = (wm * MT + mi) * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k_sub]);
            unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) {{
      #pragma unroll
      for (int j = 0; j < NT; ++j) {{ cur[j][0] = nxt[j][0]; cur[j][1] = nxt[j][1]; }}
      hc = hn;
      hn = load_headers(c + 2);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    int gm0 = m0 + (wm * MT + mi) * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {{
      if (!valid_n[j]) continue;
      int c0 = (nb0 + j) * 8 + 2 * lt;
      int c1 = c0 + 1;
      if (gm0 < m_eff) {{
        if (c0 < O) {{
          float sv = acc[mi][j][0] * INV_HC;
          if (c0 < LR) mix_mid[(unsigned long long)gm0 * LR + c0] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c0 < LR + HC) {{ {inj_store_00} }}
        }}
        if (c1 < O) {{
          float sv = acc[mi][j][1] * INV_HC;
          if (c1 < LR) mix_mid[(unsigned long long)gm0 * LR + c1] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c1 < LR + HC) {{ {inj_store_01} }}
        }}
      }}
      if (gm1 < m_eff) {{
        if (c0 < O) {{
          float sv = acc[mi][j][2] * INV_HC;
          if (c0 < LR) mix_mid[(unsigned long long)gm1 * LR + c0] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c0 < LR + HC) {{ {inj_store_10} }}
        }}
        if (c1 < O) {{
          float sv = acc[mi][j][3] * INV_HC;
          if (c1 < LR) mix_mid[(unsigned long long)gm1 * LR + c1] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c1 < LR + HC) {{ {inj_store_11} }}
        }}
      }}
    }}
  }}
}}
"""


_BF16X_HC_UP_MIX_64x64_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ mix_mid,
    const {xn_ct}* __restrict__ xn{pb_param}) {{
  constexpr int M = {M};
  constexpr int D = {D};
  constexpr int HC = {HC};
  constexpr int O = D * HC;
  constexpr int I = {LR};
  constexpr int KT = I / 32;
  constexpr int N8 = O / 8;
  constexpr int GN_TILES = (N8 + 7) / 8;
  constexpr int GM_TILES = (M + 63) / 64;
  constexpr int SWZ_N = 8;
  constexpr int CHUNKS = KT / 2;
  constexpr float INV_HC = 1.0f / float(HC);

  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n8_block = (grp * SWZ_N + (rem % grp_n)) * 8;
  int m0 = (rem / grp_n) * 64;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > 64) active_rows = 64;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (32 rows/warp = MT=2)
  int wn = warp & 3;   // 0..3 (16 cols = NT=2 n8 tiles/warp)
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = n8_block + wn * 2;

  unsigned long long tile0[2];
  bool valid_n[2];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {{
    int n8 = nb0 + j;
    valid_n[j] = (n8 < N8);
    tile0[j] = valid_n[j] ? ((unsigned long long)n8 * (unsigned long long)KT) : 0ULL;
  }}

  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][64][72];
    float sh_mw[32][16][4];
  }} smem;

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * 64;
    int total = active_rows * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int kc = (q & 15) * 4;
      float4 xv = *reinterpret_cast<const float4*>(mix_mid + (unsigned long long)(m0 + r) * I + k_base + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&smem.sh_x[buf][r][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  auto load_headers = [&](int c) -> unsigned int {{
    if (lane >= 4 || c >= CHUNKS) return 0u;
    int j = lane >> 1;
    int t = lane & 1;
    return valid_n[j] ? hdr_buf[tile0[j] + (unsigned long long)(c * 2 + t)] : 0u;
  }};

  auto load_tiles = [&](uint4 (&v)[2][2], unsigned int hh, int c) {{
    #pragma unroll
    for (int j = 0; j < 2; ++j) {{
      if (valid_n[j]) {{
        #pragma unroll
        for (int t = 0; t < 2; ++t) {{
          unsigned int h = __shfl_sync(0xffffffffu, hh, j * 2 + t);
          unsigned long long ti = tile0[j] + (unsigned long long)(c * 2 + t);
          unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
          v[j][t] = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
        }}
      }}
    }}
  }};

  float acc[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 cur[2][2], nxt[2][2];
  unsigned int hc = load_headers(0);
  unsigned int hn = load_headers(1);
  load_tiles(cur, hc, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) {{
      load_tiles(nxt, hn, c + 1);
      stage_x(cur_buf ^ 1, c + 1);
    }}
    unsigned int hcur = hc;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {{
      #pragma unroll
      for (int j = 0; j < 2; ++j) {{
        if (!valid_n[j]) continue;
        unsigned int h = __shfl_sync(0xffffffffu, hcur, j * 2 + t);
        uint4 v = cur[j][t];
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z;
          unsigned int b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {{
            int r = wm * 32 + mi * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k_sub]);
            unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) {{
      #pragma unroll
      for (int j = 0; j < 2; ++j) {{ cur[j][0] = nxt[j][0]; cur[j][1] = nxt[j][1]; }}
      hc = hn;
      hn = load_headers(c + 2);
      __syncthreads();
    }}
  }}

  int s0 = (lt & 1) * 2;
  int s1 = s0 + 1;
  int d_block = n8_block * 2;
  int ld_col = lane & 15;
  int half_r = lane >> 4;
  int d_coal = d_block + ld_col;
  bool valid_dc = (d_coal < D);

  #pragma unroll
  for (int slab = 0; slab < 2; ++slab) {{
    __syncthreads();
    if (wm == slab) {{
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {{
        int lr0 = mi * 16 + gq;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {{
          if (!valid_n[j]) continue;
          int ld = wn * 4 + j * 2 + (lt >> 1);
          smem.sh_mw[lr0][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][0]));
          smem.sh_mw[lr0][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][1]));
          smem.sh_mw[lr1][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][2]));
          smem.sh_mw[lr1][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][3]));
        }}
      }}
    }}
    __syncthreads();
    if (valid_dc) {{
      for (int r0 = warp * 2 + half_r; r0 < 32; r0 += 16) {{
        int gm = m0 + slab * 32 + r0;
        if (gm < m_eff) {{
          unsigned long long xb = (unsigned long long)gm * O + d_coal;
          float sum = smem.sh_mw[r0][ld_col][0] * {xn_load_0}
                    + smem.sh_mw[r0][ld_col][1] * {xn_load_1}
                    + smem.sh_mw[r0][ld_col][2] * {xn_load_2}
                    + smem.sh_mw[r0][ld_col][3] * {xn_load_3};
          out[(unsigned long long)gm * D + d_coal] = sum * INV_HC;
        }}
      }}
    }}
  }}
}}
"""


_BF16X_HC_UP_MIX_32x128_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ mix_mid,
    const {xn_ct}* __restrict__ xn{pb_param}) {{
  constexpr int M = {M};
  constexpr int D = {D};
  constexpr int HC = {HC};
  constexpr int O = D * HC;
  constexpr int I = {LR};
  constexpr int KT = I / 32;
  constexpr int N8 = O / 8;
  constexpr int GN_TILES = (N8 + 15) / 16;
  constexpr int GM_TILES = (M + 31) / 32;
  constexpr int SWZ_N = 8;
  constexpr int CHUNKS = KT / 2;
  constexpr float INV_HC = 1.0f / float(HC);

  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n8_block = (grp * SWZ_N + (rem % grp_n)) * 16;
  int m0 = (rem / grp_n) * 32;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > 32) active_rows = 32;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = n8_block + warp * 2;

  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][32][72];
    float sh_mw[32][33][4];
  }} smem;

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * 64;
    int total = active_rows * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int kc = (q & 15) * 4;
      float4 xv = *reinterpret_cast<const float4*>(mix_mid + (unsigned long long)(m0 + r) * I + k_base + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&smem.sh_x[buf][r][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  float acc[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) stage_x(cur_buf ^ 1, c + 1);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {{
      int n8 = nb0 + j;
      if (n8 >= N8) continue;
      unsigned long long tbase = (unsigned long long)n8 * KT + (unsigned long long)(c * 2);
      #pragma unroll
      for (int t = 0; t < 2; ++t) {{
        unsigned long long ti = tbase + t;
        unsigned int h = hdr_buf[ti];
        unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
        uint4 v = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z;
          unsigned int b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {{
            int r = mi * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k_sub]);
            unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) __syncthreads();
  }}

  __syncthreads();
  int s0 = (lt & 1) * 2;
  int s1 = s0 + 1;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {{
    int lr0 = mi * 16 + gq;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {{
      if (nb0 + j < N8) {{
        int ld = warp * 4 + j * 2 + (lt >> 1);
        smem.sh_mw[lr0][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][0]));
        smem.sh_mw[lr0][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][1]));
        smem.sh_mw[lr1][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][2]));
        smem.sh_mw[lr1][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][3]));
      }}
    }}
  }}
  __syncthreads();

  int d_coal = n8_block * 2 + lane;
  if (d_coal < D) {{
    for (int r0 = warp; r0 < active_rows; r0 += 8) {{
      int gm = m0 + r0;
      unsigned long long xb = (unsigned long long)gm * O + d_coal;
      float x0 = {xn_load_0};
      float x1 = {xn_load_1};
      float x2 = {xn_load_2};
      float x3 = {xn_load_3};
      float sum = smem.sh_mw[r0][lane][0] * x0
                + smem.sh_mw[r0][lane][1] * x1
                + smem.sh_mw[r0][lane][2] * x2
                + smem.sh_mw[r0][lane][3] * x3;
      out[(unsigned long long)gm * D + d_coal] = sum * INV_HC;
    }}
  }}
}}
"""


_BF16X_HC_DOWN_INJ_PF_NT2_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ mix_mid,
    {inj_param}
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int LR = {LR};
  constexpr int HC = {HC};
  constexpr int HAS_INJ = {has_inj};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr int N8 = (O + 7) / 8;
  constexpr int WM = {WM};
  constexpr int WN = {WN};
  constexpr int MT = {MT};
  constexpr int ROWS = WM * MT * 16;
  constexpr int N8_CTA = WN * 2;
  constexpr int CHUNKS = KT / 2;
  constexpr int THREADS = WM * WN * 32;
  constexpr float INV_HC = 1.0f / float(HC);

  int n8_block = blockIdx.x * N8_CTA;
  int m0 = blockIdx.y * ROWS;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > ROWS) active_rows = ROWS;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp / WN;
  int wn = warp - wm * WN;
  int gq = lane >> 2;
  int lt = lane & 3;
  int n8_0 = n8_block + wn * 2;
  int n8_1 = n8_0 + 1;
  bool v0 = (n8_0 < N8), v1 = (n8_1 < N8);
  unsigned long long t0_0 = v0 ? ((unsigned long long)n8_0 * (unsigned long long)KT) : 0ULL;
  unsigned long long t0_1 = v1 ? ((unsigned long long)n8_1 * (unsigned long long)KT) : 0ULL;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][72];

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * 64;
    {stage_x_body}
  }};

  auto load_hdr = [&](int c) -> unsigned int {{
    if (lane >= 4 || c >= CHUNKS) return 0u;
    int j = lane >> 1;
    int t = lane & 1;
    bool vj = (j == 0) ? v0 : v1;
    unsigned long long tb = (j == 0) ? t0_0 : t0_1;
    return vj ? hdr_buf[tb + (unsigned long long)(c * 2 + t)] : 0u;
  }};

  float acc[MT][2][4];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    #pragma unroll
    for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  unsigned int hc = load_hdr(0);
  unsigned int hn = load_hdr(1);
  uint4 c00 = make_uint4(0, 0, 0, 0), c01 = make_uint4(0, 0, 0, 0);
  uint4 c10 = make_uint4(0, 0, 0, 0), c11 = make_uint4(0, 0, 0, 0);
  if (v0) {{
    unsigned int h0 = __shfl_sync(0xffffffffu, hc, 0);
    unsigned int h1 = __shfl_sync(0xffffffffu, hc, 1);
    c00 = bf16x_ldg(h0, raw_buf + (unsigned long long)(h0 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + t0_0 * 32ULL + lane, exp_buf + t0_0 * 32ULL + lane);
    c01 = bf16x_ldg(h1, raw_buf + (unsigned long long)(h1 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_0 + 1ULL) * 32ULL + lane, exp_buf + (t0_0 + 1ULL) * 32ULL + lane);
  }}
  if (v1) {{
    unsigned int h0 = __shfl_sync(0xffffffffu, hc, 2);
    unsigned int h1 = __shfl_sync(0xffffffffu, hc, 3);
    c10 = bf16x_ldg(h0, raw_buf + (unsigned long long)(h0 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + t0_1 * 32ULL + lane, exp_buf + t0_1 * 32ULL + lane);
    c11 = bf16x_ldg(h1, raw_buf + (unsigned long long)(h1 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_1 + 1ULL) * 32ULL + lane, exp_buf + (t0_1 + 1ULL) * 32ULL + lane);
  }}
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = c & 1;
    uint4 n00, n01, n10, n11;
    if (c + 1 < CHUNKS) {{
      unsigned long long off = (unsigned long long)((c + 1) * 2);
      if (v0) {{
        unsigned int h0 = __shfl_sync(0xffffffffu, hn, 0);
        unsigned int h1 = __shfl_sync(0xffffffffu, hn, 1);
        n00 = bf16x_ldg(h0, raw_buf + (unsigned long long)(h0 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_0 + off) * 32ULL + lane, exp_buf + (t0_0 + off) * 32ULL + lane);
        n01 = bf16x_ldg(h1, raw_buf + (unsigned long long)(h1 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_0 + off + 1ULL) * 32ULL + lane, exp_buf + (t0_0 + off + 1ULL) * 32ULL + lane);
      }}
      if (v1) {{
        unsigned int h0 = __shfl_sync(0xffffffffu, hn, 2);
        unsigned int h1 = __shfl_sync(0xffffffffu, hn, 3);
        n10 = bf16x_ldg(h0, raw_buf + (unsigned long long)(h0 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_1 + off) * 32ULL + lane, exp_buf + (t0_1 + off) * 32ULL + lane);
        n11 = bf16x_ldg(h1, raw_buf + (unsigned long long)(h1 & 0x7FFFFFFFu) * 32ULL + lane, sm_buf + (t0_1 + off + 1ULL) * 32ULL + lane, exp_buf + (t0_1 + off + 1ULL) * 32ULL + lane);
      }}
      stage_x(cur_buf ^ 1, c + 1);
    }}
    #pragma unroll
    for (int t = 0; t < 2; ++t) {{
      if (v0) {{
        unsigned int h = __shfl_sync(0xffffffffu, hc, t);
        uint4 v = (t == 0) ? c00 : c01;
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z, b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < MT; ++mi) {{
            int r = (wm * MT + mi) * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k_sub]);
            tc_mma_m16n8k16(acc[mi][0], sx0[lt], sx1[lt], sx0[4 + lt], sx1[4 + lt], b0, b1);
          }}
        }}
      }}
      if (v1) {{
        unsigned int h = __shfl_sync(0xffffffffu, hc, 2 + t);
        uint4 v = (t == 0) ? c10 : c11;
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z, b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < MT; ++mi) {{
            int r = (wm * MT + mi) * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][r + 8][k_sub]);
            tc_mma_m16n8k16(acc[mi][1], sx0[lt], sx1[lt], sx0[4 + lt], sx1[4 + lt], b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) {{
      c00 = n00; c01 = n01; c10 = n10; c11 = n11;
      hc = hn;
      hn = load_hdr(c + 2);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {{
    int gm0 = m0 + (wm * MT + mi) * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {{
      if (!((j == 0) ? v0 : v1)) continue;
      int c0 = (n8_0 + j) * 8 + 2 * lt;
      int c1 = c0 + 1;
      if (gm0 < m_eff) {{
        if (c0 < O) {{
          float sv = acc[mi][j][0] * INV_HC;
          if (c0 < LR) mix_mid[(unsigned long long)gm0 * LR + c0] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c0 < LR + HC) {{ {inj_store_00} }}
        }}
        if (c1 < O) {{
          float sv = acc[mi][j][1] * INV_HC;
          if (c1 < LR) mix_mid[(unsigned long long)gm0 * LR + c1] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c1 < LR + HC) {{ {inj_store_01} }}
        }}
      }}
      if (gm1 < m_eff) {{
        if (c0 < O) {{
          float sv = acc[mi][j][2] * INV_HC;
          if (c0 < LR) mix_mid[(unsigned long long)gm1 * LR + c0] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c0 < LR + HC) {{ {inj_store_10} }}
        }}
        if (c1 < O) {{
          float sv = acc[mi][j][3] * INV_HC;
          if (c1 < LR) mix_mid[(unsigned long long)gm1 * LR + c1] = sv / (1.0f + expf(-sv));
          else if (HAS_INJ && c1 < LR + HC) {{ {inj_store_11} }}
        }}
      }}
    }}
  }}
}}
"""


_BF16X_HC_UP_MIX_64x128_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const float* __restrict__ mix_mid,
    const {xn_ct}* __restrict__ xn{pb_param}) {{
  constexpr int M = {M};
  constexpr int D = {D};
  constexpr int HC = {HC};
  constexpr int O = D * HC;
  constexpr int I = {LR};
  constexpr int KT = I / 32;
  constexpr int N8 = O / 8;
  constexpr int GN_TILES = (N8 + 15) / 16;
  constexpr int GM_TILES = (M + 63) / 64;
  constexpr int SWZ_N = 8;
  constexpr int CHUNKS = KT / 2;
  constexpr float INV_HC = 1.0f / float(HC);

  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n8_block = (grp * SWZ_N + (rem % grp_n)) * 16;
  int m0 = (rem / grp_n) * 64;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > 64) active_rows = 64;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = n8_block + warp * 2;

  __shared__ __align__(16) union {{
    __nv_bfloat16 sh_x[2][64][72];
    float sh_mw[32][33][4];
  }} smem;

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * 64;
    int total = active_rows * 16;
    for (int q = tid; q < total; q += 256) {{
      int r = q >> 4;
      int kc = (q & 15) * 4;
      float4 xv = *reinterpret_cast<const float4*>(mix_mid + (unsigned long long)(m0 + r) * I + k_base + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&smem.sh_x[buf][r][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
  }};

  float acc[4][2][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  stage_x(0, 0);
  __syncthreads();

  #pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) stage_x(cur_buf ^ 1, c + 1);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {{
      int n8 = nb0 + j;
      if (n8 >= N8) continue;
      unsigned long long tbase = (unsigned long long)n8 * KT + (unsigned long long)(c * 2);
      #pragma unroll
      for (int t = 0; t < 2; ++t) {{
        unsigned long long ti = tbase + t;
        unsigned int h = hdr_buf[ti];
        unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
        uint4 v = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
        uint4 bw = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
          int k_sub = t * 32 + s * 16;
          unsigned int b0 = (s == 0) ? bw.x : bw.z;
          unsigned int b1 = (s == 0) ? bw.y : bw.w;
          #pragma unroll
          for (int mi = 0; mi < 4; ++mi) {{
            int r = mi * 16 + gq;
            const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r][k_sub]);
            const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&smem.sh_x[cur_buf][r + 8][k_sub]);
            unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) __syncthreads();
  }}

  int s0 = (lt & 1) * 2;
  int s1 = s0 + 1;
  int d_coal = n8_block * 2 + lane;
  #pragma unroll
  for (int slab = 0; slab < 2; ++slab) {{
    int slab_base = slab * 32;
    int slab_rows = active_rows - slab_base;
    if (slab_rows > 32) slab_rows = 32;
    if (slab_rows > 0) {{
      __syncthreads();
      #pragma unroll
      for (int lmi = 0; lmi < 2; ++lmi) {{
        int mi = slab * 2 + lmi;
        int lr0 = lmi * 16 + gq;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {{
          if (nb0 + j < N8) {{
            int ld = warp * 4 + j * 2 + (lt >> 1);
            smem.sh_mw[lr0][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][0]));
            smem.sh_mw[lr0][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][1]));
            smem.sh_mw[lr1][ld][s0] = 1.0f / (1.0f + expf(-acc[mi][j][2]));
            smem.sh_mw[lr1][ld][s1] = 1.0f / (1.0f + expf(-acc[mi][j][3]));
          }}
        }}
      }}
      __syncthreads();
      if (d_coal < D) {{
        for (int r0 = warp; r0 < slab_rows; r0 += 8) {{
          int gm = m0 + slab_base + r0;
          unsigned long long xb = (unsigned long long)gm * O + d_coal;
          float x0 = {xn_load_0};
          float x1 = {xn_load_1};
          float x2 = {xn_load_2};
          float x3 = {xn_load_3};
          float sum = smem.sh_mw[r0][lane][0] * x0
                    + smem.sh_mw[r0][lane][1] * x1
                    + smem.sh_mw[r0][lane][2] * x2
                    + smem.sh_mw[r0][lane][3] * x3;
          out[(unsigned long long)gm * D + d_coal] = sum * INV_HC;
        }}
      }}
    }}
  }}
}}
"""


def build_bf16x_hc_down_inj_src(M: int, LR: int, HC: int, I: int, has_inject: bool, has_pb: bool,
                                x_is_bf16: bool = False) -> tuple[str, str, int, int, int]:
  O = LR + (HC if has_inject else 0)
  KT = I // 32
  N8 = ceildiv(O, 8)
  if M <= 32 and not has_pb and not x_is_bf16:
    warps = min(32, max(4, KT))
    threads = warps * 32
    name = f"q38_bf16x_hc_di_sm{M}_{O}_{LR}_{HC}_{I}_w{warps}_{int(has_inject)}"
    inj_param = "float* __restrict__ inj_w," if has_inject else ""
    inj_store = "inj_w[(unsigned long long)m * HC + (c - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
    src = _TC_MMA_HELPER + _BF16X_HELPER + _BF16X_HC_DOWN_INJ_M1_BODY.format(
      name=name, inj_param=inj_param, inj_store=inj_store,
      M=M, O=O, LR=LR, HC=HC, I=I, has_inj=int(has_inject), KT=KT, warps=warps, threads=threads,
    )
    return name, src, 1, threads, 1

  if M >= 128 and I % 64 == 0:
    # Tile across all 48 SMs (fixes the 1blk g0=1 bottleneck; M>512 uses 32x64 NT=2 scalar-pf for half L2 xn traffic at 0B stack)
    if M > 512 and O > 64:
      WM, WN, MT, NT = 1, 4, 2, 2
      pf_body = _BF16X_HC_DOWN_INJ_PF_NT2_BODY
    elif M <= 512:
      WM, WN, MT, NT = 2, 2, 2, 1  # 64x16 tile, 128 threads, g0=ceildiv(N8,2)
      pf_body = _BF16X_HC_DOWN_INJ_PF_BODY
    else:
      WM, WN, MT, NT = 1, 4, 2, 1  # 32x32 tile, 128 threads, g0=ceildiv(N8,4)
      pf_body = _BF16X_HC_DOWN_INJ_PF_BODY
    threads = WM * WN * 32
    mt_total = WM * MT
    n8_cta = WN * NT
    name = f"q38_bf16x_hc_di_pf_{WM}x{WN}_{MT}x{NT}_{M}_{O}_{LR}_{HC}_{I}_{int(has_inject)}_{int(has_pb)}_{int(x_is_bf16)}"
    inj_param = "float* __restrict__ inj_w," if has_inject else ""
    inj_store_00 = "inj_w[(unsigned long long)gm0 * HC + (c0 - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
    inj_store_01 = "inj_w[(unsigned long long)gm0 * HC + (c1 - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
    inj_store_10 = "inj_w[(unsigned long long)gm1 * HC + (c0 - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
    inj_store_11 = "inj_w[(unsigned long long)gm1 * HC + (c1 - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
    pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
    m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
    if x_is_bf16:
      x_ct = "unsigned short"
      stage_x_body = (
        "int total = active_rows * 8;\n"
        "    for (int q = tid; q < total; q += THREADS) {\n"
        "      int r = q >> 3;\n"
        "      int k8 = q & 7;\n"
        "      *reinterpret_cast<uint4*>(&sh_x[buf][r][k8 * 8]) =\n"
        "        *reinterpret_cast<const uint4*>(x + (unsigned long long)(m0 + r) * I + k_base + k8 * 8);\n"
        "    }"
      )
    else:
      x_ct = "float"
      stage_x_body = (
        "int total = active_rows * 16;\n"
        "    for (int q = tid; q < total; q += THREADS) {\n"
        "      int r = q >> 4;\n"
        "      int kc = (q & 15) * 4;\n"
        "      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)(m0 + r) * I + k_base + kc);\n"
        "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);\n"
        "      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);\n"
        "      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);\n"
        "    }"
      )
    src = _TC_MMA_HELPER + _BF16X_HELPER + pf_body.format(
      name=name, threads=threads, inj_param=inj_param, x_ct=x_ct, pb_param=pb_param, m_eff_expr=m_eff_expr,
      stage_x_body=stage_x_body, M=M, O=O, LR=LR, HC=HC, has_inj=int(has_inject), I=I, KT=KT,
      WM=WM, WN=WN, MT=MT, NT=NT,
      inj_store_00=inj_store_00, inj_store_01=inj_store_01, inj_store_10=inj_store_10, inj_store_11=inj_store_11,
    )
    return name, src, mt_total, threads, n8_cta

  assert not x_is_bf16, "Small-batch bf16x_hc_down_inj supports float32 x only"
  MT = 1 if M <= 16 else (2 if M <= 32 else 4)
  name = f"q38_bf16x_hc_di_{M}_{O}_{LR}_{HC}_{I}_mt{MT}_{int(has_inject)}_{int(has_pb)}"
  inj_param = "float* __restrict__ inj_w," if has_inject else ""
  inj_store = "inj_w[(unsigned long long)gm * HC + (c - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = _TC_MMA_HELPER + _BF16X_HELPER + _BF16X_HC_DOWN_INJ_BODY.format(
    name=name, inj_param=inj_param, pb_param=pb_param, m_eff_expr=m_eff_expr,
    M=M, O=O, LR=LR, HC=HC, has_inj=int(has_inject), I=I, KT=KT, MT=MT, inj_store=inj_store,
  )
  return name, src, MT, 128, 1


def build_bf16x_hc_down_inj_ks_src(M: int, LR: int, HC: int, I: int, has_inject: bool,
                                   nt: int = 2, warps: int = 8, sk: int = 4,
                                   x_is_bf16: bool = False) -> tuple[str, str, str, str, int, int]:
  O = LR + (HC if has_inject else 0)
  KT = I // 32
  N8 = ceildiv(O, 8)
  assert 1 <= M <= 32 and KT % sk == 0 and nt >= 1 and warps >= 1
  threads = warps * 32
  g0 = ceildiv(N8, nt)
  bf_tag = "_bf16" if x_is_bf16 else ""
  n1 = f"q4_bf16x_hc_di_ks_s1_m{M}_{O}_{LR}_{HC}_{I}_nt{nt}_w{warps}_sk{sk}_{int(has_inject)}{bf_tag}"
  if x_is_bf16:
    x_ct = "unsigned short"
    x_load_r0 = (
      "const unsigned int* xb = reinterpret_cast<const unsigned int*>(x + kb);\n"
      "        a0_0 = xb[lt]; a2_0 = xb[4 + lt]; a0_1 = xb[8 + lt]; a2_1 = xb[12 + lt];"
    )
    x_load_r1 = (
      "const unsigned int* xb = reinterpret_cast<const unsigned int*>(x + kb);\n"
      "        a1_0 = xb[lt]; a3_0 = xb[4 + lt]; a1_1 = xb[8 + lt]; a3_1 = xb[12 + lt];"
    )
  else:
    x_ct = "float"
    x_load_r0 = (
      "float2 p0 = *reinterpret_cast<const float2*>(x + kb + lt * 2);\n"
      "        float2 p2 = *reinterpret_cast<const float2*>(x + kb + 8 + lt * 2);\n"
      "        float2 p0b = *reinterpret_cast<const float2*>(x + kb + 16 + lt * 2);\n"
      "        float2 p2b = *reinterpret_cast<const float2*>(x + kb + 24 + lt * 2);\n"
      "        __nv_bfloat162 b0 = __floats2bfloat162_rn(p0.x, p0.y), b2 = __floats2bfloat162_rn(p2.x, p2.y);\n"
      "        __nv_bfloat162 b0b = __floats2bfloat162_rn(p0b.x, p0b.y), b2b = __floats2bfloat162_rn(p2b.x, p2b.y);\n"
      "        a0_0 = *reinterpret_cast<unsigned int*>(&b0); a2_0 = *reinterpret_cast<unsigned int*>(&b2);\n"
      "        a0_1 = *reinterpret_cast<unsigned int*>(&b0b); a2_1 = *reinterpret_cast<unsigned int*>(&b2b);"
    )
    x_load_r1 = (
      "float2 p1 = *reinterpret_cast<const float2*>(x + kb + lt * 2);\n"
      "        float2 p3 = *reinterpret_cast<const float2*>(x + kb + 8 + lt * 2);\n"
      "        float2 p1b = *reinterpret_cast<const float2*>(x + kb + 16 + lt * 2);\n"
      "        float2 p3b = *reinterpret_cast<const float2*>(x + kb + 24 + lt * 2);\n"
      "        __nv_bfloat162 b1 = __floats2bfloat162_rn(p1.x, p1.y), b3 = __floats2bfloat162_rn(p3.x, p3.y);\n"
      "        __nv_bfloat162 b1b = __floats2bfloat162_rn(p1b.x, p1b.y), b3b = __floats2bfloat162_rn(p3b.x, p3b.y);\n"
      "        a1_0 = *reinterpret_cast<unsigned int*>(&b1); a3_0 = *reinterpret_cast<unsigned int*>(&b3);\n"
      "        a1_1 = *reinterpret_cast<unsigned int*>(&b1b); a3_1 = *reinterpret_cast<unsigned int*>(&b3b);"
    )
  s1 = _TC_MMA_HELPER + _BF16X_HELPER + _BF16X_HC_DOWN_INJ_KS_S1_BODY.format(
    name=n1, M=M, O=O, I=I, KT=KT, N8=N8, NT=nt, SK=sk, warps=warps, threads=threads,
    x_ct=x_ct, x_load_r0=x_load_r0, x_load_r1=x_load_r1,
  )
  n2 = f"q4_bf16x_hc_di_ks_s2_m{M}_{O}_{LR}_{HC}_sk{sk}_{int(has_inject)}"
  inj_param = "float* __restrict__ inj_w," if has_inject else ""
  inj_store = "inj_w[(unsigned long long)m * HC + (c - LR)] = 2.0f / (1.0f + expf(-sv));" if has_inject else ""
  s2 = _BF16X_HC_DOWN_INJ_KS_S2_BODY.format(
    name=n2, inj_param=inj_param, inj_store=inj_store, M=M, O=O, LR=LR, HC=HC, has_inj=int(has_inject), SK=sk,
  )
  return n1, s1, n2, s2, threads, g0


def cuda_bf16x_hc_down_inj(sm_buf: Tensor, exp_buf: Tensor, hdr_buf: Tensor, raw_buf: Tensor, x: Tensor,
                           M: int, LR: int, HC: int, I: int, has_inject: bool = True,
                           pos_buf: Tensor | None = None, x_is_bf16: bool = False) -> tuple[Tensor, Tensor | None]:
  """bf16x Tensor Core fused GatedResidual down_w(silu) + inject_w(sigmoid2) (zero-barrier at M<=16; 2-stage K-split at 17<=M<=32; tiled at M>=128)."""
  assert I % 32 == 0 and M > 0
  dev = sm_buf.device
  assert isinstance(dev, str)
  O = LR + (HC if has_inject else 0)
  N8 = ceildiv(O, 8)
  has_pb = pos_buf is not None
  if 17 <= M <= 32 and not has_pb and (I // 32) % 4 == 0:
    sk = 4
    n1, s1, n2, s2, threads, g0 = build_bf16x_hc_down_inj_ks_src(
      M, LR, HC, I, has_inject, nt=2, warps=8, sk=sk, x_is_bf16=x_is_bf16,
    )
    lib1 = _compile_cuda(dev, n1, s1)
    lib2 = _compile_cuda(dev, n2, s2)
    x_c = _as_contig(x, dtypes.uint16 if x_is_bf16 else dtypes.float32)
    part = Tensor.empty((sk, M, O), dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=M * O * I * 2, mem=int(O * I * 1.54) + M * (I * (2 if x_is_bf16 else 4) + O * sk * 4))

    def fxn1(*uops: UOp) -> UOp:
      sink = UOp.sink(*(u.base for u in uops), UOp.special(threads, "lidx0"), UOp.special(g0, "gidx0"), UOp.special(sk, "gidx1"), arg=KernelInfo(name=n1, estimates=est1))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s1), UOp(Ops.BINARY, arg=lib1)))

    p_out = part.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, x_c, fxn=fxn1)[0]
    mix_mid = Tensor.empty((M, LR), dtype=dtypes.float32, device=dev)
    inj_w = Tensor.empty((M, HC), dtype=dtypes.float32, device=dev) if has_inject else None
    est2 = Estimates(ops=M * O * sk * 2, mem=M * O * (sk + 1) * 4)

    def fxn2(*uops: UOp) -> UOp:
      sink = UOp.sink(*(u.base for u in uops), UOp.special(256, "lidx0"), UOp.special(M, "gidx0"), arg=KernelInfo(name=n2, estimates=est2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=s2), UOp(Ops.BINARY, arg=lib2)))

    if has_inject and inj_w is not None:
      res = mix_mid.custom_kernel(inj_w, p_out, fxn=fxn2)
      return res[0], res[1]
    res = mix_mid.custom_kernel(p_out, fxn=fxn2)
    return res[0], None

  use_m1_fast = (M <= 32 and not has_pb and not x_is_bf16)
  name, src, MT, threads, n8_per_cta = build_bf16x_hc_down_inj_src(M, LR, HC, I, has_inject, has_pb, x_is_bf16=x_is_bf16)
  lib = _compile_cuda(dev, name, src)

  x_c = _as_contig(x, dtypes.uint16 if x_is_bf16 else dtypes.float32)
  mix_mid = Tensor.empty((M, LR), dtype=dtypes.float32, device=dev)
  inj_w = Tensor.empty((M, HC), dtype=dtypes.float32, device=dev) if has_inject else None
  g0 = ceildiv(N8, n8_per_cta)
  g1 = ceildiv(M, MT * 16)
  est = Estimates(ops=M * O * I * 2, mem=int(O * I * 1.54) + M * (I * (2 if x_is_bf16 else 4) + O * 4))

  extra_in: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    if use_m1_fast:
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    else:
      gidx1 = UOp.special(g1, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  if has_inject and inj_w is not None:
    res = mix_mid.custom_kernel(inj_w, sm_buf, exp_buf, hdr_buf, raw_buf, x_c, *extra_in, fxn=fxn)
    return res[0], res[1]
  res = mix_mid.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, x_c, *extra_in, fxn=fxn)
  return res[0], None


def build_bf16x_hc_up_mix_src(M: int, D: int, HC: int, LR: int, has_pb: bool,
                              xn_is_bf16: bool = False) -> tuple[str, str, int, int, int, int]:
  assert HC == 4 and (D * HC) % 8 == 0 and LR % 32 == 0
  KT = LR // 32
  if M >= 128 and LR % 64 == 0:
    pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
    m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
    if xn_is_bf16:
      xn_ct = "unsigned short"
      xn_load_0 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb]))"
      xn_load_1 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb + D]))"
      xn_load_2 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb + 2 * D]))"
      xn_load_3 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb + 3 * D]))"
    else:
      xn_ct = "float"
      xn_load_0 = "xn[xb]"
      xn_load_1 = "xn[xb + D]"
      xn_load_2 = "xn[xb + 2 * D]"
      xn_load_3 = "xn[xb + 3 * D]"
    body, mt, warps, nt, tag = (
      (_BF16X_HC_UP_MIX_64x128_BODY, 4, 8, 2, "64x128")
      if (M > 512 and D % 32 == 0)
      else ((_BF16X_HC_UP_MIX_32x128_BODY, 2, 8, 2, "32x128") if D % 32 == 0 else (_BF16X_HC_UP_MIX_64x64_BODY, 4, 4, 2, "64"))
    )
    name = f"q38_bf16x_hc_up_{tag}_{M}_{D}_{HC}_{LR}_{int(has_pb)}_{int(xn_is_bf16)}"
    src = _TC_MMA_HELPER + _BF16X_HELPER + body.format(
      name=name, pb_param=pb_param, m_eff_expr=m_eff_expr,
      xn_ct=xn_ct, xn_load_0=xn_load_0, xn_load_1=xn_load_1, xn_load_2=xn_load_2, xn_load_3=xn_load_3,
      M=M, D=D, HC=HC, LR=LR,
    )
    return name, src, mt, warps, nt, 256

  assert (not xn_is_bf16) or (17 <= M <= 32), "Small-batch bf16x_hc_up_mix supports bf16 xn for 17<=M<=32 only"
  if M <= 8:
    MT, warps, NT = 1, 4, 1
    TC = 2 if KT % 2 == 0 else 1
  elif M <= 16:
    MT, warps, NT = 1, 4, 1
    TC = 8 if KT == 8 else (4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1))
  elif M <= 32:
    if KT == 8:
      MT, warps, NT, TC = 2, 8, 1, 8
    else:
      MT, warps, NT = 2, 4, 1
      TC = 4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1)
  else:
    MT, warps, NT = 4, 8, 2
    TC = 2 if KT % 2 == 0 else 1
  rows_tile = 8 if (MT == 1 and M <= 8) else (MT * 16)
  threads = warps * 32
  xn_tag = "_bf16" if xn_is_bf16 else ""
  name = f"q38_bf16x_hc_up_{M}_{D}_{HC}_{LR}_w{warps}_r{rows_tile}_nt{NT}_tc{TC}_{int(has_pb)}{xn_tag}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  if xn_is_bf16:
    xn_ct = "unsigned short"
    xn_read_s0 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb + (unsigned long long)s0 * D]))"
    xn_read_s1 = "__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xn[xb + (unsigned long long)s1 * D]))"
  else:
    xn_ct = "float"
    xn_read_s0 = "xn[xb + (unsigned long long)s0 * D]"
    xn_read_s1 = "xn[xb + (unsigned long long)s1 * D]"
  src = _TC_MMA_HELPER + _BF16X_HELPER + _BF16X_HC_UP_MIX_BODY.format(
    name=name, pb_param=pb_param, m_eff_expr=m_eff_expr,
    xn_ct=xn_ct, xn_read_s0=xn_read_s0, xn_read_s1=xn_read_s1,
    M=M, D=D, HC=HC, LR=LR, warps=warps, threads=threads, MT=MT, NT=NT, TC=TC, ROWS=rows_tile,
  )
  return name, src, MT, warps, NT, threads


def cuda_bf16x_hc_up_mix(sm_buf: Tensor, exp_buf: Tensor, hdr_buf: Tensor, raw_buf: Tensor,
                         mix_mid: Tensor, xn: Tensor, M: int, D: int, LR: int,
                         hc_count: int = 4, pos_buf: Tensor | None = None,
                         x_is_bf16: bool = False) -> Tensor:
  """bf16x Tensor Core fused GatedResidual up_w (pre-reordered [D, HC, LR]) + sigmoid * xn + HC stream mean."""
  dev = sm_buf.device
  assert isinstance(dev, str) and hc_count == 4
  O = D * hc_count
  N8 = O // 8
  has_pb = pos_buf is not None
  name, src, MT, warps, NT, threads = build_bf16x_hc_up_mix_src(
    M, D, hc_count, LR, has_pb, xn_is_bf16=x_is_bf16,
  )
  lib = _compile_cuda(dev, name, src)

  mid_c = _as_contig(mix_mid, dtypes.float32)
  xn_c = _as_contig(xn, dtypes.uint16 if x_is_bf16 else dtypes.float32)
  out = Tensor.empty((M, D), dtype=dtypes.float32, device=dev)
  rows_tile = 8 if (MT == 1 and M <= 8) else (MT * 16)
  g0 = ceildiv(N8, warps * NT)
  g1 = ceildiv(M, rows_tile)
  est = Estimates(ops=M * O * LR * 2, mem=int(O * LR * 1.54) + M * (O * (2 if x_is_bf16 else 4) + LR * 4 + D * 4))
  extra_in: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, mid_c, xn_c, *extra_in, fxn=fxn)[0]


def get_bf16x_kernel_sources() -> dict[str, str]:
  """Return representative Qwen4-35B-A3B bf16x GatedResidual kernel sources for nvcc 0-spill auditing."""
  _, s_di_1_inj, *_ = build_bf16x_hc_down_inj_src(1, 256, 4, 8192, True, False)
  _, s_di_4_inj, *_ = build_bf16x_hc_down_inj_src(4, 256, 4, 8192, True, False)
  _, s_di_16_inj, *_ = build_bf16x_hc_down_inj_src(16, 256, 4, 8192, True, False)
  _, s_di_32_ks_s1, _, s_di_32_ks_s2, *_ = build_bf16x_hc_down_inj_ks_src(32, 256, 4, 8192, True)
  _, s_di_32_ks_s1_bf16, *_ = build_bf16x_hc_down_inj_ks_src(32, 256, 4, 8192, True, x_is_bf16=True)
  _, s_di_1_noinj, *_ = build_bf16x_hc_down_inj_src(1, 256, 4, 8192, False, False)
  _, s_di_64, *_ = build_bf16x_hc_down_inj_src(64, 256, 4, 8192, True, True)
  _, s_di_256_bf16, *_ = build_bf16x_hc_down_inj_src(256, 256, 4, 8192, True, True, x_is_bf16=True)
  _, s_di_1024_bf16, *_ = build_bf16x_hc_down_inj_src(1024, 256, 4, 8192, True, True, x_is_bf16=True)
  _, s_up_1, *_ = build_bf16x_hc_up_mix_src(1, 2048, 4, 256, False)
  _, s_up_4, *_ = build_bf16x_hc_up_mix_src(4, 2048, 4, 256, False)
  _, s_up_8, *_ = build_bf16x_hc_up_mix_src(8, 2048, 4, 256, False)
  _, s_up_32_bf16, *_ = build_bf16x_hc_up_mix_src(32, 2048, 4, 256, False, xn_is_bf16=True)
  _, s_up_64, *_ = build_bf16x_hc_up_mix_src(64, 2048, 4, 256, True)
  _, s_up_256_bf16, *_ = build_bf16x_hc_up_mix_src(256, 2048, 4, 256, True, xn_is_bf16=True)
  _, s_up_1024_bf16, *_ = build_bf16x_hc_up_mix_src(1024, 2048, 4, 256, True, xn_is_bf16=True)
  return {
    "bf16x_hc_down_inj_m1": s_di_1_inj,
    "bf16x_hc_down_inj_m4": s_di_4_inj,
    "bf16x_hc_down_inj_m16": s_di_16_inj,
    "bf16x_hc_down_inj_m32_ks_s1": s_di_32_ks_s1,
    "bf16x_hc_down_inj_m32_ks_s1_bf16": s_di_32_ks_s1_bf16,
    "bf16x_hc_down_inj_m32_ks_s2": s_di_32_ks_s2,
    "bf16x_hc_down_noinj_m1": s_di_1_noinj,
    "bf16x_hc_down_inj_m64": s_di_64,
    "bf16x_hc_down_inj_m256_bf16": s_di_256_bf16,
    "bf16x_hc_down_inj_m1024_bf16": s_di_1024_bf16,
    "bf16x_hc_up_mix_m1": s_up_1,
    "bf16x_hc_up_mix_m4": s_up_4,
    "bf16x_hc_up_mix_m8": s_up_8,
    "bf16x_hc_up_mix_m32_bf16": s_up_32_bf16,
    "bf16x_hc_up_mix_m64": s_up_64,
    "bf16x_hc_up_mix_m256_64x64_bf16": s_up_256_bf16,
    "bf16x_hc_up_mix_m1024_64x128_bf16": s_up_1024_bf16,
  }
