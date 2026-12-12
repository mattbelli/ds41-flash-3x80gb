// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
/*
 * _dsv41_mxfp4_fast_C: weight-streaming MXFP4 MoE decode GEMMs for DeepSeek V4.1 Flash at TP3, sm_80.
 *
 * Port (ds41-opt3 / opt3-mxfp4, 2026-11-26) of vllm-sm80
 *   models/deepseek-v4.1-flash/native/dsv4_moe/mxfp4_decode_v2.cu  (GEMM main loop, dq 0..3, epilogues)
 *   models/deepseek-v4.1-flash/native/dsv4_moe/mxfp4_decode.cu     (fixed-order split-K sum)
 * (Apache-2.0, see LICENSE next to this file). Changes from the source:
 *   - instantiated for the TP3 shard shapes only: w13 K=5120 N=2*768=1536 (KS 4 / 8), w2 K=768 N=5120 (KS 1);
 *     the source instantiates the TP1 / EP shapes (N=4608, K=2304, 4096/2048);
 *   - the optional fused tails of v2 (w13 split-K sum + clamp-silu-mul, w2 top-k sum) and the expert_map
 *     variant are left out: the caller keeps the deployed activation (vLLM silu_and_mul_with_clamp) and the
 *     deployed moe_sum, so the only numeric difference to Marlin is the fp32 accumulation order;
 *   - own torch library name (no clash with the source's _dsv4_moe_C / _dsv4_moe2).
 *
 * Weights: the Marlin MXFP4 layout vLLM builds (gptq_marlin_repack 4-bit, nibble positions as uint4b8), i.e. the
 * tensors hybrid/marlin_staged.py leaves on the card; scales e8m0, [E][K/32][N], marlin_permute_scales +
 * mxfp4_marlin_process_scales ([0,2,1,3] byte order). Nothing is converted or copied: the same tensors serve the
 * Marlin path (M > 32) and this one.
 *
 * Dequantisation (exact): each e2m1 nibble goes into bf16 as v * 2^-126 (sign -> bit 15, e1e0m -> bits 8..6).
 *   dq 0: times the folded bf16 scale 2^(S-1) (exponent field S + 126), one HMUL2 per weight pair; needs S <= 128.
 *   dq 1: no per-weight multiply: activations pre-scaled by 2^100 (exact for |x| < 2^28), each 32-k scale group
 *         accumulated by two chained mmas into a fresh fp32 tmp, folded into acc with one FFMA by 2^(S-127)
 *         (exact), epilogue * 2^26. Valid for 1 <= S <= 254 (S = 0 contributes 0 instead of < 2^-120 rel.).
 *   dq 2: dq 1 with (nib0,nib4)/(nib1,nib5) extracted by and + mul + and (bitwise identical to dq 1).
 *   dq 3: dq 2 for all four pairs.
 * Determinism / CUDA graphs: work items are grabbed through an int counter, but every item's arithmetic is fixed
 * (its K range, its chunk order); split-K partials are written, never accumulated atomically, and summed by
 * `ksum` in ks order. Each GEMM zeroes the OTHER kernel's counter at its start (w13 resets w2's, w2 resets w13's),
 * so a w13 -> w2 pair leaves the 2-int counter buffer as it found it (all zero): graph replays stay valid.
 * The grid comes from the static sizes (sorted.numel(), n_slots); the live block count is read on the device.
 */
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include <cstdint>

namespace dsv41_mxfp4_fast {

__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}
__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// d = A*B (zero accumulator)
__device__ __forceinline__ void mma_bf16_z(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                           uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n"); }

// sign -> bit 15/31, e1 e0 m -> bits 8..6 / 24..22 of the nibble at bits 12..15 / 28..31
__device__ __forceinline__ uint32_t pl(uint32_t t) {
  const uint32_t c = (t >> 6) & 0x01C001C0u;
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(t), "r"(0x80008000u), "r"(c));
  return r;
}

// a0 = nib0/nib4 (row g, k 2c..), a1 = nib2/nib6 (row g+8), a2 = nib1/nib5 (row g, k+8),
// a3 = nib3/nib7 (row g+8, k+8); every half = bf16 bits of v * 2^-126.
template <int DQ>
__device__ __forceinline__ void deq_raw(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                        uint32_t& a3) {
  if constexpr (DQ == 3) {
    a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
    const uint32_t qh = q >> 8;
    a1 = ((qh & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a3 = ((qh & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
    return;
  }
  if constexpr (DQ == 2) {
    a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
  } else {
    a0 = pl(q << 12);
    a2 = pl(q << 8);
  }
  a1 = pl(q << 4);
  a3 = pl(q);
}

constexpr int WARPS = 4;
constexpr uint32_t XPRE = 0x71807180u;  // bf16x2 (2^100, 2^100)
constexpr float EPI = 67108864.0f;       // 2^26 = 2^126 / 2^100

template <int CR, int TW>
struct Frags {
  uint32_t x[CR][2];     // activation B fragments
  uint2 s[CR / 2][TW];   // per scale group, per tile: 8 e8m0 bytes of lane group g
};

// R: k16 rows per warp item; CR: k16 rows per chunk (even: whole 32-k scale groups); TW: adjacent 64-col tiles
// per warp. K / N are compile-time. W13: fp32 split-K partials part[ks][slot][N]; else (one k-slice):
// out[slot][N] = bf16(bf16(acc) * bf16(router weight)) (Marlin's mul_topk_weights epilogue).
template <int DQ, int R, int CR, int TW, int K, int N, bool W13>
__global__ void __launch_bounds__(
    WARPS * 32,
    (CR * TW <= 2) ? 7 : ((CR * TW <= 4) ? 5 : ((CR * TW <= 8) ? (DQ == 0 ? 5 : 4) : 2)))
    fast_gemm(const __nv_bfloat16* __restrict__ A, int64_t a_stride, const int4* __restrict__ W,
              const uint8_t* __restrict__ S, const int32_t* __restrict__ sorted,
              const int32_t* __restrict__ eids, const int32_t* __restrict__ ntpp,
              const float* __restrict__ topk_w, int topk, int n_slots, int* __restrict__ ctr,
              int* __restrict__ ctr_other, float* __restrict__ part, __nv_bfloat16* __restrict__ out) {
  static_assert(CR % 2 == 0 && R % CR == 0, "chunks hold whole 32-k scale groups");
  static_assert(K % (16 * R) == 0 && N % (64 * TW) == 0, "shape");
  constexpr int CH = R / CR;
  constexpr int TG = N / 64 / TW;
  constexpr int KS = K / 16 / R;
  constexpr int SLOT = CR * TW * 32;
  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;  // int4 per k16 row
  const int nblk = ntpp[0] >> 3;
  if (nblk == 0) return;
  const int items = nblk * TG * KS;

  auto split = [&](int item, int& b, int& ks, int& t0) {
    t0 = (item % TG) * TW;
    const int rest = item / TG;
    ks = rest % KS;
    b = rest / KS;
  };

  int l_item = 0, l_ch = 0;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x = reinterpret_cast<const uint32_t*>(A);
  auto grab = [&]() {
    int v = 0;
    if (lane == 0) v = atomicAdd(ctr, 1);
    l_item = __shfl_sync(0xffffffffu, v, 0);
    l_ch = 0;
    if (l_item < items) {
      int b, ks, t0;
      split(l_item, b, ks, t0);
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      const int r0 = ks * R;
      l_w = W + ((int64_t)e * krows + r0) * wrow + t0 * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32) + (r0 >> 1)) * N + t0 * 64 + 8 * g;
      const int sid = sorted[b * 8 + g];
      const int arow = e0 >= 0 && sid < n_slots ? (W13 ? sid / topk : sid) : 0;
      l_x = reinterpret_cast<const uint32_t*>(A + (int64_t)arow * a_stride + r0 * 16 + 2 * c);
    }
  };
  auto load = [&](int4* dst, Frags<CR, TW>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; i++)
#pragma unroll
      for (int u = 0; u < TW; u++) cp_async16(dst + (i * TW + u) * 32, src + i * wrow + u * 32);
    cp_async_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++)
#pragma unroll
      for (int u = 0; u < TW; u++)
        f.s[gi][u] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N + u * 64));
    const uint32_t* ap = l_x + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; i++) {
      f.x[i][0] = __ldg(ap + i * 8);
      f.x[i][1] = __ldg(ap + i * 8 + 4);
    }
  };

  float acc[TW][4][4];
#pragma unroll
  for (int u = 0; u < TW; u++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[u][j][v] = 0.f;

  auto epilogue = [&](int item) {
    int b, ks, t0;
    split(item, b, ks, t0);
    const bool ok = eids[b] >= 0;
    const int s0 = sorted[b * 8 + 2 * c];
    const int s1 = sorted[b * 8 + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
    if constexpr (DQ != 0) {
#pragma unroll
      for (int u = 0; u < TW; u++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int v = 0; v < 4; v++) acc[u][j][v] *= EPI;
    }
    if constexpr (W13) {
      float* p0 = part + ((int64_t)ks * n_slots + s0) * N + t0 * 64 + g;
      float* p1 = part + ((int64_t)ks * n_slots + s1) * N + t0 * 64 + g;
#pragma unroll
      for (int u = 0; u < TW; u++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) p0[64 * u + 16 * j + 8 * h] = acc[u][j][2 * h];
            if (v1) p1[64 * u + 16 * j + 8 * h] = acc[u][j][2 * h + 1];
          }
    } else {
      const float w0 = v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.f;
      const float w1 = v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.f;
      __nv_bfloat16* o0 = out + (int64_t)s0 * N + t0 * 64 + g;
      __nv_bfloat16* o1 = out + (int64_t)s1 * N + t0 * 64 + g;
#pragma unroll
      for (int u = 0; u < TW; u++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0)
              o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[u][j][2 * h])) * w0);
            if (v1)
              o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[u][j][2 * h + 1])) * w1);
          }
    }
#pragma unroll
    for (int u = 0; u < TW; u++)
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int v = 0; v < 4; v++) acc[u][j][v] = 0.f;
  };

  Frags<CR, TW> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_async_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
    if constexpr (DQ == 0) {
      // v * 2^-126 times the folded bf16 scale 2^(S-1) = 2^(S-127) * 2^126 (exponent field S + 126).
#pragma unroll
      for (int gi = 0; gi < CR / 2; gi++) {
#pragma unroll
        for (int u = 0; u < TW; u++) {
          const uint32_t w0 = cur.s[gi][u].x, w1 = cur.s[gi][u].y;
          __nv_bfloat162 sc[4];
          sc[0] = u2b(((w0 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[1] = u2b((((w0 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[2] = u2b(((w1 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[3] = u2b((((w1 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
#pragma unroll
          for (int ii = 0; ii < 2; ii++) {
            const int i = gi * 2 + ii;
            const int4 wv = cs[(i * TW + u) * 32];
            const uint32_t* qv = reinterpret_cast<const uint32_t*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
              const uint32_t qj = qv[j];
              const __nv_bfloat162 sl = __low2bfloat162(sc[j]);
              const __nv_bfloat162 sh = __high2bfloat162(sc[j]);
              const uint32_t a0 = b2u(__hmul2(u2b(pl(qj << 12)), sl));
              const uint32_t a1 = b2u(__hmul2(u2b(pl(qj << 4)), sh));
              const uint32_t a2 = b2u(__hmul2(u2b(pl(qj << 8)), sl));
              const uint32_t a3 = b2u(__hmul2(u2b(pl(qj)), sh));
              mma_bf16(acc[u][j], a0, a1, a2, a3, cur.x[i][0], cur.x[i][1]);
            }
          }
        }
      }
    } else {
      // raw nibbles into the tensor core, scale per 32-k group applied in fp32
      uint32_t xb[CR][2];
#pragma unroll
      for (int i = 0; i < CR; i++) {
        xb[i][0] = b2u(__hmul2(u2b(cur.x[i][0]), u2b(XPRE)));
        xb[i][1] = b2u(__hmul2(u2b(cur.x[i][1]), u2b(XPRE)));
      }
#pragma unroll
      for (int gi = 0; gi < CR / 2; gi++) {
#pragma unroll
        for (int u = 0; u < TW; u++) {
          const uint32_t w0 = cur.s[gi][u].x, w1 = cur.s[gi][u].y;
          // fp32 2^(S-127): row g uses bytes 0/1, row g+8 bytes 2/3 (after [0,2,1,3]).
          float flo[4], fhi[4];
          flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
          fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
          flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
          fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
          flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
          fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
          flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
          fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
          const int i0 = gi * 2, i1 = gi * 2 + 1;
          const int4 wv0 = cs[(i0 * TW + u) * 32];
          const int4 wv1 = cs[(i1 * TW + u) * 32];
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
          const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float t[4];
            uint32_t a0, a1, a2, a3;
            deq_raw<DQ>(q0[j], a0, a1, a2, a3);
            mma_bf16_z(t, a0, a1, a2, a3, xb[i0][0], xb[i0][1]);
            deq_raw<DQ>(q1[j], a0, a1, a2, a3);
            mma_bf16(t, a0, a1, a2, a3, xb[i1][0], xb[i1][1]);
            acc[u][j][0] = fmaf(t[0], flo[j], acc[u][j][0]);
            acc[u][j][1] = fmaf(t[1], flo[j], acc[u][j][1]);
            acc[u][j][2] = fmaf(t[2], fhi[j], acc[u][j][2]);
            acc[u][j][3] = fmaf(t[3], fhi[j], acc[u][j][3]);
          }
        }
      }
    }
    if (++c_ch == CH) {
      epilogue(c_item);
      c_ch = 0;
      c_item = l_item;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_async_wait0();
}

// y[slot][n] = bf16(sum_{ks = 0..KS-1} part[ks][slot][n]), fp32, in ks order (deterministic).
template <int KS>
__global__ void fast_ksum(const float* __restrict__ part, int n_slots, int N,
                          __nv_bfloat16* __restrict__ y) {
  const int slot = blockIdx.x;
  const int64_t row = (int64_t)n_slots * N;
  for (int n = threadIdx.x; n < N; n += blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ks++) a += part[ks * row + (int64_t)slot * N + n];
    y[(int64_t)slot * N + n] = __float2bfloat16(a);
  }
}

template <int DQ, int R, int CR, int TW, int KK, int NN, bool W13>
static int64_t launch(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                      at::Tensor const& sorted, at::Tensor const& eids, at::Tensor const& ntpp,
                      at::Tensor const& topk_w, int64_t topk, int64_t n_slots, int cap,
                      at::Tensor& ctr, at::Tensor& out) {
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * TW * 32 * (int)sizeof(int4);
  constexpr int KS = KK / 16 / R;
  constexpr int TG = NN / 64 / TW;
  auto kern = fast_gemm<DQ, R, CR, TW, KK, NN, W13>;
  static const int occ = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM);
    return n > 0 ? n : 1;
  }();
  TORCH_CHECK(w.size(1) * 16 == KK && w.size(2) == 2 * NN,
              "weight: Marlin MXFP4 [E, K/16, 2N] int32 expected for K=", KK, " N=", NN);
  TORCH_CHECK(s.size(-2) * 32 == KK && s.size(-1) == NN && s.size(0) == w.size(0),
              "scales: [E, K/32, N] e8m0 expected");
  if constexpr (W13) {
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() &&
                    out.numel() >= KS * n_slots * NN, "w13 partial buffer [KS, slots, N] fp32");
  } else {
    TORCH_CHECK(KS == 1 && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.numel() >= n_slots * NN, "w2 output [slots, N] bf16");
  }
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  const int64_t max_items = max_blk * KS * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + WARPS - 1) / WARPS,
      (int64_t)sms * (cap > 0 ? std::min(cap, occ) : occ));
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.data_ptr<float>(), (int)topk, (int)n_slots,
        ctr.data_ptr<int32_t>() + (W13 ? 0 : 1), ctr.data_ptr<int32_t>() + (W13 ? 1 : 0),
        W13 ? out.data_ptr<float>() : nullptr,
        W13 ? nullptr : (__nv_bfloat16*)out.data_ptr());
  return KS;
}

}  // namespace dsv41_mxfp4_fast

using namespace dsv41_mxfp4_fast;

// w13 (K=5120, N=1536): part [ks, n_slots, N] fp32, returns ks (4 or 8).
// w2  (K=768,  N=5120): out [n_slots, N] bf16 (router weight applied), returns 1.
// cfg & 15: (CR, TW) = 0:(4,1) 1:(4,2) 2:(8,1) 3:(2,1) 4:(16,1) 5:(8,2); cfg >> 4: CTA-per-SM cap (0: occupancy).
int64_t dsv41_fast_gemm(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                        at::Tensor const& sorted, at::Tensor const& eids, at::Tensor const& ntpp,
                        at::Tensor const& topk_w, int64_t topk, int64_t n_slots, int64_t K,
                        int64_t N, bool w13, int64_t ks, int64_t cfg, int64_t dq, at::Tensor& ctr,
                        at::Tensor& out) {
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.dim() == 2 && a.stride(1) == 1 &&
                  a.stride(0) % 2 == 0 && a.size(1) == K,
              "a: CUDA bf16 [rows, K], unit inner stride, even row stride");
  TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kInt && w.dim() == 3,
              "w: contiguous Marlin int32 [E, K/16, 2N]");
  TORCH_CHECK(s.is_contiguous() && s.element_size() == 1 && s.dim() == 3, "s: contiguous e8m0 [E, K/32, N]");
  TORCH_CHECK(topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous() && sorted.scalar_type() == at::kInt &&
                  eids.scalar_type() == at::kInt && ntpp.scalar_type() == at::kInt &&
                  sorted.is_contiguous() && eids.is_contiguous(),
              "routing: fp32 router weights, int32 align outputs");
  TORCH_CHECK(topk >= 1 && n_slots >= 0 && topk_w.numel() >= n_slots, "topk / n_slots");
  TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= 2 && ctr.is_contiguous(),
              "ctr: 2 int32 work counters (zero between GEMM pairs)");
  TORCH_CHECK(dq >= 0 && dq <= 3, "dq 0..3");
  const at::cuda::OptionalCUDAGuard guard(a.device());
  const int cap = (int)(cfg >> 4);
#define DSV41_CASE(WW, KK, NN, KSV, R, CFG, CR, TW)                                                  \
  if (w13 == WW && K == KK && N == NN && ks == KSV && (cfg & 15) == CFG) {                           \
    if (dq == 0)                                                                                     \
      return launch<0, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots,    \
                                              cap, ctr, out);                                        \
    if (dq == 1)                                                                                     \
      return launch<1, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots,    \
                                              cap, ctr, out);                                        \
    if (dq == 2)                                                                                     \
      return launch<2, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots,    \
                                              cap, ctr, out);                                        \
    return launch<3, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, \
                                            ctr, out);                                               \
  }
  // w13: K = 5120 hidden, N = 2 * 768 (TP3 shard); KS = 4 (R = 80 k16 rows) or KS = 8 (R = 40)
  DSV41_CASE(true, 5120, 1536, 4, 80, 0, 4, 1)
  DSV41_CASE(true, 5120, 1536, 4, 80, 1, 4, 2)
  DSV41_CASE(true, 5120, 1536, 4, 80, 2, 8, 1)
  DSV41_CASE(true, 5120, 1536, 4, 80, 3, 2, 1)
  DSV41_CASE(true, 5120, 1536, 4, 80, 4, 16, 1)
  DSV41_CASE(true, 5120, 1536, 4, 80, 5, 8, 2)
  DSV41_CASE(true, 5120, 1536, 8, 40, 0, 4, 1)
  DSV41_CASE(true, 5120, 1536, 8, 40, 1, 4, 2)
  DSV41_CASE(true, 5120, 1536, 8, 40, 2, 8, 1)
  DSV41_CASE(true, 5120, 1536, 8, 40, 3, 2, 1)
  DSV41_CASE(true, 5120, 1536, 8, 40, 5, 8, 2)
  // w2: K = 768 (TP3 shard), N = 5120 hidden; one k-slice (R = 48)
  DSV41_CASE(false, 768, 5120, 1, 48, 0, 4, 1)
  DSV41_CASE(false, 768, 5120, 1, 48, 1, 4, 2)
  DSV41_CASE(false, 768, 5120, 1, 48, 2, 8, 1)
  DSV41_CASE(false, 768, 5120, 1, 48, 3, 2, 1)
  DSV41_CASE(false, 768, 5120, 1, 48, 4, 16, 1)
  DSV41_CASE(false, 768, 5120, 1, 48, 5, 8, 2)
  // w13: K = 5120 hidden, N = 2 * 576 = 1152 (TP4 shard); KS = 4 (R = 80) or KS = 8 (R = 40)
  DSV41_CASE(true, 5120, 1152, 4, 80, 0, 4, 1)
  DSV41_CASE(true, 5120, 1152, 4, 80, 1, 4, 2)
  DSV41_CASE(true, 5120, 1152, 4, 80, 2, 8, 1)
  DSV41_CASE(true, 5120, 1152, 4, 80, 3, 2, 1)
  DSV41_CASE(true, 5120, 1152, 4, 80, 4, 16, 1)
  DSV41_CASE(true, 5120, 1152, 4, 80, 5, 8, 2)
  DSV41_CASE(true, 5120, 1152, 8, 40, 0, 4, 1)
  DSV41_CASE(true, 5120, 1152, 8, 40, 1, 4, 2)
  DSV41_CASE(true, 5120, 1152, 8, 40, 2, 8, 1)
  DSV41_CASE(true, 5120, 1152, 8, 40, 3, 2, 1)
  DSV41_CASE(true, 5120, 1152, 8, 40, 5, 8, 2)
  // w2: K = 576 (TP4 shard), N = 5120 hidden; one k-slice (R = 36, CR in {2, 4, 6} dividing 36)
  DSV41_CASE(false, 576, 5120, 1, 36, 0, 4, 1)
  DSV41_CASE(false, 576, 5120, 1, 36, 1, 4, 2)
  DSV41_CASE(false, 576, 5120, 1, 36, 3, 2, 1)
  DSV41_CASE(false, 576, 5120, 1, 36, 6, 6, 1)
#undef DSV41_CASE
  TORCH_CHECK(false, "_dsv41_mxfp4_fast_C.gemm: unsupported w13=", w13, " K=", K, " N=", N, " ks=", ks,
              " cfg=", cfg);
}

void dsv41_fast_ksum(at::Tensor const& part, int64_t ksplit, int64_t n_slots, int64_t N, at::Tensor& y) {
  TORCH_CHECK(part.is_cuda() && part.scalar_type() == at::kFloat && part.is_contiguous() &&
                  part.numel() >= ksplit * n_slots * N, "part: fp32 [ks, slots, N]");
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.numel() >= n_slots * N,
              "y: bf16 [slots, N]");
  const at::cuda::OptionalCUDAGuard guard(part.device());
  if (n_slots <= 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
  if (ksplit == 4)
    fast_ksum<4><<<n_slots, 256, 0, st>>>(part.data_ptr<float>(), (int)n_slots, (int)N,
                                          (__nv_bfloat16*)y.data_ptr());
  else if (ksplit == 8)
    fast_ksum<8><<<n_slots, 256, 0, st>>>(part.data_ptr<float>(), (int)n_slots, (int)N,
                                          (__nv_bfloat16*)y.data_ptr());
  else
    TORCH_CHECK(false, "ksum: ksplit 4 or 8");
}

int64_t dsv41_fast_abi() { return 1; }

TORCH_LIBRARY(_dsv41_mxfp4_fast_C, m) {
  m.def(
      "gemm(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, Tensor topk_w, "
      "int topk, int n_slots, int K, int N, bool w13, int ks, int cfg, int dq, Tensor(c!) ctr, "
      "Tensor(o!) out) -> int");
  m.def("ksum(Tensor part, int ksplit, int n_slots, int N, Tensor(y!) y) -> ()");
  m.def("abi() -> int");
}

TORCH_LIBRARY_IMPL(_dsv41_mxfp4_fast_C, CUDA, m) {
  m.impl("gemm", &dsv41_fast_gemm);
  m.impl("ksum", &dsv41_fast_ksum);
}
TORCH_LIBRARY_IMPL(_dsv41_mxfp4_fast_C, CompositeExplicitAutograd, m) {
  m.impl("abi", &dsv41_fast_abi);
}
