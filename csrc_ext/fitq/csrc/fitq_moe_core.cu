// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 sm_80 MoE extension — routing, fused Hadamard + INT8 operand
// staging (with rot_in in {128, 256, 512, 1024}), combine, and host dispatch.
//
// Kernel lineage: adapted from Alex Brandes's vllm-cmp170hx moe_prefill.cu
// (Apache-2.0; see NOTICE.upstream). Zero A4NX / Q4N / mul1 / EXL3 code.
#include "fitq_codec.cuh"
#include "fitq_common.h"
#include "fitq_gemm_dispatch.h"
#include "fitq_moe.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace fitq {
namespace {

constexpr int kRouteThreads = 1024;
constexpr int kCombineWarps = 8;

struct Routing {
  const void* ids;
  const void* expert_map;
  const int64_t* pointers;
  int64_t global_experts;
  int64_t local_experts;
  int64_t topk;
  bool ids64;
  bool map64;
};

__device__ __forceinline__ int64_t integer_at(const void* ptr, bool wide,
                                              int64_t i) {
  return wide ? static_cast<const int64_t*>(ptr)[i]
              : static_cast<const int32_t*>(ptr)[i];
}

__device__ __forceinline__ int64_t local_expert(const Routing& routing,
                                                int64_t assignment) {
  const int64_t global = integer_at(routing.ids, routing.ids64, assignment);
  if (global < 0 || global >= routing.global_experts) return -1;
  const int64_t local = integer_at(routing.expert_map, routing.map64, global);
  return local >= 0 && local < routing.local_experts ? local : -1;
}

__device__ __forceinline__ const half* expert_part(const Routing& routing,
                                                   int64_t expert,
                                                   int projection, int part) {
  return reinterpret_cast<const half*>(
      routing.pointers[expert * 9 + projection * 3 + part]);
}

__device__ __forceinline__ bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, bool vec,
                                      float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[2 * q] = __uint_as_float(w[q] << 16);
      f[2 * q + 1] = __uint_as_float(w[q] & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __bfloat162float(p[j]);
  }
}

__device__ __forceinline__ void load8(const half* p, bool vec, float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 pair =
          __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
      f[2 * q] = pair.x;
      f[2 * q + 1] = pair.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __half2float(p[j]);
  }
}

__device__ __forceinline__ void load8(const float* p, float* f) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
  f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ int i8_quant(float y, float qs) {
  return max(-127, min(127, __float2int_rn(y * qs)));
}

// Linear k order matches mma.sync.m16n8k32 B-fragment directly (no swizzle).
__device__ __forceinline__ void store8_i8(unsigned char* q8, int k0,
                                          const int* q) {
  const uint32_t w0 = uint32_t(uint8_t(int8_t(q[0]))) |
                      (uint32_t(uint8_t(int8_t(q[1]))) << 8) |
                      (uint32_t(uint8_t(int8_t(q[2]))) << 16) |
                      (uint32_t(uint8_t(int8_t(q[3]))) << 24);
  const uint32_t w1 = uint32_t(uint8_t(int8_t(q[4]))) |
                      (uint32_t(uint8_t(int8_t(q[5]))) << 8) |
                      (uint32_t(uint8_t(int8_t(q[6]))) << 16) |
                      (uint32_t(uint8_t(int8_t(q[7]))) << 24);
  *reinterpret_cast<uint2*>(q8 + k0) = make_uint2(w0, w1);
}

__device__ __forceinline__ void store8_bf16(__nv_bfloat16* out, bool vec,
                                            const float* sum) {
  if (vec) {
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      w[q] =
          uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[2 * q]))) |
          (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[2 * q + 1])))
           << 16);
    }
    *reinterpret_cast<uint4*>(out) = make_uint4(w[0], w[1], w[2], w[3]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = __float2bfloat16_rn(sum[j]);
  }
}

template <int kVals>
__device__ __forceinline__ float lane_peak(const float (&v)[kVals]) {
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < kVals; ++i) peak = fmaxf(peak, fabsf(v[i]));
  return peak;
}

template <int kBlockWarps>
__device__ __forceinline__ float block_peak(float peak, int lane, int warp) {
  __shared__ float warp_peaks[kBlockWarps];
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  if (lane == 0) warp_peaks[warp] = peak;
  __syncthreads();
  float row = warp_peaks[0];
#pragma unroll
  for (int w = 1; w < kBlockWarps; ++w) row = fmaxf(row, warp_peaks[w]);
  return row;
}

template <int kBlockWarps>
__device__ __forceinline__ int block_isum(int v, int lane, int warp) {
  __shared__ int warp_sums[kBlockWarps];
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  int row = 0;
#pragma unroll
  for (int w = 0; w < kBlockWarps; ++w) row += warp_sums[w];
  return row;
}

// ---------------------------------------------------------------------------
// 1. Routing: group local assignments by expert into kTileRows-row tiles.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void block_scan2(int a, int b, int& a_before,
                                            int& b_before, int& a_total,
                                            int& b_total) {
  __shared__ int warp_a[32];
  __shared__ int warp_b[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  int x = a;
  int y = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int xu = __shfl_up_sync(0xffffffffu, x, d);
    const int yu = __shfl_up_sync(0xffffffffu, y, d);
    if (lane >= d) {
      x += xu;
      y += yu;
    }
  }
  if (lane == 31) {
    warp_a[warp] = x;
    warp_b[warp] = y;
  }
  __syncthreads();
  if (warp == 0) {
    int wx = lane < warps ? warp_a[lane] : 0;
    int wy = lane < warps ? warp_b[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int xu = __shfl_up_sync(0xffffffffu, wx, d);
      const int yu = __shfl_up_sync(0xffffffffu, wy, d);
      if (lane >= d) {
        wx += xu;
        wy += yu;
      }
    }
    warp_a[lane] = wx;
    warp_b[lane] = wy;
  }
  __syncthreads();
  a_before = x - a + (warp > 0 ? warp_a[warp - 1] : 0);
  b_before = y - b + (warp > 0 ? warp_b[warp - 1] : 0);
  a_total = warp_a[warps - 1];
  b_total = warp_b[warps - 1];
}

template <int kTileRows>
__global__ void __launch_bounds__(kRouteThreads)
    route(Routing routing, int64_t assignments, int* table) {
  extern __shared__ int route_shared[];
  const int experts = static_cast<int>(routing.local_experts);
  int* cursor = route_shared;
  int* row_begin = cursor + experts;
  int* tile_begin = row_begin + experts;  // experts + 1 entries
  for (int e = threadIdx.x; e < experts; e += blockDim.x) cursor[e] = 0;
  __syncthreads();

  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
    if (e >= 0) atomicAdd(&cursor[e], 1);
  }
  __syncthreads();

  const int per = (experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(experts, static_cast<int>(threadIdx.x) * per);
  const int e1 = min(experts, e0 + per);
  int rows = 0;
  int tiles = 0;
  for (int e = e0; e < e1; ++e) {
    rows += cursor[e];
    tiles += (cursor[e] + kTileRows - 1) / kTileRows;
  }
  int row_at, tile_at, row_total, tile_total;
  block_scan2(rows, tiles, row_at, tile_at, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    const int count = cursor[e];
    row_begin[e] = row_at;
    tile_begin[e] = tile_at;
    cursor[e] = row_at;
    row_at += count;
    tile_at += (count + kTileRows - 1) / kTileRows;
  }
  if (threadIdx.x == 0) {
    tile_begin[experts] = tile_total;
    table[0] = row_total;
    table[1] = tile_total;
  }
  __syncthreads();

  int4* tile_table =
      reinterpret_cast<int4*>(table + RouteLayout::tiles_offset(assignments));
  for (int t = threadIdx.x; t < tile_total; t += blockDim.x) {
    int lo = 0;
    int hi = experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (tile_begin[mid] <= t) lo = mid;
      else hi = mid;
    }
    const int first = row_begin[lo] + (t - tile_begin[lo]) * kTileRows;
    const int end = lo + 1 < experts ? row_begin[lo + 1] : row_total;
    tile_table[t] = make_int4(lo, first, min(kTileRows, end - first), 0);
  }

  int* sorted = table + RouteLayout::sorted_offset();
  int* position = table + RouteLayout::position_offset(assignments);
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
    int at = -1;
    if (e >= 0) {
      at = atomicAdd(&cursor[e], 1);
      sorted[at] = static_cast<int>(a);
    }
    position[a] = at;
  }
}

// ---------------------------------------------------------------------------
// 2. Fused gate/up operand staging: x * suh -> H_{RotIn} -> INT8 (i8 or i8b).
//    One block of 10 warps (512 cols/warp) per task.
//    - kShared == true  (FORMAT.md §7.3): 1 task per token (rows blocks total);
//      reads expert 0's shared gate sign_in once per token (12x less work for
//      top_k=6) and stores row at operand[tok], scale at unscale[tok * 3].
//    - kShared == false: 1 task per (sorted_pos, proj) (2*assignments blocks).
// ---------------------------------------------------------------------------
template <int kRotIn, bool kBlock, bool kShared>
__global__ void __launch_bounds__(32 * (kHidden / 512))
    gate_up_operand(const __nv_bfloat16* x, Routing routing, const int* table,
                    int64_t num_rows, unsigned char* operand, float* unscale) {
  constexpr int kBlockWarps = kHidden / 512;
  constexpr int kBlocks = kHidden / 128;
  constexpr int64_t kRowBytes = op_row_bytes(kHidden);
  __shared__ float h512_smem[kRotIn == 1024 ? kBlockWarps : 1]
                            [kRotIn == 1024 ? 16 : 1]
                            [kRotIn == 1024 ? 32 : 1];

  const __nv_bfloat16* row;
  const half* suh;
  unsigned char* q8;
  float* unscale_dst;
  if constexpr (kShared) {
    const int64_t tok = blockIdx.x;
    if (tok >= num_rows) return;  // block-uniform
    suh = expert_part(routing, 0, 0, 1);
    row = x + tok * kHidden;
    q8 = operand + tok * kRowBytes;
    unscale_dst = unscale + tok * 3;
  } else {
    const int64_t task = blockIdx.x;
    if (task >= int64_t(table[0]) * 2) return;  // block-uniform
    const int* sorted = table + RouteLayout::sorted_offset();
    const int64_t pos = task >> 1;
    const int projection = static_cast<int>(task & 1);
    const int64_t assignment = sorted[pos];
    suh = expert_part(routing, local_expert(routing, assignment), projection, 1);
    row = x + (assignment / routing.topk) * kHidden;
    q8 = operand + task * kRowBytes;
    unscale_dst = unscale + pos * 3 + projection;
  }
  const int lane = threadIdx.x & 31;
  const int it = threadIdx.x >> 5;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const bool vec = aligned16(row) && aligned16(suh);

  float v[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = 512 * it + 64 * h + lane_col;
    float xf[8];
    float sf[8];
    load8(row + col, vec, xf);
    load8(suh + col, vec, sf);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[8 * h + j] = __fmul_rn(xf[j], sf[j]);
  }

  hadamard_rot_in_block<kRotIn, kBlockWarps>(v, lane, it, h512_smem);

  if constexpr (kBlock) {
    // Each 8-lane group holds one contiguous 128-element rotated block.
    float bp = lane_peak(v);
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1)
      bp = fmaxf(bp, __shfl_xor_sync(0xffffffffu, bp, d));
    const float amax = fmaxf(bp, 1e-8f);
    const float qs = 127.0f / amax;
    int bsum = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        bsum += q[j];
      }
      store8_i8(q8, 512 * it + 64 * h + lane_col, q);
    }
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1)
      bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if ((lane & 7) == 0) {
      const int blk = 4 * it + (lane >> 3);
      float* meta = reinterpret_cast<float*>(q8 + kHidden);
      meta[blk] = amax / 127.0f;
      meta[kBlocks + blk] = static_cast<float>(bsum);
    }
  } else {
    // FORMAT.md §9.2: per-row symmetric INT8 over the whole rotated vector.
    const float peak = block_peak<kBlockWarps>(lane_peak(v), lane, it);
    const float amax = fmaxf(peak, 1e-8f);
    const float qs = 127.0f / amax;
    int rsum = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        rsum += q[j];
      }
      store8_i8(q8, 512 * it + 64 * h + lane_col, q);
    }
    rsum = block_isum<kBlockWarps>(rsum, lane, it);
    if (threadIdx.x == 0) {
      *reinterpret_cast<float*>(q8 + kHidden) = static_cast<float>(rsum);
      *unscale_dst = amax / 127.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused down operand staging: gate/up H128 -> out_signs -> clamped SwiGLU
//    -> down suh -> H128 -> INT8 (i8 or i8b).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float swiglu_down_input(float g, float u,
                                                   float gate_sign,
                                                   float up_sign,
                                                   float down_suh) {
  const float gv = fminf(__fmul_rn(g, gate_sign), kSwigluLimit);
  const float uv =
      fminf(fmaxf(__fmul_rn(u, up_sign), -kSwigluLimit), kSwigluLimit);
  const float silu = gv / __fadd_rn(1.0f, expf(-gv));
  return __fmul_rn(__fmul_rn(silu, uv), down_suh);
}

template <int kIntermediate, bool kBlock>
__global__ void __launch_bounds__(32 * (kIntermediate / 128))
    down_operand(Routing routing, const int* table, const float* gate_up,
                 unsigned char* operand, float* unscale) {
  constexpr int kBlocks = kIntermediate / 128;
  constexpr int64_t kRowBytes = op_row_bytes(kIntermediate);
  const int64_t pos = blockIdx.x;
  if (pos >= table[0]) return;  // block-uniform

  const int lane = threadIdx.x & 31;
  const int b = threadIdx.x >> 5;
  const int* sorted = table + RouteLayout::sorted_offset();
  const int64_t expert = local_expert(routing, sorted[pos]);
  const half* gate_svh = expert_part(routing, expert, 0, 2);
  const half* up_svh = expert_part(routing, expert, 1, 2);
  const half* down_suh = expert_part(routing, expert, 2, 1);
  const float* gate = gate_up + pos * 2 * kIntermediate;
  const float* up = gate + kIntermediate;

  float g[4];
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 128 * b + lane + 32 * i;
    g[i] = gate[col];
    u[i] = up[col];
  }
  hadamard128_warp(g, lane);
  hadamard128_warp(u, lane);

  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 128 * b + lane + 32 * i;
    v[i] = swiglu_down_input(g[i], u[i], svh_out_sign(gate_svh[col]),
                             svh_out_sign(up_svh[col]),
                             __half2float(down_suh[col]));
  }
  hadamard128_warp(v, lane);
  unsigned char* q8 = operand + pos * kRowBytes;

  if constexpr (kBlock) {
    float bp = lane_peak(v);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      bp = fmaxf(bp, __shfl_xor_sync(0xffffffffu, bp, d));
    const float amax = fmaxf(bp, 1e-8f);
    const float qs = 127.0f / amax;
    int bsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(v[i], qs);
      bsum += q;
      q8[128 * b + lane + 32 * i] = uint8_t(int8_t(q));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) {
      float* meta = reinterpret_cast<float*>(q8 + kIntermediate);
      meta[b] = amax / 127.0f;
      meta[kBlocks + b] = static_cast<float>(bsum);
    }
  } else {
    const float peak = block_peak<kBlocks>(lane_peak(v), lane, b);
    const float amax = fmaxf(peak, 1e-8f);
    const float qs = 127.0f / amax;
    int rsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(v[i], qs);
      rsum += q;
      q8[128 * b + lane + 32 * i] = uint8_t(int8_t(q));
    }
    rsum = block_isum<kBlocks>(rsum, lane, b);
    if (threadIdx.x == 0) {
      *reinterpret_cast<float*>(q8 + kIntermediate) = static_cast<float>(rsum);
      unscale[pos * 3 + 2] = amax / 127.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Combine: H128 inverse output rotation + out_signs + weighted route sum.
//    - combine_route (decode): 1 warp per route, FP32 FMA in route order.
//    - combine (prefill): 1 warp per (token, 512-col span), FP64 sum.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32 * kTopK)
    combine_route(const float* down, const float* weights, Routing routing,
                  const int* table, int64_t assignments, int64_t rows,
                  __nv_bfloat16* out) {
  constexpr int kBlocks = kHidden / 128;
  __shared__ float value[kTopK][4][32];
  __shared__ float wts[kTopK];
  __shared__ int alive[kTopK];
  const int64_t task = blockIdx.x;
  if (task >= rows * kBlocks) return;  // block-uniform

  const int lane = threadIdx.x & 31;
  const int route_idx = threadIdx.x >> 5;
  const int64_t row = task / kBlocks;
  const int base = static_cast<int>(task % kBlocks) * 128 + lane;
  const int* position = table + RouteLayout::position_offset(assignments);
  const int64_t assignment = row * kTopK + route_idx;
  const int pos = position[assignment];
  const bool live = pos >= 0;

  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (live) {
    const half* svh =
        expert_part(routing, local_expert(routing, assignment), 2, 2);
    const float* src = down + int64_t(pos) * kHidden + base;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = src[32 * i];
      sc[i] = svh_out_sign(svh[base + 32 * i]);
    }
  }
  hadamard128_warp(v, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    value[route_idx][i][lane] = __fmul_rn(v[i], sc[i]);
  if (lane == 0) {
    alive[route_idx] = live;
    wts[route_idx] = live ? weights[assignment] : 0.0f;
  }
  __syncthreads();
  if (route_idx != 0) return;

  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    if (alive[r]) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sum[i] = __fmaf_rn(value[r][i][lane], wts[r], sum[i]);
    }
  }
  __nv_bfloat16* dst = out + row * kHidden + base;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[32 * i] = __float2bfloat16_rn(sum[i]);
}

__global__ void __launch_bounds__(32 * kCombineWarps)
    combine_fp64(const float* down, const float* weights, Routing routing,
                 const int* table, int64_t assignments, int64_t rows,
                 __nv_bfloat16* out) {
  constexpr int kSpans = kHidden / 512;
  const int64_t task =
      int64_t(blockIdx.x) * kCombineWarps + (threadIdx.x >> 5);
  if (task >= rows * kSpans) return;  // warp-uniform

  const int lane = threadIdx.x & 31;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const int* position = table + RouteLayout::position_offset(assignments);
  const bool out_vec = aligned16(out);
  const int64_t row = task / kSpans;
  const int base = static_cast<int>(task % kSpans) * 512 + lane_col;

  double sum[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) sum[i] = 0.0;
  for (int64_t r = 0; r < routing.topk; ++r) {
    const int64_t assignment = row * routing.topk + r;
    const int pos = position[assignment];
    if (pos < 0) continue;
    const half* svh =
        expert_part(routing, local_expert(routing, assignment), 2, 2);
    const bool vec = aligned16(svh);
    const double weight = weights[assignment];
    const float* src = down + int64_t(pos) * kHidden + base;
    float v[16];
    load8(src, v);
    load8(src + 64, v + 8);
    hadamard128_group(v, lane);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float s[8];
      load8(svh + base + 64 * h, vec, s);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float value = __fmul_rn(v[8 * h + j], svh_out_sign_f(s[j]));
        sum[8 * h + j] = fma(static_cast<double>(value), weight, sum[8 * h + j]);
      }
    }
  }
  float rounded[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) rounded[i] = __double2float_rn(sum[i]);
  __nv_bfloat16* dst = out + row * kHidden + base;
  store8_bf16(dst, out_vec, rounded);
  store8_bf16(dst + 64, out_vec, rounded + 8);
}

// ---------------------------------------------------------------------------
// Host dispatch helpers.
// ---------------------------------------------------------------------------
template <bool kBlock, bool kShared>
void launch_gate_up_operand(int rot_in, const __nv_bfloat16* x,
                            const Routing& routing, const int* table,
                            int64_t rows, unsigned char* operand,
                            float* unscale, int64_t assignments,
                            cudaStream_t stream) {
  const int64_t tasks = kShared ? rows : (2 * assignments);
  TORCH_CHECK(tasks <= std::numeric_limits<int>::max(),
              "FITQ gate_up_operand grid too large");
  const unsigned int grid = static_cast<unsigned int>(tasks);
  constexpr unsigned int block = 32 * (kHidden / 512);
  switch (rot_in) {
    case 128:
      gate_up_operand<128, kBlock, kShared><<<grid, block, 0, stream>>>(
          x, routing, table, rows, operand, unscale);
      break;
    case 256:
      gate_up_operand<256, kBlock, kShared><<<grid, block, 0, stream>>>(
          x, routing, table, rows, operand, unscale);
      break;
    case 512:
      gate_up_operand<512, kBlock, kShared><<<grid, block, 0, stream>>>(
          x, routing, table, rows, operand, unscale);
      break;
    case 1024:
      gate_up_operand<1024, kBlock, kShared><<<grid, block, 0, stream>>>(
          x, routing, table, rows, operand, unscale);
      break;
    default:
      TORCH_CHECK(false, "FITQ unsupported rot_in_gu: ", rot_in);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kBlock>
void launch_down_operand(int intermediate, const Routing& routing,
                         const int* table, const float* gate_up,
                         unsigned char* operand, float* unscale,
                         int64_t assignments, cudaStream_t stream) {
  TORCH_CHECK(assignments <= std::numeric_limits<int>::max(),
              "FITQ down_operand grid too large");
  const unsigned int grid = static_cast<unsigned int>(assignments);
  switch (intermediate) {
    case 512:
      down_operand<512, kBlock><<<grid, 32 * (512 / 128), 0, stream>>>(
          routing, table, gate_up, operand, unscale);
      break;
    case 640:
      down_operand<640, kBlock><<<grid, 32 * (640 / 128), 0, stream>>>(
          routing, table, gate_up, operand, unscale);
      break;
    case 768:
      down_operand<768, kBlock><<<grid, 32 * (768 / 128), 0, stream>>>(
          routing, table, gate_up, operand, unscale);
      break;
    default:
      TORCH_CHECK(false, "FITQ unsupported intermediate_size: ", intermediate);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_gemm_by_code(Code code, int intermediate, int projs,
                         int stride_projs, bool is_decode, bool is_block,
                         const detail::GemmParams& p, int64_t max_tiles,
                         cudaStream_t stream) {
  switch (code) {
    case Code::kT2:
      detail::dispatch_gemm<Code::kT2>(intermediate, projs, stride_projs,
                                       is_decode, is_block, p, max_tiles,
                                       stream);
      return;
    case Code::kT2p5:
      detail::dispatch_gemm<Code::kT2p5>(intermediate, projs, stride_projs,
                                         is_decode, is_block, p, max_tiles,
                                         stream);
      return;
    case Code::kT3:
      detail::dispatch_gemm<Code::kT3>(intermediate, projs, stride_projs,
                                       is_decode, is_block, p, max_tiles,
                                       stream);
      return;
    case Code::kT3p5:
      detail::dispatch_gemm<Code::kT3p5>(intermediate, projs, stride_projs,
                                         is_decode, is_block, p, max_tiles,
                                         stream);
      return;
    case Code::kT4:
      detail::dispatch_gemm<Code::kT4>(intermediate, projs, stride_projs,
                                       is_decode, is_block, p, max_tiles,
                                       stream);
      return;
    case Code::kT5:
      detail::dispatch_gemm<Code::kT5>(intermediate, projs, stride_projs,
                                       is_decode, is_block, p, max_tiles,
                                       stream);
      return;
    case Code::kT6:
      detail::dispatch_gemm<Code::kT6>(intermediate, projs, stride_projs,
                                       is_decode, is_block, p, max_tiles,
                                       stream);
      return;
    default:
      TORCH_CHECK(false, "FITQ unsupported code id: ", static_cast<int>(code));
  }
}

Code parse_code(int64_t v, const char* name) {
  TORCH_CHECK(v >= 0 && v < static_cast<int64_t>(Code::kCount),
              "FITQ invalid ", name, ": ", v);
  return static_cast<Code>(v);
}

float parse_unit(double v, const char* name) {
  const float f = static_cast<float>(v);
  TORCH_CHECK(std::isfinite(f) && f > 0.0f, "FITQ invalid ", name, ": ", v);
  return f;
}

}  // namespace

int64_t abi() { return kAbiVersion; }

int64_t moe_workspace_size(int64_t max_rows, int64_t hidden_size,
                           int64_t intermediate_size, int64_t topk,
                           int64_t local_experts) {
  TORCH_CHECK(max_rows >= 0 && topk >= 0 && local_experts >= 0,
              "FITQ rows/topk/local_experts must be nonnegative");
  TORCH_CHECK(served_shape(hidden_size, intermediate_size),
              "FITQ serves hidden=5120 and intermediate in {512, 640, 768}, "
              "got (", hidden_size, ", ", intermediate_size, ")");
  if (local_experts == 0) return 0;
  const int64_t assignments = checked_mul(max_rows, topk);
  TORCH_CHECK(assignments <= std::numeric_limits<int>::max(),
              "FITQ MoE has too many routed assignments");
  return WorkspacePlan::make(assignments, hidden_size, intermediate_size)
      .float_elements();
}

void moe_out(const torch::Tensor& x, const torch::Tensor& topk_ids,
             const torch::Tensor& topk_weights,
             const torch::Tensor& packed_ptrs, const torch::Tensor& packed_meta,
             const torch::Tensor& expert_map, int64_t intermediate_size,
             int64_t gate_code, int64_t up_code, int64_t down_code,
             double gate_unit, double up_unit, double down_unit,
             int64_t rot_in_gu, int64_t act_mode, bool is_decode,
             bool shared_gu_suh, torch::Tensor& out,
             torch::Tensor& workspace) {
  TORCH_CHECK(x.is_cuda(), "FITQ x must be CUDA");
  check_tensor(x, x, at::kBFloat16, "x");
  check_integer(topk_ids, x, "topk_ids");
  check_integer(expert_map, x, "expert_map");
  check_tensor(topk_weights, x, at::kFloat, "topk_weights");
  check_tensor(packed_ptrs, x, at::kLong, "packed_ptrs");
  check_tensor(packed_meta, x, at::kLong, "packed_meta");
  check_tensor(out, x, at::kBFloat16, "out");
  check_tensor(workspace, x, at::kFloat, "workspace");

  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && topk_ids.dim() == 2 &&
                  topk_weights.dim() == 2 && expert_map.dim() == 1 &&
                  packed_ptrs.dim() == 3 && packed_meta.dim() == 3,
              "FITQ MoE tensor rank mismatch");
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t topk = topk_ids.size(1);
  const int64_t experts = packed_ptrs.size(0);
  TORCH_CHECK(served_shape(hidden, intermediate_size),
              "FITQ serves hidden=5120 and intermediate in {512, 640, 768}");
  TORCH_CHECK(topk == kTopK, "FITQ serves top_k=", kTopK, ", got ", topk);
  TORCH_CHECK(topk_ids.size(0) == rows &&
                  topk_weights.sizes() == topk_ids.sizes() &&
                  out.sizes() == x.sizes(),
              "FITQ MoE row/topk/output geometry mismatch");
  TORCH_CHECK(packed_ptrs.size(1) == 3 && packed_ptrs.size(2) == 3 &&
                  packed_meta.size(0) == experts && packed_meta.size(1) == 3 &&
                  packed_meta.size(2) == 4,
              "FITQ MoE pointer/metadata geometry mismatch");
  TORCH_CHECK(experts > 0 && experts <= kMaxExperts,
              "FITQ MoE needs 1..", kMaxExperts, " local experts");
  TORCH_CHECK(served_rot_in_gu(rot_in_gu),
              "FITQ rot_in_gu must be 128, 256, 512, or 1024, got ", rot_in_gu);
  TORCH_CHECK(act_mode == static_cast<int64_t>(ActMode::kPerRowI8) ||
                  act_mode == static_cast<int64_t>(ActMode::kPerBlock128I8),
              "FITQ act_mode must be 0 (i8) or 1 (i8b), got ", act_mode);
  const bool is_block =
      (act_mode == static_cast<int64_t>(ActMode::kPerBlock128I8));
  TORCH_CHECK(!is_decode || !is_block,
              "FITQ decode schedule requires act_mode=0 (per-row i8)");

  const Code gc = parse_code(gate_code, "gate_code");
  const Code uc = parse_code(up_code, "up_code");
  const Code dc = parse_code(down_code, "down_code");
  const float gu = parse_unit(gate_unit, "gate_unit");
  const float uu = parse_unit(up_unit, "up_unit");
  const float du = parse_unit(down_unit, "down_unit");

  const int64_t assignments = checked_mul(rows, topk);
  const WorkspacePlan plan =
      WorkspacePlan::make(assignments, hidden, intermediate_size);
  TORCH_CHECK(workspace.numel() >= plan.float_elements(),
              "FITQ MoE workspace too small: need ", plan.float_elements(),
              ", got ", workspace.numel());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
              "FITQ MoE workspace must be 16-byte aligned");
  check_mutations(
      out, workspace,
      {&x, &topk_ids, &topk_weights, &packed_ptrs, &packed_meta, &expert_map});
  if (rows == 0) return;

  const c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  unsigned char* ws = reinterpret_cast<unsigned char*>(workspace.data_ptr<float>());
  unsigned char* operand = ws;
  float* gate_up = reinterpret_cast<float*>(ws + plan.gu_out_off);
  float* down_result = reinterpret_cast<float*>(ws + plan.dn_out_off);
  float* unscale = reinterpret_cast<float*>(ws + plan.unscale_off);
  int* table = reinterpret_cast<int*>(ws + plan.table_off);

  const Routing routing{topk_ids.data_ptr(),
                        expert_map.data_ptr(),
                        packed_ptrs.data_ptr<int64_t>(),
                        expert_map.numel(),
                        experts,
                        topk,
                        topk_ids.scalar_type() == at::kLong,
                        expert_map.scalar_type() == at::kLong};

  const int tile_rows = is_decode ? 8 : 64;
  const size_t route_smem =
      static_cast<size_t>(3 * experts + 1) * sizeof(int);
  if (is_decode) {
    route<8><<<1, kRouteThreads, route_smem, stream>>>(routing, assignments,
                                                       table);
  } else {
    route<64><<<1, kRouteThreads, route_smem, stream>>>(routing, assignments,
                                                        table);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int64_t max_tiles = std::min<int64_t>(
      assignments,
      assignments / tile_rows + std::min<int64_t>(experts, assignments) + 1);
  const int inter = static_cast<int>(intermediate_size);
  const int rot = static_cast<int>(rot_in_gu);
  const __nv_bfloat16* x_ptr =
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  __nv_bfloat16* out_ptr =
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (shared_gu_suh) {
    if (is_block) {
      launch_gate_up_operand<true, true>(rot, x_ptr, routing, table, rows,
                                         operand, unscale, assignments, stream);
    } else {
      launch_gate_up_operand<false, true>(rot, x_ptr, routing, table, rows,
                                          operand, unscale, assignments,
                                          stream);
    }
  } else {
    if (is_block) {
      launch_gate_up_operand<true, false>(rot, x_ptr, routing, table, rows,
                                          operand, unscale, assignments,
                                          stream);
    } else {
      launch_gate_up_operand<false, false>(rot, x_ptr, routing, table, rows,
                                           operand, unscale, assignments,
                                           stream);
    }
  }

  detail::GemmParams p{};
  p.table = table;
  p.assignments = assignments;
  p.pointers = routing.pointers;
  p.operand = operand;
  p.unscale = unscale;
  p.out = gate_up;
  p.shared_op = shared_gu_suh;

  if (gc == uc && gu == uu) {
    p.unit = gu;
    p.first_proj = 0;
    launch_gemm_by_code(gc, inter, 2, 2, is_decode, is_block, p, max_tiles,
                        stream);
  } else {
    p.unit = gu;
    p.first_proj = 0;
    launch_gemm_by_code(gc, inter, 1, 2, is_decode, is_block, p, max_tiles,
                        stream);
    p.unit = uu;
    p.first_proj = 1;
    launch_gemm_by_code(uc, inter, 1, 2, is_decode, is_block, p, max_tiles,
                        stream);
  }

  if (is_block) {
    launch_down_operand<true>(inter, routing, table, gate_up, operand, unscale,
                              assignments, stream);
  } else {
    launch_down_operand<false>(inter, routing, table, gate_up, operand, unscale,
                               assignments, stream);
  }

  p.out = down_result;
  p.unit = du;
  p.first_proj = 2;
  p.shared_op = false;
  launch_gemm_by_code(dc, inter, 1, 1, is_decode, is_block, p, max_tiles,
                      stream);

  const float* w_ptr = topk_weights.data_ptr<float>();
  if (is_decode) {
    const int64_t tasks = rows * (kHidden / 128);
    TORCH_CHECK(tasks <= std::numeric_limits<int>::max(),
                "FITQ combine_route grid too large");
    combine_route<<<static_cast<unsigned int>(tasks), 32 * kTopK, 0, stream>>>(
        down_result, w_ptr, routing, table, assignments, rows, out_ptr);
  } else {
    const int64_t blocks =
        (rows * (kHidden / 512) + kCombineWarps - 1) / kCombineWarps;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(),
                "FITQ combine_fp64 grid too large");
    combine_fp64<<<static_cast<unsigned int>(blocks), 32 * kCombineWarps, 0,
                   stream>>>(down_result, w_ptr, routing, table, assignments,
                             rows, out_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq
