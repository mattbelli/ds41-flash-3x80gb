#!/usr/bin/env python3
"""patch_moe_prefill_fitq.py <in_moe_prefill.cu> <out_moe_prefill.cu>

Adds Codebook = 5 (FITQ 1.0 SyAv: V=4, L=32 tail-biting, t2p5 kS=10 / t3 kS=12)
alongside Codebook = 4 (A4NX Q4N-X) for DeepSeek-V4.1 Flash TP3 (5120 / 768, top-6).

Keys:
  261 = 256 + 5          : FITQ SyAv uniform 2.5 bpw (t2p5)
  262 = 256 + 6          : FITQ SyAv uniform 3.0 bpw (t3)
  357 = 256 + 5 + 16 * 6 : FITQ SyAv split 2.5d3.0 (gate/up t2p5, down t3)

Output scale + sign packing (0 extra tensors, 0 extra VRAM):
  svh[col] = copysign(fp16(s_row[col]), out_signs[col])
    - run_tile_i8 epilogue (before H128): s_row = fabsf(__half2float(svh[col]))
    - down_operand / combine (after H128): out_sign = copysignf(1.0f, __half2float(svh[col]))
"""
from __future__ import annotations

import sys
from pathlib import Path

EDITS: list[tuple[str, str]] = [
    # 1. Add linear store8_i8_fitq and svh_out_factor helpers right after store8_i8
    (
        '''__device__ __forceinline__ void store8_i8(unsigned char* q8, int k0, const int* q) {
  unsigned char* blk = q8 + (k0 & ~15);
  const int half8 = (k0 >> 3) & 1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                       uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
    *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
  }
}''',
        '''__device__ __forceinline__ void store8_i8(unsigned char* q8, int k0, const int* q) {
  unsigned char* blk = q8 + (k0 & ~15);
  const int half8 = (k0 >> 3) & 1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                       uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
    *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
  }
}
// [fitq-pilot] FITQ SyAv (codebook 5): linear k order matches m16n8k32 B-fragment directly (no byte swizzle).
__device__ __forceinline__ void store8_i8_fitq(unsigned char* q8, int k0, const int* q) {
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
// [fitq-pilot] svh holds copysign(s_row, out_signs) for codebook 5: post-H128 factor is out_sign (+/-1),
// while pre-H128 rotated-basis scale is fabsf(svh).
template <int Codebook>
__device__ __forceinline__ float svh_out_factor(__half h) {
  if constexpr (Codebook == 5) {
    return (__half_as_ushort(h) & 0x8000u) ? -1.0f : 1.0f;
  } else {
    return __half2float(h);
  }
}
template <int Codebook>
__device__ __forceinline__ float svh_out_factor_f(float f) {
  if constexpr (Codebook == 5) {
    return copysignf(1.0f, f);
  } else {
    return f;
  }
}'''
    ),
    # 2. gate_up_operand (warp fused i8)
    (
        '''          for (int j = 0; j < 8; ++j) {
            q[j] = i8_quant(v[it][8 * h + j], qs);
            rsum += q[j];
          }
          store8_i8(q8, 512 * it + 64 * h + lane_col, q);''',
        '''          for (int j = 0; j < 8; ++j) {
            q[j] = i8_quant(v[it][8 * h + j], qs);
            rsum += q[j];
          }
          if constexpr (F::kCodebook == 5) store8_i8_fitq(q8, 512 * it + 64 * h + lane_col, q);
          else store8_i8(q8, 512 * it + 64 * h + lane_col, q);'''
    ),
    # 3. down_operand (640 tail + wide + fused i8)
    (
        '''          w[i] = down_input<F>(g[i], u[i], __half2float(gate_svh[col]),
                               __half2float(up_svh[col]),
                               __half2float(down_suh[col]));''',
        '''          w[i] = down_input<F>(g[i], u[i], svh_out_factor<F::kCodebook>(gate_svh[col]),
                               svh_out_factor<F::kCodebook>(up_svh[col]),
                               __half2float(down_suh[col]));'''
    ),
    (
        '''          v[b][i] = down_input<F>(g[i], u[i], __half2float(gate_svh[col]),
                                  __half2float(up_svh[col]),
                                  __half2float(down_suh[col]));''',
        '''          v[b][i] = down_input<F>(g[i], u[i], svh_out_factor<F::kCodebook>(gate_svh[col]),
                                  svh_out_factor<F::kCodebook>(up_svh[col]),
                                  __half2float(down_suh[col]));'''
    ),
    (
        '            q8[i8_byte(k)] = uint8_t(int8_t(q));',
        '            q8[F::kCodebook == 5 ? k : i8_byte(k)] = uint8_t(int8_t(q));'
    ),
    # 4. gate_up_operand_block (fused i8)
    (
        '''      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        rsum += q[j];
      }
      store8_i8(q8, 512 * it + 64 * h + lane_col, q);''',
        '''      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        rsum += q[j];
      }
      if constexpr (F::kCodebook == 5) store8_i8_fitq(q8, 512 * it + 64 * h + lane_col, q);
      else store8_i8(q8, 512 * it + 64 * h + lane_col, q);'''
    ),
    # 5. down_operand_block (svh + fused i8)
    (
        '''    v[i] = down_input<F>(g[i], u[i], __half2float(gate_svh[col]),
                         __half2float(up_svh[col]),
                         __half2float(down_suh[col]));''',
        '''    v[i] = down_input<F>(g[i], u[i], svh_out_factor<F::kCodebook>(gate_svh[col]),
                         svh_out_factor<F::kCodebook>(up_svh[col]),
                         __half2float(down_suh[col]));'''
    ),
    (
        '      q8[i8_byte(128 * b + lane + 32 * i)] = uint8_t(int8_t(q));',
        '      const int k_idx = 128 * b + lane + 32 * i;\n'
        '      q8[F::kCodebook == 5 ? k_idx : i8_byte(k_idx)] = uint8_t(int8_t(q));'
    ),
    # 6. i8_operand: add bool kFitq = false template parameter
    (
        'template <int K, bool kBlock = false>\n__global__ void __launch_bounds__(32 * kOperandWarps)\n    i8_operand(',
        'template <int K, bool kBlock = false, bool kFitq = false>\n__global__ void __launch_bounds__(32 * kOperandWarps)\n    i8_operand('
    ),
    (
        '''        __syncwarp();
        unsigned char* blk = q8 + (k0 & ~15);
        const int half8 = (k0 >> 3) & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                             uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
          *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
        }
        __syncwarp();''',
        '''        __syncwarp();
        if constexpr (kFitq) {
          store8_i8_fitq(q8, k0, q);
        } else {
          unsigned char* blk = q8 + (k0 & ~15);
          const int half8 = (k0 >> 3) & 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                               uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
            *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
          }
        }
        __syncwarp();'''
    ),
    (
        '''      __syncwarp();
      unsigned char* blk = q8 + (k0 & ~15);
      const int half8 = (k0 >> 3) & 1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                           uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
        *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
      }
      __syncwarp();''',
        '''      __syncwarp();
      if constexpr (kFitq) {
        store8_i8_fitq(q8, k0, q);
      } else {
        unsigned char* blk = q8 + (k0 & ~15);
        const int half8 = (k0 >> 3) & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint16_t v = uint16_t(uint8_t(int8_t(q[2 * j]))) |
                             uint16_t(uint16_t(uint8_t(int8_t(q[2 * j + 1]))) << 8);
          *reinterpret_cast<uint16_t*>(blk + 4 * j + 2 * half8) = v;
        }
      }
      __syncwarp();'''
    ),
    # 7. Add FITQ SyAv unpack right after q4n_nibble_sums
    (
        '''__device__ __forceinline__ uint32_t q4n_nibble_sums(uint32_t state) {
  const uint32_t p = state * 0x83DCD12Du;
  const uint32_t h = (p >> 4) & 0x0f0f0f0fu;
  uint32_t r;
  asm("mad.lo.u32 %0, %1, 0xFFFFFFF1, %2;" : "=r"(r) : "r"(h), "r"(p));
  return r;
}''',
        '''__device__ __forceinline__ uint32_t q4n_nibble_sums(uint32_t state) {
  const uint32_t p = state * 0x83DCD12Du;
  const uint32_t h = (p >> 4) & 0x0f0f0f0fu;
  uint32_t r;
  asm("mad.lo.u32 %0, %1, 0xFFFFFFF1, %2;" : "=r"(r) : "r"(h), "r"(p));
  return r;
}
// [fitq-pilot] FITQ 1.0 SyAv codebook (FORMAT.md §6.2 & §6.7): 3-instruction u8 unpack.
constexpr float kFitqSyAvCentre = 32347.0f / 256.0f;  // 126.35546875f exact
template <int BitsX2>
constexpr float fitq_syav_unit() {
  return BitsX2 == 5 ? 0.020539404824376106f : 0.02089974470436573f;
}
__device__ __forceinline__ uint32_t fitq_syav_k(int phase) {
  return phase == 0 ? 0x229C08B7u : phase == 1 ? 0x1721C301u : phase == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ uint32_t fitq_syav_word(uint32_t state, uint32_t K) {
  const uint32_t r1 = state * K;
  return (r1 & 0x87878787u) * 0x11u + r1;
}'''
    ),
    # 8. Add Ds41Fitq5 / Ds41Fitq6 / Ds41FitqMix families + keys right after kDs41XMixKey
    (
        '''using Ds41XMixFamily = Family<5120, 768, 5, 10, 64, 4, 6>;
using Ds41XMixDecodeFamily = Family<5120, 768, 5, 10, 8, 4, 6>;
constexpr int kDs41XMixKey = kQ4NXFormatOffset + 5 + 16 * 6;''',
        '''using Ds41XMixFamily = Family<5120, 768, 5, 10, 64, 4, 6>;
using Ds41XMixDecodeFamily = Family<5120, 768, 5, 10, 8, 4, 6>;
constexpr int kDs41XMixKey = kQ4NXFormatOffset + 5 + 16 * 6;
// [fitq-pilot] FITQ 1.0 SyAv (codebook 5) for DeepSeek V4.1 Flash TP3 (5120 / 768, top-6)
constexpr int kFitqFormatOffset = 256;
using Ds41Fitq5Family = Family<5120, 768, 5, 10, 64, 5>;
using Ds41Fitq5DecodeFamily = Family<5120, 768, 5, 10, 8, 5>;
using Ds41Fitq6Family = Family<5120, 768, 6, 10, 64, 5>;
using Ds41Fitq6DecodeFamily = Family<5120, 768, 6, 10, 8, 5>;
using Ds41FitqMixFamily = Family<5120, 768, 5, 10, 64, 5, 6>;
using Ds41FitqMixDecodeFamily = Family<5120, 768, 5, 10, 8, 5, 6>;
constexpr int kDs41Fitq5Key = kFitqFormatOffset + 5;            // 261
constexpr int kDs41Fitq6Key = kFitqFormatOffset + 6;            // 262
constexpr int kDs41FitqMixKey = kFitqFormatOffset + 5 + 16 * 6; // 357'''
    ),
    # 9. Update run_tile_i8 to support Codebook == 5 (FITQ SyAv) with exact tail-biting + s_row epilogue
    (
        '''template <int kG, class S, bool kBlock, class Load>
__device__ __forceinline__ void run_tile_i8(const Gemm& p, uint32_t smem,
                                            Load& load, int rows, int first,
                                            int pi, int cb) {
  static_assert(S::kCodebook == 4, "INT8 path: Q4N-X only");
  static_assert(!kBlock || (128 % kKC == 0 && S::kK % 128 == 0), "128-k blocks");
  constexpr int TPW = S::kTPW;
  using R = Q4NRing<S::kBitsX2, S::kCodebook>;''',
        '''template <int kG, class S, bool kBlock, class Load>
__device__ __forceinline__ void run_tile_i8(const Gemm& p, uint32_t smem,
                                            Load& load, int rows, int first,
                                            int pi, int cb, const __half* svh_ptr) {
  static_assert(S::kCodebook == 4 || S::kCodebook == 5, "INT8 path: Q4N-X or FITQ SyAv");
  static_assert(!kBlock || (128 % kKC == 0 && S::kK % 128 == 0), "128-k blocks");
  constexpr int TPW = S::kTPW;
  constexpr bool kFitq = (S::kCodebook == 5);
  constexpr float kCentre = kFitq ? kFitqSyAvCentre : 15.0f;
  constexpr float kUnit = kFitq ? fitq_syav_unit<S::kBitsX2>() : kQ4NAlpha;
  using R = Q4NRing<S::kBitsX2, kFitq ? 4 : S::kCodebook>;'''
    ),
    (
        '''  const int start = R::start(lane);
  const uint32_t wbase = smem + S::kStageW + TPW * warp * S::kTileBytes;
  bool zero_hi = false;
  int shift;
  uint32_t w_hi, w_lo;
  if (start < 0) {
    zero_hi = true;
    shift = start + 32;
    w_hi = w_lo = wbase;
  } else {
    const int w0 = start >> 5;
    const int w1 = w0 + 1 < R::kWords ? w0 + 1 : w0;
    shift = start & 31;
    w_hi = wbase + 4 * w0;
    w_lo = wbase + 4 * w1;
  }''',
        '''  const uint32_t wbase = smem + S::kStageW + TPW * warp * S::kTileBytes;
  bool zero_hi = false;
  int shift = 0;
  uint32_t w_hi = wbase, w_lo = wbase;
  uint32_t fw0_0_a = wbase, fw1_0_a = wbase, fw0_1_a = wbase, fw1_1_a = wbase;
  int fsh = 0;
  uint32_t syav_K = 0u;
  if constexpr (kFitq) {
    constexpr int kS = 2 * S::kBitsX2;
    constexpr int kW = 2 * kS;
    constexpr int kB = 64 * kS;
    const int b0_raw = (lane + 1) * kS - 32;
    const int b0 = b0_raw < 0 ? b0_raw + kB : b0_raw;
    const int fw0_0 = b0 >> 5;
    const int fw1_0 = (fw0_0 + 1 < kW) ? (fw0_0 + 1) : 0;
    const int fw0_1 = (fw0_0 + (kW >> 1) < kW) ? (fw0_0 + (kW >> 1)) : (fw0_0 - (kW >> 1));
    const int fw1_1 = (fw1_0 + (kW >> 1) < kW) ? (fw1_0 + (kW >> 1)) : (fw1_0 - (kW >> 1));
    fsh = b0 & 31;
    fw0_0_a = wbase + 4 * fw0_0;
    fw1_0_a = wbase + 4 * fw1_0;
    fw0_1_a = wbase + 4 * fw0_1;
    fw1_1_a = wbase + 4 * fw1_1;
    syav_K = fitq_syav_k(lane & 3);
  } else {
    const int start = R::start(lane);
    if (start < 0) {
      zero_hi = true;
      shift = start + 32;
      w_hi = w_lo = wbase;
    } else {
      const int w0 = start >> 5;
      const int w1 = w0 + 1 < R::kWords ? w0 + 1 : w0;
      shift = start & 31;
      w_hi = wbase + 4 * w0;
      w_lo = wbase + 4 * w1;
    }
  }'''
    ),
    (
        '''          const uint32_t lo = lds32(w_lo + off);
          const uint32_t hi = zero_hi ? 0u : lds32(w_hi + off);
          const uint32_t u = __funnelshift_l(lo, hi, shift);
          const uint32_t s0 = u >> (32 - R::kL);
          const uint32_t s1 = (u >> (32 - R::kL - R::kKV)) & ((1u << R::kL) - 1u);
          a[j][2 * h] = q4n_nibble_sums(s0);
          a[j][2 * h + 1] = q4n_nibble_sums(s1);''',
        '''          if constexpr (kFitq) {
            const uint32_t s0 = __funnelshift_l(lds32(fw1_0_a + off), lds32(fw0_0_a + off), fsh);
            const uint32_t s1 = __funnelshift_l(lds32(fw1_1_a + off), lds32(fw0_1_a + off), fsh);
            a[j][2 * h] = fitq_syav_word(s0, syav_K);
            a[j][2 * h + 1] = fitq_syav_word(s1, syav_K);
          } else {
            const uint32_t lo = lds32(w_lo + off);
            const uint32_t hi = zero_hi ? 0u : lds32(w_hi + off);
            const uint32_t u = __funnelshift_l(lo, hi, shift);
            const uint32_t s0 = u >> (32 - R::kL);
            const uint32_t s1 = (u >> (32 - R::kL - R::kKV)) & ((1u << R::kL) - 1u);
            a[j][2 * h] = q4n_nibble_sums(s0);
            a[j][2 * h + 1] = q4n_nibble_sums(s1);
          }'''
    ),
    (
        '            off[c] = 15.0f * __ldg(meta[g][c] + S::kK / 128 + blk);',
        '            off[c] = kCentre * __ldg(meta[g][c] + S::kK / 128 + blk);'
    ),
    (
        '''  for (int j = 0; j < TPW; ++j) {
    const int col = (cb * S::kBlockTiles + TPW * warp + j) * 16 + (lane >> 2);
#pragma unroll
    for (int g = 0; g < kG; ++g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int r = 8 * g + 2 * t + c;
        if (r < rows) {
          const int64_t pos = first + r;
          const unsigned char* orow = reinterpret_cast<const unsigned char*>(
              p.operand + pos * S::kRowHalves + int64_t(pi) * 2 * S::kK + S::kK);
          const float offset = 15.0f * *reinterpret_cast<const float*>(orow + S::kK);
          const float scale =
              __fmul_rn(p.unscale[pos * 3 + S::kFirst + pi], kQ4NAlpha);
          int64_t row = pos;
          if constexpr (S::kProjections == 1 && S::kFirst < 2)
            row = p.row_map[pos];
          float* out = p.out + (row * S::kProjections + pi) * S::kN + col;
          if constexpr (kBlock) {
            out[0] = facc[j][g][c] * scale;
            out[8] = facc[j][g][2 + c] * scale;
          } else {
            out[0] = (static_cast<float>(acc[j][g][c]) - offset) * scale;
            out[8] = (static_cast<float>(acc[j][g][2 + c]) - offset) * scale;
          }
        }
      }
    }
  }''',
        '''  for (int j = 0; j < TPW; ++j) {
    const int col = (cb * S::kBlockTiles + TPW * warp + j) * 16 + (lane >> 2);
    const float sr0 = kFitq ? fabsf(__half2float(__ldg(svh_ptr + col))) : 1.0f;
    const float sr8 = kFitq ? fabsf(__half2float(__ldg(svh_ptr + col + 8))) : 1.0f;
#pragma unroll
    for (int g = 0; g < kG; ++g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int r = 8 * g + 2 * t + c;
        if (r < rows) {
          const int64_t pos = first + r;
          const unsigned char* orow = reinterpret_cast<const unsigned char*>(
              p.operand + pos * S::kRowHalves + int64_t(pi) * 2 * S::kK + S::kK);
          const float offset = kCentre * *reinterpret_cast<const float*>(orow + S::kK);
          const float scale =
              __fmul_rn(p.unscale[pos * 3 + S::kFirst + pi], kUnit);
          const float sc0 = kFitq ? __fmul_rn(scale, sr0) : scale;
          const float sc8 = kFitq ? __fmul_rn(scale, sr8) : scale;
          int64_t row = pos;
          if constexpr (S::kProjections == 1 && S::kFirst < 2)
            row = p.row_map[pos];
          float* out = p.out + (row * S::kProjections + pi) * S::kN + col;
          if constexpr (kBlock) {
            out[0] = facc[j][g][c] * sc0;
            out[8] = facc[j][g][2 + c] * sc8;
          } else {
            out[0] = (static_cast<float>(acc[j][g][c]) - offset) * sc0;
            out[8] = (static_cast<float>(acc[j][g][2 + c]) - offset) * sc8;
          }
        }
      }
    }
  }'''
    ),
    # 10. Pass svh_ptr from gemm() to run_tile_i8 (declare before switch!)
    (
        '''  if constexpr (kI8) {
    static_assert(S::kTileRows == 64 || S::kTileRows == 8,
                  "INT8 path: prefill (64-row) and decode (8-row) tiles");
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS_I8(G)                                          \\
  case G:                                                          \\
    run_tile_i8<G, S, kPlanes == 5>(p, smem, load, rows, tile.y, pi, cb); \\
    break;''',
        '''  if constexpr (kI8) {
    static_assert(S::kTileRows == 64 || S::kTileRows == 8,
                  "INT8 path: prefill (64-row) and decode (8-row) tiles");
    const __half* svh_ptr = reinterpret_cast<const __half*>(
        p.pointers[int64_t(tile.x) * 9 + (S::kFirst + pi) * 3 + 2]);
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS_I8(G)                                          \\
  case G:                                                          \\
    run_tile_i8<G, S, kPlanes == 5>(p, smem, load, rows, tile.y, pi, cb, svh_ptr); \\
    break;'''
    ),
    # 11. Guard FP16 run_tile instantiation in gemm() when S::kCodebook == 5 (compile-time savings)
    (
        '''  } else if constexpr (S::kTileRows == 8) {
    // A decode route tile holds at most one 8-row group (route above).
    run_tile<1, S, kPlanes>(p, smem, load, rows, tile.y, pi, cb);
  } else {
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS(G)                                   \\
  case G:                                                \\
    run_tile<G, S, kPlanes>(p, smem, load, rows, tile.y, pi, cb); \\
    break;''',
        '''  } else if constexpr (S::kCodebook == 5) {
    __trap();  // FITQ SyAv runs on the INT8 path only
  } else if constexpr (S::kTileRows == 8) {
    // A decode route tile holds at most one 8-row group (route above).
    run_tile<1, S, kPlanes>(p, smem, load, rows, tile.y, pi, cb);
  } else {
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS(G)                                   \\
  case G:                                                \\
    run_tile<G, S, kPlanes>(p, smem, load, rows, tile.y, pi, cb); \\
    break;'''
    ),
    # 12. combine / combine_block / combine_route: use svh_out_factor
    (
        '          const float value = __fmul_rn(v[8 * h + j], s[j]);',
        '          const float value = __fmul_rn(v[8 * h + j], svh_out_factor_f<F::kCodebook>(s[j]));'
    ),
    (
        '        s[route][i] = __half2float(svh[base + 32 * i]);',
        '        s[route][i] = svh_out_factor<F::kCodebook>(svh[base + 32 * i]);'
    ),
    (
        '      sc[i] = __half2float(svh[base + 32 * i]);',
        '      sc[i] = svh_out_factor<F::kCodebook>(svh[base + 32 * i]);'
    ),
    # 13. prefill_one_plane: allow codebook 5 alongside codebook 4
    (
        '      TORCH_CHECK(F::kCodebook == 4, "VLLM_EXL3_Q4N_PREFILL=i8* serves Q4N-X (codebook 4) only");',
        '      TORCH_CHECK(F::kCodebook == 4 || F::kCodebook == 5, "VLLM_EXL3_Q4N_PREFILL=i8* serves Q4N-X / FITQ SyAv only");'
    ),
    # 14. run_family: enable INT8 paths for F::kCodebook == 4 || F::kCodebook == 5
    (
        '''  // Fused INT8 operands: Q4N-X prefill families in per-row INT8 mode (4).
  bool fused_i8 = false;
  if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && F::kIntermediate != 5 * 128)
    fused_i8 = prefill_one_plane<F>() == 4 && q4n_i8_fuse_enabled();
  // INT8 decode: Q4N-X decode families with the block operand kernels.
  bool i8_decode = false;
  if constexpr (F::kCodebook == 4 && F::kTileRows == 8 && decode_glue_blocks<F>())
    i8_decode = q4n_decode_i8_enabled();''',
        '''  // Fused INT8 operands: Q4N-X / FITQ SyAv prefill families in per-row INT8 mode (4).
  constexpr bool kInt8Codebook = (F::kCodebook == 4 || F::kCodebook == 5);
  bool fused_i8 = false;
  if constexpr (kInt8Codebook && F::kTileRows != 8 && F::kIntermediate != 5 * 128)
    fused_i8 = prefill_one_plane<F>() == 4 && q4n_i8_fuse_enabled();
  // INT8 decode: Q4N-X / FITQ SyAv decode families with the block operand kernels.
  bool i8_decode = false;
  if constexpr (kInt8Codebook && F::kTileRows == 8 && decode_glue_blocks<F>())
    i8_decode = q4n_decode_i8_enabled();
  if constexpr (F::kCodebook == 5) {
    if constexpr (kTileRows == 8) {
      TORCH_CHECK(i8_decode, "FITQ SyAv decode requires VLLM_EXL3_Q4N_DECODE=i8");
    } else {
      TORCH_CHECK(prefill_one_plane<F>() == 4 || prefill_one_plane<F>() == 5,
                  "FITQ SyAv prefill requires VLLM_EXL3_Q4N_PREFILL=i8 or i8b");
    }
  }'''
    ),
    (
        '''      if (i8_decode) {
        if constexpr (F::kCodebook == 4)
          gate_up_operand_block<F, true>''',
        '''      if (i8_decode) {
        if constexpr (kInt8Codebook)
          gate_up_operand_block<F, true>'''
    ),
    (
        '''    } else if (fused_i8) {
      if constexpr (F::kCodebook == 4 && F::kTileRows != 8) {''',
        '''    } else if (fused_i8) {
      if constexpr (kInt8Codebook && F::kTileRows != 8) {'''
    ),
    (
        '''      if constexpr (kTileRows == 8) {
        timer.mark("gu_operand");
        if constexpr (F::kCodebook == 4) {
          if (i8_decode) launch_i8_decode_gemm<GateUp, true>(p, max_tiles, items, stream);
          else launch_decode_gemm<GateUp, q4n_planes<F>()>(p, items, stream);
        } else {
          launch_decode_gemm<GateUp, q4n_planes<F>()>(p, items, stream);
        }
      } else {
        switch (prefill_one_plane<F>()) {
          case 1: launch_gemm<GateUp, 1>(p, items, stream); break;
          case 2: launch_gemm<GateUp, 2>(p, items, stream); break;
          case 3: launch_gemm<GateUp, 3>(p, items, stream); break;
          case 4:
            if constexpr (F::kCodebook == 4) {
              timer.mark("gu_operand");
              if (!fused_i8) {
                i8_operand<kHidden>
                    <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                        table, operand, unscale, 2, 0);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
              }
              timer.mark("gu_i8");
              launch_i8_gemm<GateUp, true>(p, max_tiles, stream);
            }
            break;
          case 5:
          case 6:
            if constexpr (F::kCodebook == 4) {
              i8_operand<kHidden, true>
                  <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                      table, operand, unscale, 2, 0);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              launch_gemm<GateUp, 5>(p, items, stream);
            }
            break;
          default: launch_gemm<GateUp>(p, items, stream); break;
        }
      }''',
        '''      if constexpr (kTileRows == 8) {
        timer.mark("gu_operand");
        if constexpr (F::kCodebook == 5) {
          launch_i8_decode_gemm<GateUp, true>(p, max_tiles, items, stream);
        } else if constexpr (F::kCodebook == 4) {
          if (i8_decode) launch_i8_decode_gemm<GateUp, true>(p, max_tiles, items, stream);
          else launch_decode_gemm<GateUp, q4n_planes<F>()>(p, items, stream);
        } else {
          launch_decode_gemm<GateUp, q4n_planes<F>()>(p, items, stream);
        }
      } else if constexpr (F::kCodebook == 5) {
        if (prefill_one_plane<F>() == 4) {
          timer.mark("gu_operand");
          if (!fused_i8) {
            i8_operand<kHidden, false, true>
                <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                    table, operand, unscale, 2, 0);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
          timer.mark("gu_i8");
          launch_i8_gemm<GateUp, true>(p, max_tiles, stream);
        } else {
          i8_operand<kHidden, true, true>
              <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                  table, operand, unscale, 2, 0);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          launch_gemm<GateUp, 5>(p, items, stream);
        }
      } else {
        switch (prefill_one_plane<F>()) {
          case 1: launch_gemm<GateUp, 1>(p, items, stream); break;
          case 2: launch_gemm<GateUp, 2>(p, items, stream); break;
          case 3: launch_gemm<GateUp, 3>(p, items, stream); break;
          case 4:
            if constexpr (F::kCodebook == 4) {
              timer.mark("gu_operand");
              if (!fused_i8) {
                i8_operand<kHidden>
                    <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                        table, operand, unscale, 2, 0);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
              }
              timer.mark("gu_i8");
              launch_i8_gemm<GateUp, true>(p, max_tiles, stream);
            }
            break;
          case 5:
          case 6:
            if constexpr (F::kCodebook == 4) {
              i8_operand<kHidden, true>
                  <<<warp_grid(2 * assignments), 32 * kOperandWarps, 0, stream>>>(
                      table, operand, unscale, 2, 0);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              launch_gemm<GateUp, 5>(p, items, stream);
            }
            break;
          default: launch_gemm<GateUp>(p, items, stream); break;
        }
      }'''
    ),
    (
        '''      if (i8_decode) {
        if constexpr (F::kCodebook == 4)
          down_operand_block<F, true>''',
        '''      if (i8_decode) {
        if constexpr (kInt8Codebook)
          down_operand_block<F, true>'''
    ),
    (
        '''    } else if (fused_i8) {
      if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && F::kIntermediate != 5 * 128) {''',
        '''    } else if (fused_i8) {
      if constexpr (kInt8Codebook && F::kTileRows != 8 && F::kIntermediate != 5 * 128) {'''
    ),
    (
        '''    if constexpr (kTileRows == 8) {
      timer.mark("down_operand");
      if constexpr (F::kCodebook == 4) {
        if (i8_decode) launch_i8_decode_gemm<Down, false>(p, max_tiles, items, stream);
        else launch_decode_gemm<Down, q4n_planes<F>()>(p, items, stream);
      } else {
        launch_decode_gemm<Down, q4n_planes<F>()>(p, items, stream);
      }
    } else {
      switch (prefill_one_plane<F>()) {
        case 1: launch_gemm<Down, 1>(p, items, stream); break;
        case 2: launch_gemm<Down, 2>(p, items, stream); break;
        case 3: launch_gemm<Down, 3>(p, items, stream); break;
        case 4:
          if constexpr (F::kCodebook == 4) {
            timer.mark("down_operand");
            if (!fused_i8) {
              i8_operand<kIntermediate>
                  <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                      table, operand, unscale, 1, 2);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            timer.mark("down_i8");
            launch_i8_gemm<Down, false>(p, max_tiles, stream);
          }
          break;
        case 5:
          if constexpr (F::kCodebook == 4) {
            i8_operand<kIntermediate, true>
                <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                    table, operand, unscale, 1, 2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            launch_gemm<Down, 5>(p, items, stream);
          }
          break;
        case 6: launch_gemm<Down, 1>(p, items, stream); break;
        default: launch_gemm<Down>(p, items, stream); break;
      }
    }''',
        '''    if constexpr (kTileRows == 8) {
      timer.mark("down_operand");
      if constexpr (F::kCodebook == 5) {
        launch_i8_decode_gemm<Down, false>(p, max_tiles, items, stream);
      } else if constexpr (F::kCodebook == 4) {
        if (i8_decode) launch_i8_decode_gemm<Down, false>(p, max_tiles, items, stream);
        else launch_decode_gemm<Down, q4n_planes<F>()>(p, items, stream);
      } else {
        launch_decode_gemm<Down, q4n_planes<F>()>(p, items, stream);
      }
    } else if constexpr (F::kCodebook == 5) {
      if (prefill_one_plane<F>() == 4) {
        timer.mark("down_operand");
        if (!fused_i8) {
          i8_operand<kIntermediate, false, true>
              <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                  table, operand, unscale, 1, 2);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        timer.mark("down_i8");
        launch_i8_gemm<Down, false>(p, max_tiles, stream);
      } else {
        i8_operand<kIntermediate, true, true>
            <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                table, operand, unscale, 1, 2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        launch_gemm<Down, 5>(p, items, stream);
      }
    } else {
      switch (prefill_one_plane<F>()) {
        case 1: launch_gemm<Down, 1>(p, items, stream); break;
        case 2: launch_gemm<Down, 2>(p, items, stream); break;
        case 3: launch_gemm<Down, 3>(p, items, stream); break;
        case 4:
          if constexpr (F::kCodebook == 4) {
            timer.mark("down_operand");
            if (!fused_i8) {
              i8_operand<kIntermediate>
                  <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                      table, operand, unscale, 1, 2);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            timer.mark("down_i8");
            launch_i8_gemm<Down, false>(p, max_tiles, stream);
          }
          break;
        case 5:
          if constexpr (F::kCodebook == 4) {
            i8_operand<kIntermediate, true>
                <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(
                    table, operand, unscale, 1, 2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            launch_gemm<Down, 5>(p, items, stream);
          }
          break;
        case 6: launch_gemm<Down, 1>(p, items, stream); break;
        default: launch_gemm<Down>(p, items, stream); break;
      }
    }'''
    ),
    # 15. Dispatch FITQ keys 261, 262, 357 in run() (prefill) and run_decode()
    (
        '''    else if (bits_x2 == kDs41XMixKey)  // [a4nx-ds41 mix]
      run_family<Ds41XMixFamily>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,
                                 local_experts, rows, topk, out, workspace, stream);
    else
      TORCH_CHECK(false, "a4nx-ds41 prefill: bits_x2 must be 6 (mul1 K3), 133 (A4NX 2.5), 134 (A4NX 3.0) or 229 (A4NX 2.5/3.0), not ",
                  bits_x2);''',
        '''    else if (bits_x2 == kDs41XMixKey)  // [a4nx-ds41 mix]
      run_family<Ds41XMixFamily>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,
                                 local_experts, rows, topk, out, workspace, stream);
    else if (bits_x2 == kDs41Fitq5Key)  // [fitq-pilot]
      run_family<Ds41Fitq5Family>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,
                                  local_experts, rows, topk, out, workspace, stream);
    else if (bits_x2 == kDs41Fitq6Key)  // [fitq-pilot]
      run_family<Ds41Fitq6Family>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,
                                  local_experts, rows, topk, out, workspace, stream);
    else if (bits_x2 == kDs41FitqMixKey)  // [fitq-pilot]
      run_family<Ds41FitqMixFamily>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,
                                    local_experts, rows, topk, out, workspace, stream);
    else
      TORCH_CHECK(false, "a4nx-ds41 prefill: bits_x2 must be 6, 133, 134, 229, 261, 262 or 357, not ",
                  bits_x2);'''
    ),
    (
        '''    else if (bits_x2 == kDs41XMixKey)  // [a4nx-ds41 mix]
      run_family<Ds41XMixDecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,
                                              metadata, local_experts, rows, topk, out, workspace, stream, nullptr);
    else
      TORCH_CHECK(false, "a4nx-ds41 decode: bits_x2 must be 6 (mul1 K3), 133 (A4NX 2.5), 134 (A4NX 3.0) or 229 (A4NX 2.5/3.0), not ",
                  bits_x2);''',
        '''    else if (bits_x2 == kDs41XMixKey)  // [a4nx-ds41 mix]
      run_family<Ds41XMixDecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,
                                              metadata, local_experts, rows, topk, out, workspace, stream, nullptr);
    else if (bits_x2 == kDs41Fitq5Key)  // [fitq-pilot]
      run_family<Ds41Fitq5DecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,
                                               metadata, local_experts, rows, topk, out, workspace, stream, nullptr);
    else if (bits_x2 == kDs41Fitq6Key)  // [fitq-pilot]
      run_family<Ds41Fitq6DecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,
                                               metadata, local_experts, rows, topk, out, workspace, stream, nullptr);
    else if (bits_x2 == kDs41FitqMixKey)  // [fitq-pilot]
      run_family<Ds41FitqMixDecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,
                                                 metadata, local_experts, rows, topk, out, workspace, stream, nullptr);
    else
      TORCH_CHECK(false, "a4nx-ds41 decode: bits_x2 must be 6, 133, 134, 229, 261, 262 or 357, not ",
                  bits_x2);'''
    ),
]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: patch_moe_prefill_fitq.py <src_moe_prefill.cu> <dst_moe_prefill.cu>")
    src = Path(sys.argv[1]).read_text()
    bad = [(i, src.count(o)) for i, (o, _) in enumerate(EDITS) if src.count(o) != 1]
    if bad:
        for i, c in bad:
            print(f"Edit #{i} matched {c} times (expected 1):\n{EDITS[i][0][:200]}\n---", file=sys.stderr)
        sys.exit(1)
    out = src
    for o, n in EDITS:
        out = out.replace(o, n, 1)
    Path(sys.argv[2]).write_text(out)
    print(f"PATCHED_MOE_PREFILL_OK ({len(EDITS)} edits -> {sys.argv[2]})")


if __name__ == "__main__":
    main()
