// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 normative tile decoders (FORMAT.md §6.1–§6.3, §6.7) and Sylvester
// Hadamard transforms (FORMAT.md §7.1). Zero A4NX / Q4N / EXL3 code.
#pragma once

#include "fitq_common.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace fitq {

// ---------------------------------------------------------------------------
// Shared memory load helper.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t lds32(uint32_t address) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(address));
  return v;
}

// ---------------------------------------------------------------------------
// Code-type descriptors (FORMAT.md §6.1–§6.3).
// ---------------------------------------------------------------------------
template <Code C>
struct CodeSpec;

template <>
struct CodeSpec<Code::kT2> {
  static constexpr bool kIsSplit = false;
  static constexpr int kL = 32;
  static constexpr int kS = 8;
  static constexpr int kW = 16;
  static constexpr int kBitsX2 = 4;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 32347.0f / 256.0f;
};

template <>
struct CodeSpec<Code::kT2p5> {
  static constexpr bool kIsSplit = false;
  static constexpr int kL = 32;
  static constexpr int kS = 10;
  static constexpr int kW = 20;
  static constexpr int kBitsX2 = 5;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 32347.0f / 256.0f;
};

template <>
struct CodeSpec<Code::kT3> {
  static constexpr bool kIsSplit = false;
  static constexpr int kL = 32;
  static constexpr int kS = 12;
  static constexpr int kW = 24;
  static constexpr int kBitsX2 = 6;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 32347.0f / 256.0f;
};

template <>
struct CodeSpec<Code::kT3p5> {
  static constexpr bool kIsSplit = true;
  static constexpr bool kIsQ2 = true;
  static constexpr int kL = 24;
  static constexpr int kSC = 6;
  static constexpr int kWC = 12;
  static constexpr int kF = 2;
  static constexpr uint32_t kSc = 1u;
  static constexpr uint32_t kDelta = 4u;
  static constexpr int kW = 28;
  static constexpr int kBitsX2 = 7;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 21.0f;
};

template <>
struct CodeSpec<Code::kT4> {
  static constexpr bool kIsSplit = true;
  static constexpr bool kIsQ2 = false;
  static constexpr int kL = 32;
  static constexpr int kSC = 8;
  static constexpr int kWC = 16;
  static constexpr int kF = 2;
  static constexpr uint32_t kSc = 1u;
  static constexpr uint32_t kDelta = 4u;
  static constexpr int kW = 32;
  static constexpr int kBitsX2 = 8;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 28.5f;
};

template <>
struct CodeSpec<Code::kT5> {
  static constexpr bool kIsSplit = true;
  static constexpr bool kIsQ2 = false;
  static constexpr int kL = 32;
  static constexpr int kSC = 8;
  static constexpr int kWC = 16;
  static constexpr int kF = 3;
  static constexpr uint32_t kSc = 4u;
  static constexpr uint32_t kDelta = 7u;
  static constexpr int kW = 40;
  static constexpr int kBitsX2 = 10;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 114.5f;
};

template <>
struct CodeSpec<Code::kT6> {
  static constexpr bool kIsSplit = true;
  static constexpr bool kIsQ2 = false;
  static constexpr int kL = 32;
  static constexpr int kSC = 8;
  static constexpr int kWC = 16;
  static constexpr int kF = 4;
  static constexpr uint32_t kSc = 4u;
  static constexpr uint32_t kDelta = 3u;
  static constexpr int kW = 48;
  static constexpr int kBitsX2 = 12;
  static constexpr int kTileBytes = 4 * kW;
  static constexpr float kCentre = 112.5f;
};

// ---------------------------------------------------------------------------
// FORMAT.md §6.2: unified low-bit SyAv (t2, t2p5, t3), 3 instructions / step.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t syav_k(int phase) {
  return phase == 0   ? 0x229C08B7u
         : phase == 1 ? 0x1721C301u
         : phase == 2 ? 0x1CBE79B1u
                      : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t syav_word(uint32_t state, uint32_t k) {
  const uint32_t r1 = state * k;
  return (r1 & 0x87878787u) * 0x11u + r1;
}

// ---------------------------------------------------------------------------
// FORMAT.md §6.3: unified V=4 split-trellis Q2/Q3 (t3p5, t4, t5, t6).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t split_k0(int phase) {
  return phase == 0   ? 0xA4B0A0D3u
         : phase == 1 ? 0x56A38BFBu
         : phase == 2 ? 0x67BC822Du
                      : 0xED744423u;
}

__device__ __forceinline__ uint32_t split_k1(int phase) {
  return phase == 0   ? 0xCA260199u
         : phase == 1 ? 0xE0A3BAE7u
         : phase == 2 ? 0x30541CA5u
                      : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t coarse_q2(uint32_t x, uint32_t k0) {
  const uint32_t a = x * k0;
  return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t coarse_q3(uint32_t x, uint32_t k0,
                                              uint32_t k1) {
  const uint32_t a = x * k0;
  const uint32_t b = x * k1;
  return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

// ---------------------------------------------------------------------------
// Per-lane 16x16 tile decoder matching mma.sync.m16n8k32.row.col.u8.s8.s32:
// lane l holds step t0 = l (row l>>2, cols 4*(l&3)..+3) -> a0
//          and step t1 = l+32 (row (l>>2)+8, cols 4*(l&3)..+3) -> a1.
// Specialized on kIsSplit so SyAv carries zero unused fine-stream registers.
// ---------------------------------------------------------------------------
template <Code C, bool IsSplit = CodeSpec<C>::kIsSplit>
struct TileDecoder;

// Monolithic SyAv (t2, t2p5, t3).
template <Code C>
struct TileDecoder<C, false> {
  using Spec = CodeSpec<C>;
  static_assert(Spec::kW % 2 == 0, "half-ring shift invariance");
  uint32_t fw0_0;
  uint32_t fw1_0;
  uint32_t fw0_1;
  uint32_t fw1_1;
  uint32_t k;
  int fsh;

  __device__ __forceinline__ TileDecoder(uint32_t wbase, int lane) {
    constexpr int kS = Spec::kS;
    constexpr int kW = Spec::kW;
    constexpr int kB = 64 * kS;
    constexpr int kHalf = kW >> 1;
    const int b0_raw = (lane + 1) * kS - 32;
    const int b0 = b0_raw < 0 ? b0_raw + kB : b0_raw;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < kW) ? (w0 + 1) : 0;
    const int w0_hi = (w0 + kHalf < kW) ? (w0 + kHalf) : (w0 - kHalf);
    const int w1_hi = (w1 + kHalf < kW) ? (w1 + kHalf) : (w1 - kHalf);
    fsh = b0 & 31;
    fw0_0 = wbase + 4u * static_cast<uint32_t>(w0);
    fw1_0 = wbase + 4u * static_cast<uint32_t>(w1);
    fw0_1 = wbase + 4u * static_cast<uint32_t>(w0_hi);
    fw1_1 = wbase + 4u * static_cast<uint32_t>(w1_hi);
    k = syav_k(lane & 3);
  }

  __device__ __forceinline__ void decode(uint32_t off, uint32_t& a0,
                                         uint32_t& a1) const {
    const uint32_t s0 =
        __funnelshift_l(lds32(fw1_0 + off), lds32(fw0_0 + off), fsh);
    const uint32_t s1 =
        __funnelshift_l(lds32(fw1_1 + off), lds32(fw0_1 + off), fsh);
    a0 = syav_word(s0, k);
    a1 = syav_word(s1, k);
  }
};

// Split-trellis Q2/Q3 (t3p5, t4, t5, t6).
template <Code C>
struct TileDecoder<C, true> {
  using Spec = CodeSpec<C>;
  static_assert(Spec::kWC % 2 == 0, "half-ring shift invariance");
  uint32_t fw0_0;
  uint32_t fw1_0;
  uint32_t fw0_1;
  uint32_t fw1_1;
  uint32_t fa_0;
  uint32_t fb_0;  // unused except t5 s in {6, 7}
  uint32_t k0;
  uint32_t k1;    // unused for Q2 (t3p5)
  uint32_t m_a;
  uint32_t m_b;
  int fsh;
  int sh_a;
  int sh_b;

  __device__ __forceinline__ TileDecoder(uint32_t wbase, int lane) {
    constexpr int kSC = Spec::kSC;
    constexpr int kWC = Spec::kWC;
    constexpr int kBC = 64 * kSC;
    constexpr int kHalf = kWC >> 1;
    const int b0_raw = (lane + 1) * kSC - Spec::kL;
    const int b0 = b0_raw < 0 ? b0_raw + kBC : b0_raw;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < kWC) ? (w0 + 1) : 0;
    const int w0_hi = (w0 + kHalf < kWC) ? (w0 + kHalf) : (w0 - kHalf);
    const int w1_hi = (w1 + kHalf < kWC) ? (w1 + kHalf) : (w1 - kHalf);
    fsh = b0 & 31;
    fw0_0 = wbase + 4u * static_cast<uint32_t>(w0);
    fw1_0 = wbase + 4u * static_cast<uint32_t>(w1);
    fw0_1 = wbase + 4u * static_cast<uint32_t>(w0_hi);
    fw1_1 = wbase + 4u * static_cast<uint32_t>(w1_hi);
    k0 = split_k0(lane & 3);
    k1 = Spec::kIsQ2 ? 0u : split_k1(lane & 3);

    const uint32_t wf_base = wbase + 4u * static_cast<uint32_t>(kWC);
    if constexpr (Spec::kF == 2) {
      fa_0 = wf_base + 4u * static_cast<uint32_t>(lane >> 2);
      fb_0 = fa_0;
      sh_a = 2 * (lane & 3);
      sh_b = 0;
      m_a = 0x03030303u;
      m_b = 0u;
    } else if constexpr (Spec::kF == 3) {
      const int g0 = lane >> 3;
      const int s = lane & 7;
      const int idx_a = (s < 6) ? (s >> 1) : (s - 6);
      const int idx_b = (s < 6) ? idx_a : (s - 5);
      fa_0 = wf_base + 4u * static_cast<uint32_t>(3 * g0 + idx_a);
      fb_0 = wf_base + 4u * static_cast<uint32_t>(3 * g0 + idx_b);
      sh_a = (s < 6) ? ((s & 1) ? 3 : 0) : s;
      sh_b = (s == 6) ? 4 : ((s == 7) ? 5 : 0);
      m_a = (s < 6) ? 0x07070707u : ((s == 6) ? 0x03030303u : 0x01010101u);
      m_b = (s == 6) ? 0x04040404u : ((s == 7) ? 0x06060606u : 0u);
    } else {
      static_assert(Spec::kF == 4, "supported fine bit widths: 2, 3, 4");
      fa_0 = wf_base + 4u * static_cast<uint32_t>(lane >> 1);
      fb_0 = fa_0;
      sh_a = 4 * (lane & 1);
      sh_b = 0;
      m_a = 0x0F0F0F0Fu;
      m_b = 0u;
    }
  }

  __device__ __forceinline__ uint32_t fine_word(uint32_t off,
                                                uint32_t half_delta) const {
    if constexpr (Spec::kF == 3) {
      uint32_t fv = (lds32(fa_0 + off + half_delta) >> sh_a) & m_a;
      if (m_b != 0u) {
        fv |= (lds32(fb_0 + off + half_delta) >> sh_b) & m_b;
      }
      return fv;
    } else {
      return (lds32(fa_0 + off + half_delta) >> sh_a) & m_a;
    }
  }

  __device__ __forceinline__ void decode(uint32_t off, uint32_t& a0,
                                         uint32_t& a1) const {
    constexpr int kRShift = 32 - Spec::kL;
    constexpr uint32_t kHalfFineBytes =
        Spec::kF == 2 ? 32u : (Spec::kF == 3 ? 48u : 64u);
    uint32_t x0 = __funnelshift_l(lds32(fw1_0 + off), lds32(fw0_0 + off), fsh);
    uint32_t x1 = __funnelshift_l(lds32(fw1_1 + off), lds32(fw0_1 + off), fsh);
    if constexpr (kRShift > 0) {
      x0 >>= kRShift;
      x1 >>= kRShift;
    }
    const uint32_t c0 = Spec::kIsQ2 ? coarse_q2(x0, k0) : coarse_q3(x0, k0, k1);
    const uint32_t c1 = Spec::kIsQ2 ? coarse_q2(x1, k0) : coarse_q3(x1, k0, k1);
    const uint32_t f0 = fine_word(off, 0u);
    const uint32_t f1 = fine_word(off, kHalfFineBytes);
    a0 = Spec::kSc * c0 + Spec::kDelta * f0;
    a1 = Spec::kSc * c1 + Spec::kDelta * f1;
  }
};

// ---------------------------------------------------------------------------
// svh convention: copysign(fp16(s_row), out_signs).
//   - pre-H128 rotated-basis row scale: fabsf(__half2float(svh))
//   - post-H128 output sign:            svh_out_sign(svh) in {-1, +1}
// ---------------------------------------------------------------------------
__device__ __forceinline__ float svh_out_sign(__half h) {
  return (__half_as_ushort(h) & 0x8000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float svh_out_sign_f(float f) {
  return copysignf(1.0f, f);
}

// ---------------------------------------------------------------------------
// Sylvester Hadamard transforms (FORMAT.md §7.1):
//   H_b[i, j] = (-1)^popcount(i & j) / sqrt(b)
// ---------------------------------------------------------------------------
template <int Block>
__host__ __device__ constexpr float hadamard_scale() {
  if constexpr (Block == 128) return 0.08838834764831845f;
  else if constexpr (Block == 256) return 0.0625f;
  else if constexpr (Block == 512) return 0.04419417382415922f;
  else {
    static_assert(Block == 1024, "supported Hadamard blocks: 128, 256, 512, 1024");
    return 0.03125f;
  }
}

// H128 over one 128-value block held by a warp: lane holds lane + 32 * i.
__device__ __forceinline__ void hadamard128_warp(float (&v)[4], int lane) {
#pragma unroll
  for (int distance = 1; distance < 32; distance <<= 1) {
    const bool upper = (lane & distance) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], distance);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
#pragma unroll
  for (int distance = 1; distance < 4; distance <<= 1) {
    float next[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = v[i ^ distance];
      next[i] =
          (i & distance) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = next[i];
  }
  constexpr float kScale = hadamard_scale<128>();
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], kScale);
}

// Register butterfly stage inside an 8-lane 128-value group (v[8*h + j] is
// element 64*h + 8*(lane & 7) + j).
__device__ __forceinline__ void h128_register_stage(float (&v)[16],
                                                    int distance) {
  float next[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float other = v[i ^ distance];
    next[i] = (i & distance) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = next[i];
}

// Unscaled butterfly stages 1..64 for an 8-lane group holding 128 elements.
__device__ __forceinline__ void hadamard128_group_unscaled(float (&v)[16],
                                                           int lane) {
  h128_register_stage(v, 1);
  h128_register_stage(v, 2);
  h128_register_stage(v, 4);
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) {  // element distances 8, 16, 32
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  h128_register_stage(v, 8);  // element distance 64
}

__device__ __forceinline__ void hadamard128_group(float (&v)[16], int lane) {
  hadamard128_group_unscaled(v, lane);
  constexpr float kScale = hadamard_scale<128>();
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kScale);
}

// Full gate/up input Hadamard over RotIn in {128, 256, 512, 1024} for a block
// of kBlockWarps warps (each warp holds 512 contiguous elements: 4 groups of
// 128). Distances 128 & 256 are intra-warp shuffles (XOR 8, 16); distance 512
// exchanges between adjacent warps (warp ^ 1) via `h512_smem`.
template <int RotIn, int kBlockWarps>
__device__ __forceinline__ void hadamard_rot_in_block(
    float (&v)[16], int lane, int warp,
    float (&h512_smem)[RotIn == 1024 ? kBlockWarps : 1]
                      [RotIn == 1024 ? 16 : 1]
                      [RotIn == 1024 ? 32 : 1]) {
  static_assert(RotIn == 128 || RotIn == 256 || RotIn == 512 || RotIn == 1024,
                "RotIn must be 128, 256, 512, or 1024");
  static_assert(RotIn < 1024 || (kBlockWarps % 2 == 0),
                "RotIn=1024 pairs adjacent 512-column warps");
  hadamard128_group_unscaled(v, lane);
  if constexpr (RotIn >= 256) {  // element distance 128 (lane bit 3)
    const bool upper = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], 8);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  if constexpr (RotIn >= 512) {  // element distance 256 (lane bit 4)
    const bool upper = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], 16);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  if constexpr (RotIn == 1024) {  // element distance 512 (warp bit 0)
#pragma unroll
    for (int i = 0; i < 16; ++i) h512_smem[warp][i][lane] = v[i];
    __syncthreads();
    const bool upper = (warp & 1) != 0;
    const int peer = warp ^ 1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = h512_smem[peer][i][lane];
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  constexpr float kScale = hadamard_scale<RotIn>();
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kScale);
}

}  // namespace fitq
