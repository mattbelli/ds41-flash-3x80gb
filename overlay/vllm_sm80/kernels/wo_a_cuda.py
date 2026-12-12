# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 CUDA ``mma.m16n8k16`` FP8 grouped ``wo_a`` decode kernel (``M <= 24``).

Ported from the production V1 ``dsv41_woa/woa.cu`` kernel (GNmac-lab, MIT)
and adapted cleanly to the V2 ``vllm_sm80`` attention pipeline:

* Inverse RoPE and FP8 tile QDQ are ALREADY fused into ``sm80_attn_fused``
  before ``wo_a``, so this kernel runs pure grouped MXFP8 W8A16 GEMM directly
  on ``x [M, G, D]`` BF16 (supporting arbitrary 16-byte-aligned row/group
  strides).
* Reads ``WoAGroupedGemmMethod``'s ``wo_a_codes`` (``[G*R, D]`` uint8 E4M3)
  and ``wo_a_scales`` (``[G*R, D/32]`` uint8 E8M0) IN PLACE with **zero extra
  VRAM** and **zero weight repacking**.
* Uses exact branchless two-FMA E4M3+E8M0 -> BF16 decode matching
  ``sm80_wo_a_grouped._SCALED_E4M3_TO_BF16_ASM`` across ALL E4M3 codes
  (including subnormals & ``-0.0``) and ALL E8M0 exponents ``0..254``.
* Extends cleanly from ``M <= 8`` (``N8=1``) to ``M <= 24`` (``N8=1, 2, 3``),
  reading the 12.58 MB weight once for all ``M`` tokens and summing split-K
  warp partials in fixed deterministic order in shared memory.

Activated by ``VLLM_DEEPSEEK_V41_FAST_WO_A=1`` (default off).
"""

from __future__ import annotations

import os

import torch
import vllm.envs as envs

MAX_M = 24

KERNEL_SRC = r"""
#include <cuda_bf16.h>
#include <cstdint>

namespace sm80_woa {

constexpr uint32_t kBiasBf16x2 = 0x7B807B80u;     // (2^120, 2^120)
constexpr uint32_t kNegZeroBf16x2 = 0x80008000u;  // (-0.0, -0.0)

__device__ __forceinline__ uint4 ld_w(const uint4* p) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_x(const uint4* p) {
  uint4 v;
  asm volatile(
      "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b,
                                               uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Natural (k0, k1, k2, k3) E4M3 bytes -> scaled BF16x2 pairs (k0, k2), (k1, k3).
// Exact for all E4M3 codes (including subnormals and -0.0) and all E8M0
// exponents e in 0..254 (scale_bf16x2 = (e << 7) * 0x00010001u).
__device__ __forceinline__ void dq4_exact(uint32_t q, uint32_t scale_bf16x2,
                                          uint32_t& lo, uint32_t& hi) {
  const uint32_t h_raw = ((q & 0x7F007F00u) >> 4) | (q & 0x80008000u);
  const uint32_t u = q << 8;
  const uint32_t l_raw = ((u & 0x7F007F00u) >> 4) | (u & 0x80008000u);
  const uint32_t l_unsc = fma_bf16x2(l_raw, kBiasBf16x2, kNegZeroBf16x2);
  const uint32_t h_unsc = fma_bf16x2(h_raw, kBiasBf16x2, kNegZeroBf16x2);
  lo = fma_bf16x2(l_unsc, scale_bf16x2, kNegZeroBf16x2);
  hi = fma_bf16x2(h_unsc, scale_bf16x2, kNegZeroBf16x2);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0,
                                         uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t comp(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// Grouped MXFP8 W8A16 GEMM for M <= 24 (N8 = ceil(M / 8) in {1, 2, 3}).
// Each 16-row output tile is split across WPT warps along K (64-element chunks)
// and reduced in shared memory in fixed warp order (0..WPT-1) -> deterministic.
template <int N8, int DEPTH>
__global__ void wo_a_decode_kernel(
    const uint4* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ x,
    int M,
    int64_t stride_xm,
    int64_t stride_xg,
    __nv_bfloat16* __restrict__ out,
    int G,
    int R,
    int D,
    int WPT) {
  extern __shared__ float red[];  // [warps][N8][4][32]
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kp = warp % WPT;
  const int ts = warp / WPT;
  const int tpb = (blockDim.x >> 5) / WPT;
  const int r = blockIdx.x * tpb + ts;
  const int ntile = (G * R) >> 4;
  const int nch = D >> 6;  // 64-element K chunks
  const int c_lo = (kp * nch) / WPT;
  const int c_hi = ((kp + 1) * nch) / WPT;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int n0 = r << 4;
  const int grp = (r < ntile) ? (n0 / R) : 0;
  const int64_t d_vec16 = static_cast<int64_t>(D) >> 4;
  const int64_t d_sc = static_cast<int64_t>(D) >> 5;

  const uint4* wp0 = W + static_cast<int64_t>(n0 + g) * d_vec16 + t;
  const uint4* wp1 = wp0 + static_cast<int64_t>(8) * d_vec16;
  const uint8_t* sp0 = S + static_cast<int64_t>(n0 + g) * d_sc + (t >> 1);
  const uint8_t* sp1 = sp0 + static_cast<int64_t>(8) * d_sc;

  const uint4* xp[N8];
  #pragma unroll
  for (int ni = 0; ni < N8; ++ni) {
    const int m = min(8 * ni + g, M - 1);
    xp[ni] = reinterpret_cast<const uint4*>(
                 x + static_cast<int64_t>(m) * stride_xm +
                 static_cast<int64_t>(grp) * stride_xg) +
             2 * t;
  }

  float acc[N8][4];
  #pragma unroll
  for (int ni = 0; ni < N8; ++ni) {
    acc[ni][0] = 0.0f;
    acc[ni][1] = 0.0f;
    acc[ni][2] = 0.0f;
    acc[ni][3] = 0.0f;
  }

  auto load_w = [&](int c, uint4 (&w)[2], uint32_t& sc0, uint32_t& sc1) {
    w[0] = ld_w(wp0 + c * 4);
    w[1] = ld_w(wp1 + c * 4);
    const uint32_t e0 = static_cast<uint32_t>(__ldg(sp0 + 2 * c));
    const uint32_t e1 = static_cast<uint32_t>(__ldg(sp1 + 2 * c));
    sc0 = (e0 << 7) * 0x00010001u;
    sc1 = (e1 << 7) * 0x00010001u;
  };

  auto compute_with_x = [&](int c, const uint4 (&wc)[2], uint32_t sc0,
                            uint32_t sc1, const uint4 (&xc)[N8][2]) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t a0, a1, a2, a3;
      dq4_exact(comp(wc[0], s), sc0, a0, a2);
      dq4_exact(comp(wc[1], s), sc1, a1, a3);
      #pragma unroll
      for (int ni = 0; ni < N8; ++ni) {
        const uint32_t X0 = comp(xc[ni][s >> 1], (s & 1) * 2);
        const uint32_t X1 = comp(xc[ni][s >> 1], (s & 1) * 2 + 1);
        const uint32_t b0 = __byte_perm(X0, X1, 0x5410);
        const uint32_t b1 = __byte_perm(X0, X1, 0x7632);
        mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
      }
    }
  };

  if (r < ntile && c_lo < c_hi) {
    if constexpr (N8 == 1 && DEPTH == 2) {
      // Pipeline both W and X for M <= 8 (zero register spill on sm_80).
      uint4 wr[2][2];
      uint4 xr[2][1][2];
      uint32_t s0r[2], s1r[2];
      #pragma unroll
      for (int dd = 0; dd < 2; ++dd) {
        if (c_lo + dd < c_hi) {
          load_w(c_lo + dd, wr[dd], s0r[dd], s1r[dd]);
          xr[dd][0][0] = ld_x(xp[0] + 8 * (c_lo + dd));
          xr[dd][0][1] = ld_x(xp[0] + 8 * (c_lo + dd) + 1);
        }
      }
      int c = c_lo;
      for (; c + 2 <= c_hi; c += 2) {
        #pragma unroll
        for (int dd = 0; dd < 2; ++dd) {
          compute_with_x(c + dd, wr[dd], s0r[dd], s1r[dd], xr[dd]);
          if (c + dd + 2 < c_hi) {
            load_w(c + dd + 2, wr[dd], s0r[dd], s1r[dd]);
            xr[dd][0][0] = ld_x(xp[0] + 8 * (c + dd + 2));
            xr[dd][0][1] = ld_x(xp[0] + 8 * (c + dd + 2) + 1);
          }
        }
      }
      #pragma unroll
      for (int dd = 0; dd < 2; ++dd) {
        if (c + dd < c_hi) {
          compute_with_x(c + dd, wr[dd], s0r[dd], s1r[dd], xr[dd]);
        }
      }
    } else {
      // Pipeline W (DEPTH=2) while streaming X from L1/L2 (keeps reg count low
      // and guarantees 0 register spills for N8=2,3!).
      uint4 wr[DEPTH][2];
      uint32_t s0r[DEPTH], s1r[DEPTH];
      #pragma unroll
      for (int dd = 0; dd < DEPTH; ++dd) {
        if (c_lo + dd < c_hi) {
          load_w(c_lo + dd, wr[dd], s0r[dd], s1r[dd]);
        }
      }
      int c = c_lo;
      for (; c + DEPTH <= c_hi; c += DEPTH) {
        #pragma unroll
        for (int dd = 0; dd < DEPTH; ++dd) {
          uint4 xc[N8][2];
          #pragma unroll
          for (int ni = 0; ni < N8; ++ni) {
            xc[ni][0] = ld_x(xp[ni] + 8 * (c + dd));
            xc[ni][1] = ld_x(xp[ni] + 8 * (c + dd) + 1);
          }
          compute_with_x(c + dd, wr[dd], s0r[dd], s1r[dd], xc);
          if (c + dd + DEPTH < c_hi) {
            load_w(c + dd + DEPTH, wr[dd], s0r[dd], s1r[dd]);
          }
        }
      }
      #pragma unroll
      for (int dd = 0; dd < DEPTH; ++dd) {
        if (c + dd < c_hi) {
          uint4 xc[N8][2];
          #pragma unroll
          for (int ni = 0; ni < N8; ++ni) {
            xc[ni][0] = ld_x(xp[ni] + 8 * (c + dd));
            xc[ni][1] = ld_x(xp[ni] + 8 * (c + dd) + 1);
          }
          compute_with_x(c + dd, wr[dd], s0r[dd], s1r[dd], xc);
        }
      }
    }
  }

  #pragma unroll
  for (int ni = 0; ni < N8; ++ni) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      red[((warp * N8 + ni) * 4 + j) * 32 + lane] = acc[ni][j];
    }
  }
  __syncthreads();
  if (kp != 0 || r >= ntile) return;

  const int n = n0 + g;
  const int64_t ldo = static_cast<int64_t>(G) * R;
  #pragma unroll
  for (int ni = 0; ni < N8; ++ni) {
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = 0; w < WPT; ++w) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] += red[(((warp + w) * N8 + ni) * 4 + j) * 32 + lane];
      }
    }
    const int m0 = 8 * ni + 2 * t;
    const int m1 = m0 + 1;
    if (m0 < M) {
      out[static_cast<int64_t>(m0) * ldo + n] = __float2bfloat16_rn(v[0]);
      out[static_cast<int64_t>(m0) * ldo + n + 8] = __float2bfloat16_rn(v[2]);
    }
    if (m1 < M) {
      out[static_cast<int64_t>(m1) * ldo + n] = __float2bfloat16_rn(v[1]);
      out[static_cast<int64_t>(m1) * ldo + n + 8] = __float2bfloat16_rn(v[3]);
    }
  }
}

}  // namespace sm80_woa
"""

BIND_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

void wo_a_decode(torch::Tensor x, torch::Tensor W, torch::Tensor S,
                 torch::Tensor out, int64_t WPT, int64_t TPB, int64_t DEPTH) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda() && S.is_cuda() && out.is_cuda(),
              "wo_a_decode requires CUDA tensors");
  TORCH_CHECK(x.dim() == 3 && x.scalar_type() == at::kBFloat16 &&
                  x.stride(2) == 1,
              "x must be [M, G, D] BF16 with unit stride on D");
  const int M = static_cast<int>(x.size(0));
  const int G = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int64_t stride_xm = x.stride(0);
  const int64_t stride_xg = x.stride(1);
  TORCH_CHECK(M >= 1 && M <= 24 && G >= 1 && D % 64 == 0,
              "wo_a_decode: unsupported M/G/D");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                  (stride_xm & 7) == 0 && (stride_xg & 7) == 0,
              "wo_a_decode: x must be 16-byte aligned");
  TORCH_CHECK(W.dim() == 2 && W.is_contiguous() && W.element_size() == 1 &&
                  W.size(1) == D && (W.size(0) % (G * 16)) == 0 &&
                  (reinterpret_cast<uintptr_t>(W.data_ptr()) & 15) == 0,
              "wo_a_decode: W must be contiguous [G*R, D] uint8");
  const int R = static_cast<int>(W.size(0)) / G;
  TORCH_CHECK(S.dim() == 2 && S.is_contiguous() && S.element_size() == 1 &&
                  S.size(0) == G * R && S.size(1) == D / 32,
              "wo_a_decode: S must be contiguous [G*R, D/32] uint8");
  TORCH_CHECK(out.dim() == 2 && out.is_contiguous() &&
                  out.scalar_type() == at::kBFloat16 && out.size(0) == M &&
                  out.size(1) == G * R,
              "wo_a_decode: out must be contiguous [M, G*R] BF16");
  TORCH_CHECK(WPT >= 1 && TPB >= 1 && WPT * TPB <= 32 &&
                  (DEPTH == 1 || DEPTH == 2),
              "wo_a_decode: invalid WPT/TPB/DEPTH");

  const at::cuda::CUDAGuard guard(x.device());
  const int n8 = (M + 7) / 8;
  const int ntile = (G * R) / 16;
  const int grid = (ntile + static_cast<int>(TPB) - 1) / static_cast<int>(TPB);
  const int threads = 32 * static_cast<int>(WPT * TPB);
  const int smem =
      static_cast<int>(WPT * TPB) * n8 * 4 * 32 * static_cast<int>(sizeof(float));
  auto st = at::cuda::getCurrentCUDAStream();

#define LAUNCH_WOA(N8_, D_)                                                    \
  sm80_woa::wo_a_decode_kernel<N8_, D_><<<grid, threads, smem, st>>>(          \
      reinterpret_cast<const uint4*>(W.data_ptr()),                            \
      reinterpret_cast<const uint8_t*>(S.data_ptr()),                          \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M, stride_xm,      \
      stride_xg, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), G, R, D,    \
      static_cast<int>(WPT))

  if (n8 == 1) {
    if (DEPTH == 2)
      LAUNCH_WOA(1, 2);
    else
      LAUNCH_WOA(1, 1);
  } else if (n8 == 2) {
    if (DEPTH == 2)
      LAUNCH_WOA(2, 2);
    else
      LAUNCH_WOA(2, 1);
  } else {
    if (DEPTH == 2)
      LAUNCH_WOA(3, 2);
    else
      LAUNCH_WOA(3, 1);
  }
#undef LAUNCH_WOA
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wo_a_decode", &wo_a_decode,
        "SM80 mma.m16n8k16 grouped MXFP8 wo_a decode GEMM (M <= 24)");
}
"""

CUDA_SRC = KERNEL_SRC + BIND_SRC

_MODULE = None


def _build_dir() -> str:
    d = os.path.abspath(os.path.join(envs.VLLM_CACHE_ROOT, "wo_a_cuda"))
    os.makedirs(d, exist_ok=True)
    return d


def load_module():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    from vllm_sm80.jit_extension import load_cuda_extension

    _MODULE = load_cuda_extension(
        "wo_a_cuda",
        CUDA_SRC,
        _build_dir(),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode", "arch=compute_80,code=sm_80"],
    )
    return _MODULE


def default_config(m: int) -> tuple[int, int, int]:
    """Return ``(WPT, TPB, DEPTH)`` tuned for A100 SM80 (110 SMs, G*R=3072).
    Phase 3E 1-GPU sweep (bench-phase3e.log) proved (8, 1, 2) fastest across
    M=6 (9.65us), M=12 (11.16us), and M=24 (16.55us)."""
    return (8, 1, 2)


def supports(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> bool:
    """Whether ``(x, weight, scale)`` can take :func:`wo_a_decode`."""
    if not (x.is_cuda and weight.is_cuda and scale.is_cuda):
        return False
    if x.dim() != 3 or x.dtype != torch.bfloat16 or x.stride(2) != 1:
        return False
    m, g, d = x.shape
    if not (0 < m <= MAX_M and g >= 1 and d % 64 == 0):
        return False
    if (x.data_ptr() & 15) != 0 or (x.stride(0) & 7) != 0 or (x.stride(1) & 7) != 0:
        return False
    if (
        weight.dim() != 2
        or not weight.is_contiguous()
        or weight.element_size() != 1
        or weight.shape[1] != d
        or weight.shape[0] % (g * 16) != 0
        or (weight.data_ptr() & 15) != 0
    ):
        return False
    if (
        scale.dim() != 2
        or not scale.is_contiguous()
        or scale.element_size() != 1
        or scale.shape != (weight.shape[0], d // 32)
    ):
        return False
    return True


def wo_a_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    wpt: int | None = None,
    tpb: int | None = None,
    depth: int | None = None,
) -> torch.Tensor:
    """Grouped MXFP8 W8A16 ``wo_a`` decode GEMM for ``1 <= M <= 24``."""
    m = x.shape[0]
    out = torch.empty(m, weight.shape[0], dtype=x.dtype, device=x.device)
    dw, dt, dd = default_config(m)
    load_module().wo_a_decode(
        x,
        weight,
        scale,
        out,
        dw if wpt is None else wpt,
        dt if tpb is None else tpb,
        dd if depth is None else depth,
    )
    return out


def decode_scaled_e4m3_cpu(
    weight_u8: torch.Tensor, scale_u8: torch.Tensor
) -> torch.Tensor:
    """Exact CPU reference for ``dq4_exact``: decodes ``[N, D]`` uint8 E4M3 +
    ``[N, D/32]`` uint8 E8M0 to ``[N, D]`` BF16 for all ``e in 0..254``."""
    assert weight_u8.dtype == torch.uint8 and scale_u8.dtype == torch.uint8
    w_i32 = weight_u8.to(torch.int32)
    raw_u16 = (((w_i32 & 0x80) << 8) | ((w_i32 & 0x7F) << 4)).to(torch.uint16)
    raw_bf16 = raw_u16.view(torch.bfloat16)
    bias_bf16 = torch.tensor(0x7B80, dtype=torch.uint16).view(torch.bfloat16)
    unscaled = (raw_bf16.float() * bias_bf16.float()).to(torch.bfloat16)
    sc_u16 = (scale_u8.to(torch.int32) << 7).to(torch.uint16).view(torch.bfloat16)
    sc_exp = sc_u16.repeat_interleave(32, dim=1)
    return (unscaled.float() * sc_exp.float()).to(torch.bfloat16)
