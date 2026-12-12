# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast SM80 dequantizer for `mxfp8_gemv`-packed 1 B/param weights.

`vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.gemv.pack_weight`
reorders an `[N, K]` MXFP8 E4M3 weight into `[N/16, K/32, 512]` (uint8, 1.0
B/param) and condenses its 32x32 UE8M0 scales into `[N/32, K/32]` int32 BF16x2
factors `2^(s - 7)` (0.0039 B/param).

During decode (`M <= DSV41_FP8_GEMV_MAX_M`), `mxfp8_gemv` reads that single
packed copy directly at peak HBM bandwidth. During prefill (`M > max_m`), this
module dequantizes the packed copy (or a 32-row-aligned slice of it, capped at
<= 32 MiB BF16 scratch) directly into BF16 `[M_chunk, K]` using the exact same
`fma.rn.bf16x2` decode formula as `mxfp8_gemv`, then runs cuBLAS BF16 GEMM —
keeping total persistent dense MXFP8 storage strictly at ~1.004 B/param with
zero duplicate Marlin or BF16 weights.
"""

from __future__ import annotations

import os

import torch
import vllm.envs as envs

KERNEL_SRC = r"""
#include <cuda_bf16.h>
#include <cstdint>

namespace mxfp8dq {

constexpr uint32_t kNegZeroBf16x2 = 0x80008000u;

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode_pairs(uint32_t word, uint32_t scale,
                                             uint32_t& even_out,
                                             uint32_t& odd_out) {
  uint32_t even = ((word << 8) & 0x80008000u) | ((word << 4) & 0x07F007F0u);
  uint32_t odd  = (word & 0x80008000u)        | ((word >> 4) & 0x07F007F0u);
  even_out = fma_bf16x2(even, scale, kNegZeroBf16x2);
  odd_out  = fma_bf16x2(odd,  scale, kNegZeroBf16x2);
}

// One warp (32 lanes) unpacks one 16x32 (512-byte) packed block into two
// 8x32 BF16 tiles of `out [N, K]`.
// Packed layout per block: [g=0..7, q=0..3, w=0..3, c=0..1, h=0..1] (uint8)
// where lane = g * 4 + q reads 16 consecutive bytes (4 words, 100% coalesced)
// and writes 16 consecutive bytes (8 BF16s) to row (tile*16 + g) and 16 bytes
// to row (tile*16 + g + 8) at col (group*32 + q*8).
__global__ void __launch_bounds__(256, 2)
dequant_packed_bf16_kernel(const uint4* __restrict__ packed,
                           const uint32_t* __restrict__ factors,
                           uint4* __restrict__ out,
                           int n_tiles, int k_groups) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = n_tiles * k_groups;
  const int warp_stride = (gridDim.x * blockDim.x) >> 5;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int k_vec4 = k_groups << 2;  // K / 8 (uint4s per row of BF16 out)

  for (int blk = warp_global; blk < total_warps; blk += warp_stride) {
    const int tile = blk / k_groups;
    const int group = blk - tile * k_groups;
    const uint4 raw = packed[(static_cast<int64_t>(blk) << 5) + lane];
    const uint32_t scale =
        factors[static_cast<int64_t>(tile >> 1) * k_groups + group];

    uint4 lo, hi;
    decode_pairs(raw.x, scale, lo.x, hi.x);
    decode_pairs(raw.y, scale, lo.y, hi.y);
    decode_pairs(raw.z, scale, lo.z, hi.z);
    decode_pairs(raw.w, scale, lo.w, hi.w);

    const int64_t row_lo = static_cast<int64_t>(tile * 16 + g);
    const int64_t col_vec = static_cast<int64_t>(group * 4 + q);
    out[row_lo * k_vec4 + col_vec] = lo;
    out[(row_lo + 8) * k_vec4 + col_vec] = hi;
  }
}

}  // namespace mxfp8dq
"""

BIND_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void dequant_packed_bf16(torch::Tensor packed, torch::Tensor factors,
                         torch::Tensor out) {
  TORCH_CHECK(packed.is_cuda() && factors.is_cuda() && out.is_cuda(),
              "dequant_packed_bf16 requires CUDA tensors");
  TORCH_CHECK(packed.dtype() == at::kByte && packed.is_contiguous());
  TORCH_CHECK(factors.dtype() == at::kInt && factors.is_contiguous());
  TORCH_CHECK(out.dtype() == at::kBFloat16 && out.is_contiguous());
  TORCH_CHECK(packed.dim() == 3 && packed.size(2) == 512);
  const int n_tiles = static_cast<int>(packed.size(0));
  const int k_groups = static_cast<int>(packed.size(1));
  TORCH_CHECK(n_tiles % 2 == 0 && n_tiles > 0 && k_groups > 0);
  TORCH_CHECK(factors.dim() == 2 && factors.size(0) == n_tiles / 2 &&
              factors.size(1) == k_groups);
  TORCH_CHECK(out.dim() == 2 && out.size(0) == n_tiles * 16 &&
              out.size(1) == k_groups * 32);

  constexpr int kThreads = 256;
  constexpr int kWarpsPerBlock = kThreads / 32;
  const int total_warps = n_tiles * k_groups;
  int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (blocks > 65535) blocks = 65535;
  mxfp8dq::dequant_packed_bf16_kernel<<<blocks, kThreads, 0,
                                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(packed.data_ptr()),
      reinterpret_cast<const uint32_t*>(factors.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      n_tiles, k_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant_packed_bf16", &dequant_packed_bf16,
        "Unpack mxfp8_gemv packed 1 B/param weights directly to BF16");
}
"""

CUDA_SRC = KERNEL_SRC + BIND_SRC

_MODULE = None


def _build_dir() -> str:
    d = os.path.abspath(os.path.join(envs.VLLM_CACHE_ROOT, "mxfp8_packed_dequant"))
    os.makedirs(d, exist_ok=True)
    return d


def load_module():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    from vllm_sm80.jit_extension import load_cuda_extension

    _MODULE = load_cuda_extension(
        "mxfp8_packed_dequant",
        CUDA_SRC,
        _build_dir(),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode", "arch=compute_80,code=sm_80"],
    )
    return _MODULE


def unpack_packed_mxfp8_to_raw(
    packed: torch.Tensor, factors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inverse of `gemv.pack_weight` (CPU or CUDA): returns
    `(weight_fp8 [N, K] float8_e4m3fn, scales_u8 [N // 32, K // 32] uint8)`."""
    assert packed.ndim == 3 and packed.shape[2] == 512 and packed.dtype == torch.uint8
    n_tiles, k_groups, _ = packed.shape
    assert n_tiles % 2 == 0
    n, k = n_tiles * 16, k_groups * 32
    assert factors.shape == (n_tiles // 2, k_groups) and factors.dtype == torch.int32
    raw_u8 = (
        packed.contiguous()
        .view(n_tiles, k_groups, 8, 4, 4, 2, 2)
        .permute(0, 6, 2, 1, 3, 4, 5)
        .contiguous()
        .view(n, k)
    )
    scales_u8 = (((factors & 0xFFFF) >> 7) - 120).to(torch.uint8).contiguous()
    return raw_u8.view(torch.float8_e4m3fn), scales_u8


def dequant_packed_mxfp8_to_bf16_cpu(
    packed: torch.Tensor, factors: torch.Tensor
) -> torch.Tensor:
    """Exact reference dequantization of `pack_weight` tensors to BF16 `[N, K]`
    matching `fma.rn.bf16x2` bit-placement decode in `mxfp8_gemv`."""
    raw_fp8, scales_u8 = unpack_packed_mxfp8_to_raw(packed, factors)
    n, k = raw_fp8.shape
    raw_u16 = raw_fp8.view(torch.uint8).to(torch.int32)
    # Place E4M3 s|eeee|mmm into BF16 s|0000eeee|mmm0000 (= value * 2^-120).
    placed_bf16 = (
        ((raw_u16 & 0x80) << 8) | ((raw_u16 & 0x7F) << 4)
    ).to(torch.uint16).view(torch.bfloat16)
    # Multiply by factor 2^(s - 7) = BF16((s + 120) << 7) in FP32 -> BF16 (exact).
    fac_u16 = ((scales_u8.to(torch.int32) + 120) << 7).to(torch.uint16).view(torch.bfloat16)
    fac_exp = (
        fac_u16.repeat_interleave(32, dim=0)
        .repeat_interleave(32, dim=1)
    )
    out = (placed_bf16.float() * fac_exp.float()).to(torch.bfloat16)
    return out.contiguous()


def dequant_packed_mxfp8_to_bf16(
    packed: torch.Tensor,
    factors: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize `pack_weight` `[N/16, K/32, 512]` uint8 + `[N/32, K/32]` int32
    into BF16 `[N, K]` (CUDA fast kernel on GPU, exact reference on CPU)."""
    n = packed.shape[0] * 16
    k = packed.shape[1] * 32
    if packed.is_cuda:
        if out is None:
            out = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        load_module().dequant_packed_bf16(
            packed.contiguous(), factors.contiguous(), out
        )
        return out
    res = dequant_packed_mxfp8_to_bf16_cpu(packed, factors)
    if out is not None:
        out.copy_(res)
        return out
    return res
