// SPDX-License-Identifier: Apache-2.0
// Lightweight dispatch header separating per-code GEMM translation units from
// fitq_moe_core.cu so nvcc compiles all 7 FITQ 1.0 codes in parallel.
#pragma once

#include "fitq_common.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace fitq {
namespace detail {

struct GemmParams {
  const int* table;
  int64_t assignments;
  const int64_t* pointers;       // [E, 3, 3]: (trellis, suh, svh)
  const unsigned char* operand;  // [pos * stride_projs + slot][op_row_bytes(K)]
  const float* unscale;          // [pos * 3 + proj] (used when !kBlock)
  float* out;                    // [pos * stride_projs + slot][N]
  float unit;                    // exact fp32 FORMAT.md §6.7 unit
  int first_proj;                // 0 (gate), 1 (up), or 2 (down)
  bool shared_op;                // true -> gate/up operand indexed by tok = sorted[pos] / kTopK
};

template <Code C>
void dispatch_gemm(int intermediate, int projs, int stride_projs,
                   bool is_decode, bool is_block, const GemmParams& p,
                   int64_t max_tiles, cudaStream_t stream);

}  // namespace detail
}  // namespace fitq
