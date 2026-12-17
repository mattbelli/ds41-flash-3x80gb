// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 sm_80 MoE extension — shared types, checked workspace math, and
// tensor validation helpers.
#pragma once

#include <ATen/MemoryOverlap.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace fitq {

constexpr int kHidden = 5120;
constexpr int kTopK = 6;
constexpr float kSwigluLimit = 10.0f;
constexpr int64_t kMaxExperts = 4096;
constexpr int64_t kAbiVersion = 2;

// Explicit FITQ 1.0 code-type dispatch IDs (mapped from FORMAT.md §6.1 names;
// never stored on disk).
enum class Code : int64_t {
  kT2 = 0,
  kT2p5 = 1,
  kT3 = 2,
  kT3p5 = 3,
  kT4 = 4,
  kT5 = 5,
  kT6 = 6,
  kCount = 7,
};

// Activation quantization mode (passed explicitly; no hidden env-var channel).
enum class ActMode : int64_t {
  kPerRowI8 = 0,       // FORMAT.md §9.2 per-row symmetric INT8
  kPerBlock128I8 = 1,  // per-128-element rotated-block symmetric INT8
};

// Routing table written by route() into the workspace tail:
//   [0] local assignment count, [1] route tile count, [2..3] reserved,
//   sorted[A]: local assignment ids grouped by local expert,
//   tiles[A] (16-byte aligned): {expert, first_sorted_pos, rows, 0},
//   position[A]: sorted position of each assignment (-1 if not local).
struct RouteLayout {
  static constexpr int64_t kHeader = 4;
  __host__ __device__ static constexpr int64_t sorted_offset() {
    return kHeader;
  }
  __host__ __device__ static constexpr int64_t tiles_offset(
      int64_t assignments) {
    return kHeader + (assignments + 3) / 4 * 4;
  }
  __host__ __device__ static constexpr int64_t position_offset(
      int64_t assignments) {
    return tiles_offset(assignments) + 4 * assignments;
  }
  __host__ __device__ static constexpr int64_t ints(int64_t assignments) {
    return position_offset(assignments) + assignments;
  }
};

__host__ __device__ constexpr int64_t align16(int64_t n) {
  return (n + 15) & ~int64_t(15);
}

// One quantized INT8 operand row in the workspace:
//   [0, K):                         int8_t q8[K] (linear k order)
//   [K, K + 4):                     float rsum (ActMode::kPerRowI8)
//   [K, K + 4*(K/128)):             float bscale[K/128] (kPerBlock128I8)
//   [K + 4*(K/128), K + 8*(K/128)): float bsum[K/128] (kPerBlock128I8)
__host__ __device__ constexpr int64_t op_row_bytes(int64_t k) {
  return align16(k + (k / 128) * 8);
}

inline int64_t checked_add(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b,
              "FITQ workspace size overflow");
  return a + b;
}

inline int64_t checked_mul(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 &&
                  (b == 0 || a <= std::numeric_limits<int64_t>::max() / b),
              "FITQ workspace size overflow");
  return a * b;
}

inline bool served_shape(int64_t hidden, int64_t intermediate) {
  return hidden == kHidden &&
         (intermediate == 512 || intermediate == 640 || intermediate == 768);
}

inline bool served_rot_in_gu(int64_t rot_in) {
  return rot_in == 128 || rot_in == 256 || rot_in == 512 || rot_in == 1024;
}

// Single source of truth for workspace byte offsets and total float count.
// Lifetime overlap (all stages run sequentially on one CUDA stream):
//   1. gate_up_operand writes gu_op  [0, gu_op_bytes)
//   2. gate_up_gemm    reads  gu_op, writes gu_out [gu_op_bytes, gu_op_bytes + gu_out_bytes)
//   3. down_operand    reads  gu_out, writes dn_op [0, dn_op_bytes)  (dn_op_bytes < gu_op_bytes)
//   4. down_gemm       reads  dn_op, writes dn_out [dn_op_bytes, dn_op_bytes + dn_out_bytes)
//   5. combine         reads  dn_out, writes out
struct WorkspacePlan {
  int64_t gu_op_bytes;
  int64_t gu_out_off;
  int64_t dn_op_bytes;
  int64_t dn_out_off;
  int64_t unscale_off;
  int64_t table_off;
  int64_t total_bytes;

  static WorkspacePlan make(int64_t assignments, int64_t hidden,
                            int64_t intermediate) {
    const int64_t gu_row = op_row_bytes(hidden);
    const int64_t dn_row = op_row_bytes(intermediate);
    const int64_t gu_op = align16(checked_mul(checked_mul(assignments, 2), gu_row));
    const int64_t gu_out = align16(checked_mul(checked_mul(assignments, 2), intermediate * 4));
    const int64_t dn_op = align16(checked_mul(assignments, dn_row));
    const int64_t dn_out = align16(checked_mul(assignments, hidden * 4));
    const int64_t scratch = std::max(checked_add(gu_op, gu_out),
                                     checked_add(dn_op, dn_out));
    const int64_t unscale = align16(checked_mul(checked_mul(assignments, 3), 4));
    const int64_t table = align16(checked_mul(RouteLayout::ints(assignments), 4));
    const int64_t total = checked_add(checked_add(scratch, unscale), table);
    return WorkspacePlan{gu_op, gu_op, dn_op, dn_op, scratch,
                         checked_add(scratch, unscale), total};
  }

  int64_t float_elements() const {
    return (total_bytes + 3) / 4;
  }
};

inline void check_tensor(const torch::Tensor& t, const torch::Tensor& x,
                         at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device(), name,
              " must be on the input CUDA device");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline void check_integer(const torch::Tensor& t, const torch::Tensor& x,
                          const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              name, " must have int32 or int64 dtype");
  check_tensor(t, x, t.scalar_type(), name);
}

inline void check_mutations(
    const torch::Tensor& out, const torch::Tensor& workspace,
    std::initializer_list<const torch::Tensor*> inputs) {
  at::assert_no_internal_overlap(out);
  at::assert_no_internal_overlap(workspace);
  at::assert_no_overlap(out, workspace);
  for (const auto& input : inputs) {
    at::assert_no_overlap(out, *input);
    at::assert_no_overlap(workspace, *input);
  }
}

}  // namespace fitq
