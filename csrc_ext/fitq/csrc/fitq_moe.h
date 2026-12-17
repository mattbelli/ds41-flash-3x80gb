// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 sm_80 MoE extension — public host interface.
#pragma once

#include <torch/types.h>

#include <cstdint>

namespace fitq {

int64_t abi();

// Returns required workspace size in float32 elements (16-byte aligned total).
int64_t moe_workspace_size(int64_t max_rows, int64_t hidden_size,
                           int64_t intermediate_size, int64_t topk,
                           int64_t local_experts);

// Execute one FITQ 1.0 routed-expert MoE layer on sm_80 tensor cores
// (mma.sync.m16n8k32.row.col.s32.u8.s8.s32).
//
// Explicit parameters (no env-var side channel, no magic dispatch keys):
//   gate_code, up_code, down_code : Code enum values (0=t2 .. 6=t6)
//   gate_unit, up_unit, down_unit : exact fp32 FORMAT.md §6.7 unit per role
//   rot_in_gu                     : gate/up input Hadamard block (128/256/512/1024)
//   act_mode                      : 0=per-row i8, 1=per-128-block i8b (prefill only)
//   is_decode                     : true -> 8-row route tiles + FP32 combine_route
//                                   false -> 64-row route tiles + FP64 combine
//   shared_gu_suh                 : true -> all experts' gate/up share one sign_in
//                                   vector (expert 0 gate suh); stages rotated INT8
//                                   operand once per token instead of 2*top_k times.
void moe_out(const torch::Tensor& x, const torch::Tensor& topk_ids,
             const torch::Tensor& topk_weights,
             const torch::Tensor& packed_ptrs, const torch::Tensor& packed_meta,
             const torch::Tensor& expert_map, int64_t intermediate_size,
             int64_t gate_code, int64_t up_code, int64_t down_code,
             double gate_unit, double up_unit, double down_unit,
             int64_t rot_in_gu, int64_t act_mode, bool is_decode,
             bool shared_gu_suh, torch::Tensor& out, torch::Tensor& workspace);

}  // namespace fitq
