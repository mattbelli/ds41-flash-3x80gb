// SPDX-License-Identifier: Apache-2.0
// PyTorch operator registration for _fitq_sm80_C (FITQ 1.0 sm_80 MoE kernels).
#include "fitq_moe.h"

#include <torch/library.h>
#include <torch/types.h>

TORCH_LIBRARY(_fitq_sm80_C, m) {
  m.def("abi() -> int", &fitq::abi);
  m.def(
      "moe_workspace_size(int max_rows, int hidden_size, "
      "int intermediate_size, int topk, int local_experts) -> int",
      &fitq::moe_workspace_size);
  m.def(
      "moe_out(Tensor x, Tensor topk_ids, Tensor topk_weights, "
      "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
      "int intermediate_size, int gate_code, int up_code, int down_code, "
      "float gate_unit, float up_unit, float down_unit, "
      "int rot_in_gu, int act_mode, bool is_decode, bool shared_gu_suh, "
      "Tensor(a!) out, Tensor(b!) workspace) -> ()");
}

TORCH_LIBRARY_IMPL(_fitq_sm80_C, CUDA, m) {
  m.impl("moe_out", &fitq::moe_out);
}
