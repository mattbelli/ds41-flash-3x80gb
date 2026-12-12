# SPDX-License-Identifier: Apache-2.0
"""Deterministic data-parallel MXFP4 Marlin MoE GEMM (``_mxfix_C.so``).

Built with ``-DMXFIX_DP`` so every output tile is computed by one threadblock
over the whole K range, eliminating cross-block split-K (stream-K) reduction
nondeterminism on Ampere (sm_80).

Switch: ``DSV41_MXFP4_DET=1`` (optional ``DSV41_MXFP4_DET_MIN_M``, default 0).
"""
from __future__ import annotations

import os

import torch

LIB = os.environ.get("MXFIX_LIB", "/opt/vllm-ampere-next/lib/_mxfix_C.so")
_loaded = False
STATS = {"det": 0, "fallback": 0}


def enabled() -> bool:
    return os.environ.get("DSV41_MXFP4_DET", "0") == "1"


def min_m() -> int:
    return int(os.environ.get("DSV41_MXFP4_DET_MIN_M", "0"))


def _load() -> None:
    global _loaded
    if not _loaded:
        torch.ops.load_library(LIB)
        _loaded = True


def covered(input: torch.Tensor, b_q_type, size_m: int, b_qzeros) -> bool:
    from vllm.scalar_type import scalar_types

    return (
        enabled()
        and size_m > min_m()
        and input.dtype == torch.bfloat16
        and b_qzeros is None
        and b_q_type.id == scalar_types.float4_e2m1f.id
    )


def gemm(
    input,
    output,
    b_qweight,
    b_bias,
    b_scales,
    global_scale,
    b_qzeros,
    workspace,
    sorted_token_ids,
    expert_ids,
    num_tokens_past_padded,
    topk_weights,
    moe_block_size,
    top_k,
    mul_topk_weights,
    b_q_type,
    size_m,
    size_n,
    size_k,
    use_atomic_add,
    use_fp32_reduce,
    is_zp_float,
    thread_k=-1,
    thread_n=-1,
    blocks_per_sm=-1,
):
    _load()
    STATS["det"] += 1
    return torch.ops._mxfix_C.moe_wna16_marlin_gemm(
        input,
        output,
        b_qweight,
        b_bias,
        b_scales,
        global_scale,
        b_qzeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_past_padded,
        topk_weights,
        moe_block_size,
        top_k,
        mul_topk_weights,
        b_q_type.id,
        size_m,
        size_n,
        size_k,
        False,
        use_fp32_reduce,
        is_zp_float,
        thread_k,
        thread_n,
        blocks_per_sm,
    )
