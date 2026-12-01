"""mxfix_op.py - deterministic MXFP4 Marlin MoE GEMM (2026-11-25). torch.ops._mxfix_C.moe_wna16_marlin_gemm is vLLM's
Marlin MoE kernel (upstream c62590e0 source, bf16 x MXFP4 only) built with -DMXFIX_DP: every output tile is computed by
one threadblock over the whole K range, so no split-K (stream-K) reduction runs and the result does not depend on the
partition (vLLM's build adds a tile's K slices in a run-dependent order: 1-ulp differences at prefill sizes).
Switch: DSV41_MXFP4_DET=1 (engine env). DSV41_MXFP4_DET_MIN_M (default 0): use it only above this many tokens.
Anything the build does not cover (act-order, INT8/FP8 activations, other weight types) falls back to vLLM's op."""
import os
import torch

LIB = os.environ.get("MXFIX_LIB", "/opt/mxfix/_mxfix_C.so")
ON = os.environ.get("DSV41_MXFP4_DET", "0") == "1"
MIN_M = int(os.environ.get("DSV41_MXFP4_DET_MIN_M", "0"))
_loaded = False
STATS = {"det": 0, "fallback": 0}


def _load():
    global _loaded
    if not _loaded:
        torch.ops.load_library(LIB)
        _loaded = True


def covered(input, a_scales, g_idx, perm, is_k_full, b_q_type, size_m, b_qzeros) -> bool:
    from vllm.scalar_type import scalar_types
    return (ON and size_m > MIN_M and input.dtype == torch.bfloat16 and a_scales is None and b_qzeros is None
            and (g_idx is None or g_idx.numel() == 0) and (perm is None or perm.numel() == 0) and bool(is_k_full)
            and b_q_type.id == scalar_types.float4_e2m1f.id)


def gemm(input, output, b_qweight, b_bias, b_scales, global_scale, b_qzeros, workspace, sorted_token_ids, expert_ids,
         num_tokens_past_padded, topk_weights, moe_block_size, top_k, mul_topk_weights, b_q_type, size_m, size_n, size_k,
         use_atomic_add, use_fp32_reduce, is_zp_float, thread_k=-1, thread_n=-1, blocks_per_sm=-1):
    _load()
    STATS["det"] += 1
    return torch.ops._mxfix_C.moe_wna16_marlin_gemm(
        input, output, b_qweight, b_bias, b_scales, global_scale, b_qzeros, workspace, sorted_token_ids, expert_ids,
        num_tokens_past_padded, topk_weights, moe_block_size, top_k, mul_topk_weights, b_q_type.id, size_m, size_n, size_k,
        False, use_fp32_reduce, is_zp_float, thread_k, thread_n, blocks_per_sm)
