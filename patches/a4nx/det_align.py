# [a4nx-ds41] Task 6: a deterministic moe_align_block_size for the Marlin (MXFP4 source) MoE layers 25 / 26.
#
# Why: P1 is not bit-exact run to run, the stock pack is. P1's only difference is layers 25 / 26 through vLLM's Marlin
# MoE. Its token sort (ops.moe_align_block_size, CUDA) places each (token, k) row inside its expert's segment with an
# atomicAdd, so the order of rows within an expert, and which padded m-block a row lands in, changes run to run.
# Marlin's split-K partition (stripes over m-blocks x n x k, FP32 global reduce) then sums some rows' K slices in a
# different order -> a few rows round differently per forward; attention spreads them to later positions. The 6 P1
# runs show exactly this: 39 of 40 texts differ, from random first positions, short texts included.
#
# This replacement: same contract and shapes as vllm.model_executor.layers.fused_moe.moe_align_block_size (TP, no
# expert map), built from static-shape torch ops (scatter_add, stable sort, cumsum, searchsorted; no host sync, CUDA
# graph capturable). Rows inside an expert's segment are in ascending flat index order, every run.
#   DSV41_DET_ALIGN=1                 on for every call (eager and CUDA graphs)
#   file /tmp/dsv41_det_align exists  on for calls made while it exists (eager steps; graphs keep what they captured):
#                                     the proof window's "score twice" stage toggles it with docker exec, no restart
# Default: off (vLLM's own op), so P1 / live behaviour is unchanged unless switched.
import os

import torch

FLAG = "/tmp/dsv41_det_align"
ENV_ON = os.environ.get("DSV41_DET_ALIGN", "0") == "1"
STATS = {"det_calls": 0, "orig_calls": 0}
_ORIG = None


def det_moe_align_block_size(topk_ids, block_size, num_experts, expert_map=None, pad_sorted_ids=False,
                             ignore_invalid_experts=False):
    if expert_map is not None or ignore_invalid_experts:          # EP paths: not ours (TP only)
        return _ORIG(topk_ids, block_size, num_experts, expert_map, pad_sorted_ids, ignore_invalid_experts)
    dev = topk_ids.device
    numel = topk_ids.numel()
    max_pad = numel + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_pad = (max_pad + block_size - 1) // block_size * block_size
    if numel < num_experts:
        max_pad = min(numel * block_size, max_pad)
    flat = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.zeros(num_experts, dtype=torch.int64, device=dev).scatter_add_(0, flat, torch.ones_like(flat))
    padded = (counts + block_size - 1) // block_size * block_size
    ends = torch.cumsum(padded, 0)
    starts = ends - padded
    order = torch.sort(flat, stable=True).indices                 # grouped by expert, ascending row index inside
    sorted_e = flat[order]
    first_in_sorted = torch.cumsum(counts, 0) - counts
    dest = starts[sorted_e] + (torch.arange(numel, device=dev) - first_in_sorted[sorted_e])
    sorted_ids = torch.full((max_pad,), numel, dtype=torch.int32, device=dev)
    sorted_ids[dest] = order.to(torch.int32)
    n_blocks = (max_pad + block_size - 1) // block_size
    bstart = torch.arange(n_blocks, device=dev, dtype=torch.int64) * block_size
    eid = torch.searchsorted(ends, bstart, right=True)
    total = ends[-1]
    expert_ids = torch.where(bstart < total, eid.clamp(max=num_experts - 1), torch.full_like(eid, -1)).to(torch.int32)
    num_tokens_post_pad = total.reshape(1).to(torch.int32)
    return sorted_ids, expert_ids, num_tokens_post_pad


def _switch(*a, **k):
    if ENV_ON or os.path.exists(FLAG):
        STATS["det_calls"] += 1
        return det_moe_align_block_size(*a, **k)
    STATS["orig_calls"] += 1
    return _ORIG(*a, **k)


def install() -> bool:
    """Point marlin_moe's moe_align_block_size at the switch (idempotent). Returns True when installed."""
    global _ORIG
    import vllm.model_executor.layers.fused_moe.experts.marlin_moe as M
    if getattr(M.moe_align_block_size, "_dsv41_det", False):
        return True
    _ORIG = M.moe_align_block_size
    _switch._dsv41_det = True
    M.moe_align_block_size = _switch
    return True
