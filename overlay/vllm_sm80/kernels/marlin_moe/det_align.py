# SPDX-License-Identifier: Apache-2.0
"""Deterministic static-shape ``moe_align_block_size`` for MXFP4 Marlin MoE.

Pairs with ``mxfix_op`` (``DSV41_MXFP4_DET=1``) to eliminate atomicAdd token-sort
nondeterminism inside Marlin MoE layers, yielding bit-exact repeat KL.

Active when ``DSV41_DET_ALIGN=1`` or ``/tmp/dsv41_det_align`` exists.
"""
from __future__ import annotations

import os

import torch

FLAG = "/tmp/dsv41_det_align"
STATS = {"det_calls": 0, "orig_calls": 0}
_ORIG = None


def det_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
):
    if expert_map is not None or ignore_invalid_experts:
        assert _ORIG is not None
        return _ORIG(
            topk_ids,
            block_size,
            num_experts,
            expert_map,
            pad_sorted_ids,
            ignore_invalid_experts,
        )
    dev = topk_ids.device
    numel = topk_ids.numel()
    max_pad = numel + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_pad = (max_pad + block_size - 1) // block_size * block_size
    if numel < num_experts:
        max_pad = min(numel * block_size, max_pad)
    flat = topk_ids.reshape(-1).to(torch.int64)
    # Handle invalid/masked expert ids (e.g. -1 from VLLM_DSPARK_ADAPTIVE_DEPTH)
    # deterministically without host sync: route invalid slots to a scratch bucket
    # `num_experts`, exclude it from counts/blocks, and send its scatter writes to
    # a single trash element past `max_pad`.
    valid = (flat >= 0) & (flat < num_experts)
    safe_e = torch.where(valid, flat, torch.full_like(flat, num_experts))
    counts_all = torch.zeros(num_experts + 1, dtype=torch.int64, device=dev).scatter_add_(
        0, safe_e, torch.ones_like(safe_e)
    )
    counts = counts_all[:num_experts]
    padded = (counts + block_size - 1) // block_size * block_size
    ends = torch.cumsum(padded, 0)
    starts = ends - padded
    order = torch.sort(safe_e, stable=True).indices
    sorted_e = safe_e[order]
    first_all = torch.cumsum(counts_all, 0) - counts_all
    starts_ext = torch.cat(
        [starts, torch.full((1,), max_pad, dtype=torch.int64, device=dev)]
    )
    dest = starts_ext[sorted_e] + (
        torch.arange(numel, device=dev) - first_all[sorted_e]
    )
    dest = torch.where(sorted_e < num_experts, dest, torch.full_like(dest, max_pad))
    sorted_ids_buf = torch.full((max_pad + 1,), numel, dtype=torch.int32, device=dev)
    sorted_ids_buf[dest] = order.to(torch.int32)
    sorted_ids = sorted_ids_buf[:max_pad]
    n_blocks = (max_pad + block_size - 1) // block_size
    bstart = torch.arange(n_blocks, device=dev, dtype=torch.int64) * block_size
    eid = torch.searchsorted(ends, bstart, right=True)
    total = ends[-1]
    expert_ids = torch.where(
        bstart < total, eid.clamp(max=num_experts - 1), torch.full_like(eid, -1)
    ).to(torch.int32)
    num_tokens_post_pad = total.reshape(1).to(torch.int32)
    return sorted_ids, expert_ids, num_tokens_post_pad


def _switch(*args, **kwargs):
    if os.environ.get("DSV41_DET_ALIGN", "0") == "1" or os.path.exists(FLAG):
        STATS["det_calls"] += 1
        return det_moe_align_block_size(*args, **kwargs)
    STATS["orig_calls"] += 1
    assert _ORIG is not None
    return _ORIG(*args, **kwargs)


def install() -> bool:
    """Install the deterministic moe_align_block_size switch on marlin_moe
    (idempotent). Active only when DSV41_DET_ALIGN=1 or /tmp/dsv41_det_align."""
    global _ORIG
    import vllm.model_executor.layers.fused_moe.experts.marlin_moe as marlin_mod

    if getattr(marlin_mod.moe_align_block_size, "_dsv41_det", False):
        return True
    _ORIG = marlin_mod.moe_align_block_size
    _switch._dsv41_det = True  # type: ignore[attr-defined]
    marlin_mod.moe_align_block_size = _switch
    return True
