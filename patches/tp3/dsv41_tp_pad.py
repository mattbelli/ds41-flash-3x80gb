# SPDX-License-Identifier: MIT
"""Attention head/group padding for a 3-way tensor-parallel DeepSeek-V4.1-Flash (TP3 plan, not yet run on GPUs).

The checkpoint has 64 query heads in 8 output groups (8 heads of 512 per group, o_lora_rank 1024 per group). vLLM
shards heads and groups evenly over the TP ranks, so TP3 needs 72 heads / 9 groups (24 heads / 3 groups per rank).
The model is started with the padded config (--hf-overrides, see patch_tp3_pad.py), and the loader pads the
checkpoint tensors here, by whole groups:

  wq_b   [G*8*512, q_lora]      rows of the duplicated group appended (heads 56-63 again as 64-71)
  attn_sink [G*8]               the duplicated group's sinks appended
  wo_a   [G*1024, 8*512]        the duplicated group's rows appended
  wo_b   [hidden, G*1024]       ZERO columns appended, so the virtual group adds exactly 0 to the output

The virtual group computes a valid (finite) attention, and its output projection is zero, so the layer output is
the unpadded output up to the summation order of the row-parallel all-reduce. FP8 block scales (32 x 32 UE8M0)
are padded the same way; every group boundary is a multiple of 32 rows/columns, so blocks never straddle groups.
"""
from __future__ import annotations

import re

import torch

# main attention (layers.N.attn.*), PP shadows (shadow_sources.N.attn.*) and the DSpark drafter (mtp.N.attn.*);
# NOT the indexer (attn.indexer.wq_b) or the compressor.
_ATTN = re.compile(r"(?:^|\.)attn\.(wq_b|wo_a|wo_b)\.(weight|scale|weight_scale|weight_scale_inv)$")
_SINK = re.compile(r"(?:^|\.)attn\.attn_sink$")
BLOCK = 32


def _cat(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
    """torch.cat that also works for float8 / e8m0 dtypes (concatenated as raw bytes)."""
    dt = parts[0].dtype
    if dt.is_floating_point and dt.itemsize == 1:
        return torch.cat([p.view(torch.uint8) for p in parts], dim).view(dt)
    return torch.cat(parts, dim)


def _zeros_like_cols(t: torch.Tensor, ncols: int, fill_byte: int = 0) -> torch.Tensor:
    shape = (t.shape[0], ncols)
    if t.dtype.is_floating_point and t.dtype.itemsize == 1:
        return torch.full(shape, fill_byte, dtype=torch.uint8, device=t.device).view(t.dtype)
    return torch.zeros(shape, dtype=t.dtype, device=t.device)


def dup_groups(real_groups: int, padded_groups: int) -> list[int]:
    """Real groups copied into the virtual slots (the last ones, so rank 0 keeps only real groups)."""
    extra = padded_groups - real_groups
    assert 0 <= extra <= real_groups
    return list(range(real_groups - extra, real_groups))


def pad_attn_tensor(name: str, t: torch.Tensor, *, real_groups: int, padded_groups: int, heads_per_group: int,
                    head_dim: int, o_lora_rank: int) -> torch.Tensor:
    """Return the checkpoint tensor `name` padded from real_groups to padded_groups (or unchanged)."""
    if padded_groups == real_groups:
        return t
    dups = dup_groups(real_groups, padded_groups)
    if _SINK.search(name):
        hpg = heads_per_group
        if t.shape[0] != real_groups * hpg:
            return t  # already padded
        return torch.cat([t] + [t[g * hpg:(g + 1) * hpg] for g in dups], 0)
    m = _ATTN.search(name)
    if not m:
        return t
    proj, kind = m.groups()
    is_scale = kind != "weight"
    div = BLOCK if is_scale else 1
    if proj == "wq_b":       # rows: heads x head_dim, group-major
        rows = heads_per_group * head_dim // div
        if t.shape[0] != real_groups * rows:
            return t
        return _cat([t] + [t[g * rows:(g + 1) * rows] for g in dups], 0)
    if proj == "wo_a":       # rows: groups x o_lora_rank
        rows = o_lora_rank // div
        if t.shape[0] != real_groups * rows:
            return t
        return _cat([t] + [t[g * rows:(g + 1) * rows] for g in dups], 0)
    # wo_b: columns are groups x o_lora_rank; the virtual groups get zero weights (scale 2^0 = byte 127)
    cols = o_lora_rank // div
    if t.shape[1] != real_groups * cols:
        return t
    extra = (padded_groups - real_groups) * cols
    if is_scale:
        fill = _zeros_like_cols(t, extra, 127) if t.dtype.itemsize == 1 else torch.ones(
            (t.shape[0], extra), dtype=t.dtype, device=t.device)
    else:
        fill = _zeros_like_cols(t, extra, 0)
    return _cat([t, fill], 1)


def pad_from_config(name: str, t: torch.Tensor, config) -> torch.Tensor:
    """Loader hook: pads when the (overridden) config asks for more groups than the checkpoint has.
    config.o_groups / num_attention_heads are the padded values; dsv41_ckpt_o_groups is the checkpoint's."""
    real = getattr(config, "dsv41_ckpt_o_groups", None)
    if not real or real == config.o_groups:
        return t
    hpg = config.num_attention_heads // config.o_groups
    assert hpg * config.o_groups == config.num_attention_heads
    return pad_attn_tensor(name, t, real_groups=real, padded_groups=config.o_groups, heads_per_group=hpg,
                           head_dim=config.head_dim, o_lora_rank=config.o_lora_rank)
