# SPDX-License-Identifier: Apache-2.0
"""Attention head/group padding for 3-way tensor-parallel DeepSeek-V4.1-Flash.

The checkpoint has 64 query heads in 8 output groups (8 heads x 512 per group,
o_lora_rank=1024 per group). At TP3, ``DSV41_TP_PAD_GROUPS=9`` widens the
config to 72 heads / 9 groups (24 heads / 3 groups per rank), and this module
pads checkpoint tensors by whole groups at load time:

  wq_b      [G*8*512, q_lora]   duplicate last group rows (heads 56-63 -> 64-71)
  attn_sink [G*8]               duplicate last group sinks
  wo_a      [G*1024, 8*512]     duplicate last group rows
  wo_b      [hidden, G*1024]    ZERO columns (E8M0 scale = 127 = 2^0) so the
                                virtual group contributes exact 0.0 to output
"""
from __future__ import annotations

from collections.abc import Iterable
import re

import torch

_ATTN = re.compile(
    r"(?:^|\.)attn\.(wq_b|wo_a|wo_b)\.(weight|scale|weight_scale|weight_scale_inv)$"
)
_SINK = re.compile(r"(?:^|\.)attn\.attn_sink$")
BLOCK = 32


def _cat(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
    """torch.cat that also works for float8 / e8m0 dtypes (raw bytes)."""
    dt = parts[0].dtype
    if dt.is_floating_point and dt.itemsize == 1:
        return torch.cat([p.view(torch.uint8) for p in parts], dim).view(dt)
    return torch.cat(parts, dim)


def _zeros_like_cols(t: torch.Tensor, ncols: int, fill_byte: int = 0) -> torch.Tensor:
    shape = (t.shape[0], ncols)
    if t.dtype.is_floating_point and t.dtype.itemsize == 1:
        return torch.full(shape, fill_byte, dtype=torch.uint8, device=t.device).view(
            t.dtype
        )
    if t.dtype == torch.uint8:
        return torch.full(shape, fill_byte, dtype=torch.uint8, device=t.device)
    return torch.zeros(shape, dtype=t.dtype, device=t.device)


def dup_groups(real_groups: int, padded_groups: int) -> list[int]:
    """Real groups copied into virtual slots (tail groups, so rank 0 stays pure)."""
    extra = padded_groups - real_groups
    assert 0 <= extra <= real_groups
    return list(range(real_groups - extra, real_groups))


def pad_attn_tensor(
    name: str,
    t: torch.Tensor,
    *,
    real_groups: int,
    padded_groups: int,
    heads_per_group: int,
    head_dim: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """Pad checkpoint tensor ``name`` from ``real_groups`` to ``padded_groups``."""
    if padded_groups == real_groups:
        return t
    dups = dup_groups(real_groups, padded_groups)
    if _SINK.search(name):
        hpg = heads_per_group
        if t.shape[0] != real_groups * hpg:
            return t
        return torch.cat([t] + [t[g * hpg : (g + 1) * hpg] for g in dups], 0)
    m = _ATTN.search(name)
    if not m:
        return t
    proj, kind = m.groups()
    is_scale = kind != "weight"
    div = BLOCK if is_scale else 1
    if proj == "wq_b":
        rows = heads_per_group * head_dim // div
        if t.shape[0] != real_groups * rows:
            return t
        return _cat([t] + [t[g * rows : (g + 1) * rows] for g in dups], 0)
    if proj == "wo_a":
        rows = o_lora_rank // div
        if t.shape[0] != real_groups * rows:
            return t
        return _cat([t] + [t[g * rows : (g + 1) * rows] for g in dups], 0)
    # wo_b: columns are groups * o_lora_rank; virtual groups get exact zero.
    cols = o_lora_rank // div
    if t.shape[1] != real_groups * cols:
        return t
    extra = (padded_groups - real_groups) * cols
    if is_scale:
        fill = (
            _zeros_like_cols(t, extra, 127)
            if t.dtype.itemsize == 1
            else torch.ones((t.shape[0], extra), dtype=t.dtype, device=t.device)
        )
    else:
        fill = _zeros_like_cols(t, extra, 0)
    return _cat([t, fill], 1)


def pad_from_config(name: str, t: torch.Tensor, config) -> torch.Tensor:
    """Loader hook: pads attention weights when config.o_groups > dsv41_ckpt_o_groups."""
    real = getattr(config, "dsv41_ckpt_o_groups", None)
    if not real or real == config.o_groups:
        return t
    hpg = config.num_attention_heads // config.o_groups
    assert hpg * config.o_groups == config.num_attention_heads
    return pad_attn_tensor(
        name,
        t,
        real_groups=real,
        padded_groups=config.o_groups,
        heads_per_group=hpg,
        head_dim=config.head_dim,
        o_lora_rank=config.o_lora_rank,
    )


def wrap_weights(
    weights: Iterable[tuple[str, torch.Tensor]], config
) -> Iterable[tuple[str, torch.Tensor]]:
    """Wrap a weight stream to pad TP3 attention tensors when configured."""
    real = getattr(config, "dsv41_ckpt_o_groups", None)
    if not real or real == config.o_groups:
        return weights
    return ((name, pad_from_config(name, tensor, config)) for name, tensor in weights)
