# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 on Ampere datacenter GPUs (A100, SM80).

[vllm-ampere-next] When the vllm_sm80 plugin is active (the default on SM80
in this image), DeepSeek-V4.1 runs through vllm_sm80's SM80 attention, mHC,
EXL3/FITQ, and communicator stack. Returning False from is_ampere() unless
VLLM_DSV41_USE_UPSTREAM_AMPERE=1 prevents upstream 5799338f25's CuTe-DSL
Ampere overlap/allreduce/column_gathers path from colliding with vllm_sm80.
"""

import os

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.platforms import current_platform

AMPERE_CAPABILITY = 80


def _sm80_plugin_owns_dsv41() -> bool:
    if os.environ.get("VLLM_DSV41_USE_UPSTREAM_AMPERE", "0") == "1":
        return False
    try:
        from vllm_sm80 import plugin as sm80_plugin

        return bool(sm80_plugin.is_registered())
    except Exception:
        return False


def is_ampere() -> bool:
    """Whether the current device runs DeepSeek-V4.1 through upstream's
    specialized_decode.ampere CuTe-DSL package."""
    if _sm80_plugin_owns_dsv41():
        return False
    if not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() == AMPERE_CAPABILITY


def indexer_uses_fp4(vllm_config: VllmConfig) -> bool:
    """The index K cache on SM80: always MXFP4, the only one its kernels
    write and score. An explicit FP8 request is rejected."""
    kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("mxfp4")
    if kv_dtype != "mxfp4":
        raise ValueError(
            "DeepSeek-V4.1 on SM80 scores the MXFP4 indexer cache only; "
            f"got indexer_kv_dtype={kv_dtype!r}."
        )
    return True


def rope_table_f32(rotary_emb: nn.Module) -> torch.Tensor:
    """The RoPE (cos, sin) table `[positions, 64]` in FP32, which the
    kernels read; a table of another dtype is converted once."""
    table = rotary_emb.cos_sin_cache
    assert isinstance(table, torch.Tensor)
    if table.dtype == torch.float32:
        return table
    converted = getattr(rotary_emb, "_ampere_cos_sin_f32", None)
    if converted is None:
        converted = table.float()
        rotary_emb._ampere_cos_sin_f32 = converted
    return converted
