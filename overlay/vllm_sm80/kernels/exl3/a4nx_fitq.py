# SPDX-License-Identifier: Apache-2.0
"""A4NX (codebook=4) and FITQ 1.0 SyAv (codebook=5) routed experts for
DeepSeek-V4.1-Flash TP3 on sm_80 (``_a4nx_ds41_C.so``).

Bridges vllm_sm80's Exl3MoEMethod / Exl3Experts to the compiled sm_80
INT8/H128 tensor-core kernels with split-projection bitrates:
  - FITQ 1.0 SyAv (marker 0x46495451 = 1179210833, codebook 5):
      keys 261 (2.5/2.5/2.5), 262 (3.0/3.0/3.0), 357 (2.5/2.5/3.0)
  - A4NX (marker 0x83DCD12D = -2082680531, codebook 4):
      keys 133 (2.5/2.5/2.5), 134 (3.0/3.0/3.0), 229 (2.5/2.5/3.0)
"""
from __future__ import annotations

import os
import re

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

LIB = os.environ.get("A4NX_LIB", "/opt/vllm-ampere-next/lib/_a4nx_ds41_C.so")
HIDDEN, TOPK, EXPERTS, INTER = 5120, 6, 384, 768
SUPPORTED_INTERS = (512, 640, 768)  # TP4 rotated block_shard (512/640) + TP3 (768)

A4NX_MARKER_U32 = 0x83DCD12D       # -2082680531 as signed i32
FITQ_SYAV_MARKER_U32 = 0x46495451  #  1179210833 ("FITQ")
CODEBOOK_A4NX = 4
CODEBOOK_FITQ = 5
SUPPORTED_CODEBOOKS = (CODEBOOK_A4NX, CODEBOOK_FITQ)

FITQ_KEYS = {(5, 5, 5): 261, (6, 6, 6): 262, (5, 5, 6): 357}
A4NX_KEYS = {(5, 5, 5): 133, (6, 6, 6): 134, (5, 5, 6): 229}

_ENV_MODES = {
    "i8": {
        "VLLM_EXL3_Q4N_PREFILL": "i8",
        "VLLM_EXL3_Q4N_I8_GEMM": "t2c4",
        "VLLM_EXL3_Q4N_DECODE": "i8",
        "VLLM_EXL3_Q4N_DECODE_GEMM": "t2c4",
    },
    "i8b": {
        "VLLM_EXL3_Q4N_PREFILL": "i8b",
        "VLLM_EXL3_Q4N_I8_GEMM": "t2c4",
        "VLLM_EXL3_Q4N_DECODE": "i8",
        "VLLM_EXL3_Q4N_DECODE_GEMM": "t2c4",
    },
    "fp16": {
        "VLLM_EXL3_Q4N_PREFILL": "fp16",
        "VLLM_EXL3_Q4N_DECODE": "fp16",
    },
}

_OPS = None
_SHARED_WS: dict[int, torch.Tensor] = {}
_BUILT_LAYERS: list[tuple[int | str, int, int]] = []
_ENV_CONFIGURED = False


def decode_max_rows() -> int:
    return int(os.environ.get("A4NX_DECODE_MAX_ROWS", "64"))


def prefill_max_rows() -> int:
    return int(
        os.environ.get(
            "A4NX_PREFILL_ROWS", os.environ.get("VLLM_EXL3_TC_PREFILL_ROWS", "2048")
        )
    )


def act_mode() -> str:
    mode = os.environ.get("A4NX_ACT", "i8")
    if mode not in _ENV_MODES:
        raise RuntimeError(f"A4NX_ACT must be i8, i8b, or fp16, not {mode!r}")
    return mode


def configure_env() -> str:
    """Populate the C++ kernel env selectors consistently from A4NX_ACT."""
    global _ENV_CONFIGURED
    mode = act_mode()
    if _ENV_CONFIGURED:
        return mode
    common = {
        "VLLM_EXL3_MOE_DECODE_TC_MODE": "full",
        "VLLM_EXL3_MOE_DECODE_TC_MAX_ROWS": str(decode_max_rows()),
        "VLLM_EXL3_MOE_COMBINE_WIDE": "1",
        "VLLM_EXL3_ROUTE_CHECK": "0",
    }
    for k, v in {**common, **_ENV_MODES[mode]}.items():
        if os.environ.get(k, v) != v:
            raise RuntimeError(
                f"A4NX/FITQ: {k}={os.environ[k]} contradicts A4NX_ACT={mode} ({v})"
            )
        os.environ[k] = v
    _ENV_CONFIGURED = True
    return mode


def ops():
    global _OPS
    if _OPS is None:
        configure_env()
        torch.ops.load_library(LIB)
        _OPS = torch.ops._a4nx_ds41_C
    return _OPS


def shared_workspace(device: torch.device, need: int) -> torch.Tensor:
    key = device.index if device.index is not None else 0
    ws = _SHARED_WS.get(key)
    if ws is None:
        ws = torch.empty(need, dtype=torch.float32, device=device)
        _SHARED_WS[key] = ws
    elif ws.numel() < need:
        ws.set_(torch.empty(need, dtype=torch.float32, device=device))
    return ws


def _layer_id(prefix: str) -> int | str:
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", prefix)
    return int(m.group(1)) if m else prefix


def resolve_dispatch_key(codebook: int, bits_x2_proj: tuple[int, int, int]) -> int:
    """Resolve (gate, up, down) bits_x2 -> _a4nx_ds41_C dispatch key."""
    table = FITQ_KEYS if codebook == CODEBOOK_FITQ else A4NX_KEYS
    if bits_x2_proj not in table:
        tag = "FITQ-SyAv" if codebook == CODEBOOK_FITQ else "A4NX"
        raise ValueError(
            f"{tag}: unsupported (gate, up, down) bits_x2={bits_x2_proj}; "
            f"compiled kernels exist for {sorted(table)}"
        )
    return table[bits_x2_proj]


def build_state(
    *,
    prefix: str,
    layer,
    metadata: list[list[list[int]]],
    hidden_size: int,
    intermediate_size: int,
    local_experts: int,
    top_k: int,
    swiglu_limit: float,
    max_rows: int,
) -> dict:
    """Validate an A4NX/FITQ MoE layer after weight loading and return its
    runtime state dict (shared workspace, dispatch key, warmed kernels)."""
    codebooks = {proj[3] for expert in metadata for proj in expert}
    if len(codebooks) != 1:
        raise ValueError(
            f"Mixed codebooks in MoE layer {prefix}: {sorted(codebooks)} "
            "(A4NX/FITQ layers cannot mix codebooks)"
        )
    codebook = next(iter(codebooks))
    if codebook not in SUPPORTED_CODEBOOKS:
        raise ValueError(f"Unsupported A4NX/FITQ codebook {codebook} in {prefix}")
    is_fitq = codebook == CODEBOOK_FITQ
    tag = "FITQ-SyAv" if is_fitq else "A4NX"
    mode = configure_env()
    if is_fitq and mode not in ("i8", "i8b"):
        raise ValueError(
            f"{tag} layer {prefix}: requires A4NX_ACT=i8 or i8b, got {mode!r}"
        )
    if local_experts != EXPERTS:
        raise ValueError(
            f"{tag} layer {prefix}: {local_experts} local experts; "
            f"compiled kernels require {EXPERTS} (TP, not EP)"
        )
    if hidden_size != HIDDEN or intermediate_size not in SUPPORTED_INTERS or top_k != TOPK:
        raise ValueError(
            f"{tag} layer {prefix}: shape (H={hidden_size}, I={intermediate_size}, "
            f"top_k={top_k}); compiled for H={HIDDEN}, I in {SUPPORTED_INTERS}, top_k={TOPK}"
        )
    if intermediate_size != 768 and not is_fitq:
        raise ValueError(
            f"{tag} layer {prefix}: TP4 rotated I={intermediate_size} is compiled for "
            "FITQ-SyAv (codebook 5) only"
        )
    expert_widths = {expert[0][1] for expert in metadata}
    if expert_widths != {intermediate_size}:
        raise ValueError(
            f"{tag} layer {prefix}: experts have mixed widths {sorted(expert_widths)} "
            f"(expected uniform {intermediate_size}); keep VLLM_EXL3_MOE_EXPERT_ROTATION=0 "
            "(layer-level TP4 640/512 rotation) for FITQ/A4NX kernels"
        )
    if abs(float(swiglu_limit) - 10.0) > 1e-6:
        raise ValueError(
            f"{tag} layer {prefix}: kernels clamp SwiGLU at 10.0, got {swiglu_limit}"
        )

    # All experts must agree per projection role (gate, up, down).
    proj_bits: list[int] = []
    for p, role in enumerate(("gate", "up", "down")):
        rates = {expert[p][2] for expert in metadata}
        if len(rates) != 1:
            raise ValueError(
                f"{tag} layer {prefix} {role}: experts disagree on bits_x2 ({sorted(rates)})"
            )
        proj_bits.append(next(iter(rates)))
    bits_tuple = (proj_bits[0], proj_bits[1], proj_bits[2])
    key = resolve_dispatch_key(codebook, bits_tuple)

    # Verify 16-byte alignment & contiguity on loaded CUDA tensors.
    device = layer.exl3_ptrs.device
    if device.type == "cuda":
        for e, expert in enumerate(layer.exl3_experts):
            for p, weight in enumerate(expert):
                for name, t in (("trellis", weight.trellis), ("suh", weight.suh), ("svh", weight.svh)):
                    if not t.is_contiguous() or t.data_ptr() % 16 != 0:
                        raise ValueError(
                            f"{tag} layer {prefix} expert {e} proj {p} {name}: "
                            "not contiguous / 16-byte aligned"
                        )

    o = ops()
    dmax = decode_max_rows()
    pmax = max(prefill_max_rows(), max_rows)
    n_dec = int(o.moe_workspace_size_decode_tc(dmax, HIDDEN, intermediate_size, TOPK, EXPERTS))
    n_pre = int(o.moe_workspace_size_prefill(pmax, HIDDEN, intermediate_size, TOPK, EXPERTS))
    ws = shared_workspace(device, max(n_dec, n_pre))

    st = {
        "layer": _layer_id(prefix),
        "prefix": prefix,
        "codebook": codebook,
        "fitq": is_fitq,
        "inter": int(intermediate_size),
        "bits_x2_proj": bits_tuple,
        "key": key,
        "decode_max": dmax,
        "prefill_max": pmax,
        "workspace": ws,
        "calls": {"decode": 0, "prefill": 0},
    }

    if device.type == "cuda":
        for rows in (8, 65):
            g = torch.Generator(device=device).manual_seed(rows)
            x = (torch.randn(rows, HIDDEN, device=device, generator=g) * 0.1).to(
                torch.bfloat16
            )
            ids = torch.arange(rows * TOPK, device=device).reshape(rows, TOPK) % EXPERTS
            w = torch.full((rows, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            out = torch.empty_like(x)
            launch(
                st,
                x,
                ids,
                w,
                layer.exl3_ptrs,
                layer.exl3_meta,
                layer.exl3_expert_map,
                out,
            )
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"{tag} layer {prefix}: warm-up output not finite")
        st["calls"] = {"decode": 0, "prefill": 0}

    _BUILT_LAYERS.append((st["layer"], codebook, key))
    logger.info(
        "%s MoE layer=%s I=%d bits_x2=%s key=%d cb=%d act=%s decode<=%d prefill<=%d ws=%.1fMiB",
        tag,
        st["layer"],
        st["inter"],
        "/".join(str(b) for b in bits_tuple),
        key,
        codebook,
        mode,
        dmax,
        pmax,
        ws.numel() * 4 / 2**20,
    )
    return st


def launch(
    st: dict,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptrs: torch.Tensor,
    meta: torch.Tensor,
    expert_map: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Dispatch decode (<= decode_max) or prefill (<= prefill_max) kernel."""
    rows = int(x.shape[0])
    if rows == 0:
        return
    if x.dtype != torch.bfloat16:
        raise ValueError(f"A4NX/FITQ requires BF16 activations, got {x.dtype}")
    x2d = x.contiguous()
    ids = (
        topk_ids.contiguous()
        if topk_ids.dtype == torch.int64
        else topk_ids.to(torch.int64).contiguous()
    )
    w = (
        topk_weights.contiguous()
        if topk_weights.dtype == torch.float32
        else topk_weights.float().contiguous()
    )
    emap = (
        expert_map
        if expert_map.dtype == torch.int32
        else expert_map.to(torch.int32)
    )
    o = ops()
    inter = int(st.get("inter", INTER))
    if rows <= st["decode_max"]:
        fn = o.moe_out_decode_tc
        st["calls"]["decode"] += 1
    elif rows <= st["prefill_max"]:
        fn = o.moe_out_prefill
        st["calls"]["prefill"] += 1
    else:
        # Chunk large prefills into prefill_max slices.
        step = st["prefill_max"]
        for start in range(0, rows, step):
            end = min(start + step, rows)
            o.moe_out_prefill(
                x2d[start:end],
                ids[start:end],
                w[start:end],
                ptrs,
                meta,
                emap,
                inter,
                st["key"],
                output[start:end],
                st["workspace"],
            )
            st["calls"]["prefill"] += 1
        return
    fn(x2d, ids, w, ptrs, meta, emap, inter, st["key"], output, st["workspace"])


def stats() -> dict:
    return {
        "layers": list(_BUILT_LAYERS),
        "act": act_mode(),
        "decode_max": decode_max_rows(),
        "prefill_max": prefill_max_rows(),
    }
