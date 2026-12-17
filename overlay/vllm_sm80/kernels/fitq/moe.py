# SPDX-License-Identifier: Apache-2.0
"""FITQ 1.0 routed experts for DeepSeek-V4.1-Flash on sm_80 (``_fitq_sm80_C.so``).

Bridges ``Exl3MoEMethod`` / ``Exl3Experts`` to the standalone FITQ 1.0
INT8/Hadamard tensor-core kernels with:
  - All 7 FITQ 1.0 code types (``t2``, ``t2p5``, ``t3``, ``t3p5``, ``t4``, ``t5``, ``t6``)
  - Decoupled per-projection ``(gate, up, down)`` codes and exact fp32 ``unit``s
  - Gate/up input Hadamard block sizes ``rot_in`` in ``{128, 256, 512, 1024}``
  - Explicit C++ arguments (no ``VLLM_EXL3_Q4N_*`` env-var side channel, no
    magic integer dispatch keys, zero A4NX code).

Environment variables:
  - ``FITQ_ACT``             : ``i8`` (default, FORMAT.md §9.2) or ``i8b`` (prefill per-128-block)
  - ``FITQ_DECODE_MAX_ROWS`` : max rows using 8-row decode tiles (default ``64``)
  - ``FITQ_PREFILL_ROWS``    : prefill workspace / chunk row cap (default ``2048``)
  - ``FITQ_LIB``             : path to ``_fitq_sm80_C.so``
  - ``FITQ_DEDUP_SUH``       : ``1`` (default) to auto-detect bitwise-identical
                               gate/up ``suh`` vectors across all experts,
                               deduplicate their VRAM (~7.5 MiB/layer), and
                               stage rotated INT8 operands once per token
                               instead of ``2 * top_k`` times (``0`` disables).
"""
from __future__ import annotations

import os
import re

import torch

from vllm.logger import init_logger
from .spec import (
    CODEBOOK_FITQ,
    SUPPORTED_ROT_IN_DOWN,
    SUPPORTED_ROT_IN_GU,
    SUPPORTED_ROT_OUT,
    CodeSpec,
    code_from_bits_x2,
)

logger = init_logger(__name__)

DEFAULT_LIB = "/opt/vllm-ampere-next/lib/_fitq_sm80_C.so"
HIDDEN = 5120
TOPK = 6
EXPERTS = 384
SUPPORTED_INTERS = (512, 640, 768)  # TP4 rotated block_shard (512/640) + TP3 (768)

ACT_MODE_IDS = {"i8": 0, "i8b": 1}

_OPS = None
_SHARED_WS: dict[int, torch.Tensor] = {}
_BUILT_LAYERS: list[dict] = []


def lib_path() -> str:
    return os.environ.get("FITQ_LIB", DEFAULT_LIB)


def decode_max_rows() -> int:
    return int(os.environ.get("FITQ_DECODE_MAX_ROWS", "64"))


def prefill_max_rows() -> int:
    return int(os.environ.get("FITQ_PREFILL_ROWS", "2048"))


def act_mode() -> str:
    mode = os.environ.get("FITQ_ACT", "i8")
    if mode not in ACT_MODE_IDS:
        raise RuntimeError(f"FITQ_ACT must be 'i8' or 'i8b', not {mode!r}")
    return mode


def dedup_suh_enabled() -> bool:
    return os.environ.get("FITQ_DEDUP_SUH", "1") != "0"


def ops():
    global _OPS
    if _OPS is None:
        torch.ops.load_library(lib_path())
        _OPS = torch.ops._fitq_sm80_C
        abi = int(_OPS.abi())
        if abi != 2:
            raise RuntimeError(f"Unsupported _fitq_sm80_C ABI {abi} (expected 2)")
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


def _resolve_role_spec(
    layer, metadata: list[list[list[int]]], role_idx: int, role_name: str, prefix: str
) -> tuple[CodeSpec, float, int, int]:
    rates = {expert[role_idx][2] for expert in metadata}
    if len(rates) != 1:
        raise ValueError(
            f"FITQ layer {prefix} {role_name}: experts disagree on bits_x2 "
            f"({sorted(rates)}); heterogeneous per-expert bitrates are not yet supported"
        )
    spec = code_from_bits_x2(next(iter(rates)))

    units: set[float] = set()
    rots_in: set[int] = set()
    rots_out: set[int] = set()
    for expert in layer.exl3_experts:
        m = expert[role_idx].matrix
        u = getattr(m, "unit", None)
        units.add(float(spec.default_unit if u is None else u))
        rots_in.add(int(getattr(m, "rot_in", 128)))
        rots_out.add(int(getattr(m, "rot_out", 128)))

    if len(units) != 1:
        raise ValueError(
            f"FITQ layer {prefix} {role_name}: experts disagree on fp32 unit "
            f"({sorted(units)})"
        )
    if len(rots_in) != 1:
        raise ValueError(
            f"FITQ layer {prefix} {role_name}: experts disagree on rot_in "
            f"({sorted(rots_in)})"
        )
    if len(rots_out) != 1:
        raise ValueError(
            f"FITQ layer {prefix} {role_name}: experts disagree on rot_out "
            f"({sorted(rots_out)})"
        )
    return spec, next(iter(units)), next(iter(rots_in)), next(iter(rots_out))


def _maybe_dedup_shared_gate_up_suh(
    layer, intermediate_size: int
) -> tuple[bool, int]:
    """Detect bitwise-identical gate/up ``suh`` across all experts (FORMAT.md §7.3).

    When identical and ``FITQ_DEDUP_SUH != 0``, replaces all 2*E gate/up ``suh``
    tensors with views of a single ``[H]`` FP16 buffer, repacks the E ``down``
    ``suh`` tensors into a compact 512-byte-aligned buffer so the old contiguous
    ``suh`` arena is released, and updates ``layer.exl3_ptrs[:, :, 1]`` in place.

    Returns ``(shared_gu_suh, bytes_saved)``.
    """
    if not dedup_suh_enabled():
        return False, 0
    experts = layer.exl3_experts
    if not experts or not hasattr(experts[0][0], "suh"):
        return False, 0

    ref = experts[0][0].suh
    if ref is None:
        return False, 0
    gu_suhs = [exp[p].suh for exp in experts for p in (0, 1)]
    stacked = torch.stack([t.detach().view(torch.int16) for t in gu_suhs], dim=0)
    is_shared = bool((stacked == stacked[0:1]).all())
    del stacked
    if not is_shared:
        return False, 0

    old_storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for exp in experts
        for p in (0, 1, 2)
        for t in (exp[p].suh,)
    }
    old_bytes = sum(old_storages.values())

    device = ref.device
    shared_suh = ref.detach().clone().contiguous()
    # Repack down suh with 512-byte row alignment (matching expert_buffer_views)
    # so the old monolithic suh buffer's refcount drops to zero.
    align_elems = 512 // 2  # FP16
    stride_elems = -(-intermediate_size // align_elems) * align_elems
    n_experts = len(experts)
    down_buf = torch.empty(n_experts * stride_elems, dtype=torch.float16, device=device)

    for e, exp in enumerate(experts):
        exp[0].suh.data = shared_suh
        exp[1].suh.data = shared_suh
        dst = down_buf[e * stride_elems : e * stride_elems + intermediate_size]
        dst.copy_(exp[2].suh.detach())
        exp[2].suh.data = dst

    new_ptrs = torch.tensor(
        [
            [
                int(exp[0].suh.data_ptr()),
                int(exp[1].suh.data_ptr()),
                int(exp[2].suh.data_ptr()),
            ]
            for exp in experts
        ],
        dtype=torch.int64,
        device=layer.exl3_ptrs.device,
    )
    if layer.exl3_ptrs.dim() == 3 and layer.exl3_ptrs.shape == (n_experts, 3, 3):
        layer.exl3_ptrs[:, :, 1].copy_(new_ptrs)

    new_bytes = shared_suh.untyped_storage().nbytes() + down_buf.untyped_storage().nbytes()
    return True, max(0, old_bytes - new_bytes)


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
    """Validate a FITQ 1.0 MoE layer after weight loading and return its runtime state."""
    codebooks = {proj[3] for expert in metadata for proj in expert}
    if codebooks != {CODEBOOK_FITQ}:
        raise ValueError(
            f"FITQ layer {prefix}: expected codebook {CODEBOOK_FITQ} only, "
            f"got {sorted(codebooks)} (legacy A4NX and mixed codebooks are unsupported)"
        )
    mode = act_mode()
    if local_experts != EXPERTS:
        raise ValueError(
            f"FITQ layer {prefix}: {local_experts} local experts; "
            f"compiled kernels require {EXPERTS} (TP, not EP)"
        )
    if hidden_size != HIDDEN or intermediate_size not in SUPPORTED_INTERS or top_k != TOPK:
        raise ValueError(
            f"FITQ layer {prefix}: shape (H={hidden_size}, I={intermediate_size}, "
            f"top_k={top_k}); compiled for H={HIDDEN}, I in {SUPPORTED_INTERS}, top_k={TOPK}"
        )
    expert_widths = {expert[0][1] for expert in metadata}
    if expert_widths != {intermediate_size}:
        raise ValueError(
            f"FITQ layer {prefix}: experts have mixed widths {sorted(expert_widths)} "
            f"(expected uniform {intermediate_size}); keep VLLM_EXL3_MOE_EXPERT_ROTATION=0 "
            "(layer-level TP4 640/512 rotation) for FITQ kernels"
        )
    if abs(float(swiglu_limit) - 10.0) > 1e-6:
        raise ValueError(
            f"FITQ layer {prefix}: kernels clamp SwiGLU at 10.0, got {swiglu_limit}"
        )

    g_spec, g_unit, g_rin, g_rout = _resolve_role_spec(layer, metadata, 0, "gate", prefix)
    u_spec, u_unit, u_rin, u_rout = _resolve_role_spec(layer, metadata, 1, "up", prefix)
    d_spec, d_unit, d_rin, d_rout = _resolve_role_spec(layer, metadata, 2, "down", prefix)

    if g_rin != u_rin:
        raise ValueError(
            f"FITQ layer {prefix}: gate rot_in={g_rin} != up rot_in={u_rin}"
        )
    if g_rin not in SUPPORTED_ROT_IN_GU:
        raise ValueError(
            f"FITQ layer {prefix}: unsupported gate/up rot_in={g_rin}; "
            f"expected one of {SUPPORTED_ROT_IN_GU}"
        )
    if d_rin not in SUPPORTED_ROT_IN_DOWN:
        raise ValueError(
            f"FITQ layer {prefix}: unsupported down rot_in={d_rin}; "
            f"expected one of {SUPPORTED_ROT_IN_DOWN}"
        )
    for role, rout in (("gate", g_rout), ("up", u_rout), ("down", d_rout)):
        if rout not in SUPPORTED_ROT_OUT:
            raise ValueError(
                f"FITQ layer {prefix} {role}: unsupported rot_out={rout}; "
                f"expected one of {SUPPORTED_ROT_OUT}"
            )

    shared_gu_suh, suh_saved_bytes = _maybe_dedup_shared_gate_up_suh(
        layer, intermediate_size
    )

    device = layer.exl3_ptrs.device
    if device.type == "cuda":
        for e, expert in enumerate(layer.exl3_experts):
            for p, weight in enumerate(expert):
                for name, t in (
                    ("trellis", weight.trellis),
                    ("suh", weight.suh),
                    ("svh", weight.svh),
                ):
                    if not t.is_contiguous() or t.data_ptr() % 16 != 0:
                        raise ValueError(
                            f"FITQ layer {prefix} expert {e} proj {p} {name}: "
                            "not contiguous / 16-byte aligned"
                        )

    o = ops()
    dmax = decode_max_rows()
    pmax = max(prefill_max_rows(), max_rows)
    ws_elems = int(
        o.moe_workspace_size(max(dmax, pmax), HIDDEN, intermediate_size, TOPK, EXPERTS)
    )
    ws = shared_workspace(device, ws_elems)

    st = {
        "layer": _layer_id(prefix),
        "prefix": prefix,
        "inter": int(intermediate_size),
        "codes": (g_spec.name, u_spec.name, d_spec.name),
        "code_ids": (g_spec.code_id, u_spec.code_id, d_spec.code_id),
        "units": (g_unit, u_unit, d_unit),
        "rot_in_gu": g_rin,
        "shared_gu_suh": shared_gu_suh,
        "suh_saved_bytes": suh_saved_bytes,
        "act_mode": mode,
        "prefill_act_id": ACT_MODE_IDS[mode],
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
                raise RuntimeError(f"FITQ layer {prefix}: warm-up output not finite")
        st["calls"] = {"decode": 0, "prefill": 0}

    _BUILT_LAYERS.append(
        {
            "layer": st["layer"],
            "inter": st["inter"],
            "codes": st["codes"],
            "rot_in_gu": st["rot_in_gu"],
            "shared_gu_suh": shared_gu_suh,
        }
    )
    logger.info(
        "FITQ 1.0 MoE layer=%s I=%d codes=%s rot_in=%d shared_suh=%d(saved=%.2fMiB) "
        "act=%s decode<=%d prefill<=%d ws=%.1fMiB",
        st["layer"],
        st["inter"],
        "/".join(st["codes"]),
        st["rot_in_gu"],
        int(shared_gu_suh),
        suh_saved_bytes / 2**20,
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
    """Dispatch decode (<= decode_max) or prefill (<= prefill_max, chunked above)."""
    rows = int(x.shape[0])
    if rows == 0:
        return
    if x.dtype != torch.bfloat16:
        raise ValueError(f"FITQ requires BF16 activations, got {x.dtype}")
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
    inter = int(st["inter"])
    gc, uc, dc = st["code_ids"]
    gu, uu, du = st["units"]
    rot_in_gu = int(st["rot_in_gu"])
    shared_gu_suh = bool(st.get("shared_gu_suh", False))
    ws = st["workspace"]

    if rows <= st["decode_max"]:
        o.moe_out(
            x2d, ids, w, ptrs, meta, emap,
            inter, gc, uc, dc, gu, uu, du, rot_in_gu,
            0, True, shared_gu_suh, output, ws,
        )
        st["calls"]["decode"] += 1
        return

    prefill_act = int(st["prefill_act_id"])
    pmax = int(st["prefill_max"])
    if rows <= pmax:
        o.moe_out(
            x2d, ids, w, ptrs, meta, emap,
            inter, gc, uc, dc, gu, uu, du, rot_in_gu,
            prefill_act, False, shared_gu_suh, output, ws,
        )
        st["calls"]["prefill"] += 1
        return

    for start in range(0, rows, pmax):
        end = min(start + pmax, rows)
        o.moe_out(
            x2d[start:end], ids[start:end], w[start:end], ptrs, meta, emap,
            inter, gc, uc, dc, gu, uu, du, rot_in_gu,
            prefill_act, False, shared_gu_suh, output[start:end], ws,
        )
        st["calls"]["prefill"] += 1


def stats() -> dict:
    return {
        "layers": list(_BUILT_LAYERS),
        "act": act_mode(),
        "decode_max": decode_max_rows(),
        "prefill_max": prefill_max_rows(),
    }
