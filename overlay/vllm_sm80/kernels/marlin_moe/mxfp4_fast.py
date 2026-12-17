# SPDX-License-Identifier: Apache-2.0
"""Fast deterministic MXFP4 MoE decode for DeepSeek-V4.1-Flash TP3 on sm_80
(``_dsv41_mxfp4_fast_C.abi3.so``).

Called from ``vllm_sm80.kernels.marlin_moe.experts.apply`` when
``DSV41_MXFP4_FAST_DECODE=1`` (default off). Reads the exact same
Marlin-packed MXFP4 weights and E8M0 scales in place with zero weight copies.
"""
from __future__ import annotations

import os
import re

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

LIB = os.environ.get(
    "DSV41_MXFP4_FAST_LIB", "/opt/vllm-ampere-next/lib/_dsv41_mxfp4_fast_C.abi3.so"
)
K_HIDDEN, N_LOCAL = 5120, 768
SUPPORTED_N_LOCAL = (576, 768)  # TP4 (2304/4=576) and TP3 (2304/3=768)
STATS = {"fast": 0, "marlin": 0, "layers_ok": 0, "layers_rejected": 0}

_ops = None
_VERDICT: dict[int, bool] = {}
_CTR: dict[tuple[int, int], torch.Tensor] = {}
_CTR_CAPTURE: dict[int, torch.Tensor] = {}
_logged = False


def enabled() -> bool:
    return os.environ.get("DSV41_MXFP4_FAST_DECODE", "0") == "1"


def _max_m() -> int:
    return int(os.environ.get("DSV41_MXFP4_FAST_DECODE_MAX_M", "32"))


def _dq() -> int:
    dq = int(os.environ.get("DSV41_MXFP4_FAST_DECODE_DQ", "2"))
    if dq not in (0, 1, 2, 3):
        raise ValueError(f"DSV41_MXFP4_FAST_DECODE_DQ={dq}: must be 0..3")
    return dq


def _w13_ks() -> int:
    ks = int(os.environ.get("DSV41_MXFP4_FAST_DECODE_W13_KS", "4"))
    if ks not in (4, 8):
        raise ValueError(f"DSV41_MXFP4_FAST_DECODE_W13_KS={ks}: must be 4 or 8")
    return ks


def _scale_max_limit(dq: int) -> int:
    return 128 if dq == 0 else 254


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _gpu_ok(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] == 8


def ops():
    global _ops
    if _ops is None:
        torch.ops.load_library(LIB)
        o = torch.ops._dsv41_mxfp4_fast_C
        if int(o.abi()) != 1:
            raise RuntimeError(f"{LIB}: unexpected ABI {int(o.abi())}")
        _ops = o
    return _ops


def _cfg(env_key: str, dq: int) -> int:
    val = os.environ.get(env_key, "")
    if val:
        return int(val)
    return 2 if dq in (0, 3) else 4


def _w13_cfg(dq: int, ks: int) -> int:
    c = _cfg("DSV41_MXFP4_FAST_DECODE_CFG13", dq)
    return 2 if (ks == 8 and (c & 15) == 4) else c


def _w2_cfg(dq: int, n_local: int) -> int:
    val = os.environ.get("DSV41_MXFP4_FAST_DECODE_CFG2", "")
    if val:
        c = int(val)
    elif n_local == 576:
        # R = 576 / 16 = 36 k16 rows: CR must divide 36 (cfg 6 -> CR=6, TW=1;
        # cfg 0 -> CR=4, TW=1; cfg 1 -> CR=4, TW=2; cfg 3 -> CR=2, TW=1).
        c = 0 if dq in (0, 3) else 6
    else:
        c = 2 if dq in (0, 3) else 4
    if n_local == 576 and (c & 15) not in (0, 1, 3, 6):
        c = (c & ~15) | 6
    return c


def _counters(dev: torch.device) -> torch.Tensor | None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    t = _CTR.get(key)
    if t is None:
        if _capturing():
            return _CTR_CAPTURE.get(dev.index)
        t = torch.zeros(2, dtype=torch.int32, device=dev)
        _CTR[key] = t
    return t


def _verdict(w1_scale: torch.Tensor, w2_scale: torch.Tensor, dq: int) -> bool:
    ptr = w1_scale.data_ptr()
    ok = _VERDICT.get(ptr)
    if ok is None:
        if _capturing():
            return False
        limit = _scale_max_limit(dq)
        hi = max(
            int(w1_scale.view(torch.uint8).max().item()),
            int(w2_scale.view(torch.uint8).max().item()),
        )
        ok = hi <= limit
        _VERDICT[ptr] = ok
        STATS["layers_ok" if ok else "layers_rejected"] += 1
        dev = w1_scale.device
        if dev.type == "cuda" and dev.index not in _CTR_CAPTURE:
            _CTR_CAPTURE[dev.index] = torch.zeros(2, dtype=torch.int32, device=dev)
    return ok


def maybe_apply(
    experts,
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    apply_router_weight_on_input: bool,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
) -> bool:
    """Attempt fast deterministic MXFP4 decode; return True if handled."""
    global _logged
    if not enabled():
        return False
    if getattr(experts, "_uses_post_gemm2_hook", lambda _m: False)(
        hidden_states.shape[0]
    ):
        return False

    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as marlin_mod
    from vllm.scalar_type import ScalarType, scalar_types

    M, K = hidden_states.shape
    max_m = _max_m()
    topk = topk_ids.shape[1]
    if not (0 < M <= max_m and K == K_HIDDEN and topk <= 8):
        return False
    if (
        apply_router_weight_on_input
        or expert_map is not None
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or not topk_weights.is_contiguous()
        or topk_weights.dtype != torch.float32
        or not _gpu_ok(hidden_states)
    ):
        return False
    qtype = ScalarType.from_id(experts.quant_type_id)
    if qtype != scalar_types.float4_e2m1f:
        return False
    if activation is None or not activation.is_gated:
        return False
    if any(
        getattr(experts, attr, None) is not None
        for attr in ("w1_bias", "w2_bias", "g1_alphas", "g2_alphas", "w1_zp", "w2_zp")
    ):
        return False
    w1_scale, w2_scale = experts.w1_scale, experts.w2_scale
    if (
        w1_scale is None
        or w2_scale is None
        or w1_scale.element_size() != 1
        or w2_scale.element_size() != 1
    ):
        return False
    n_local = w2.size(1) * 16
    if (
        n_local not in SUPPORTED_N_LOCAL
        or w1.size(2) != 2 * 2 * n_local
        or w2.size(2) != 2 * K_HIDDEN
    ):
        return False

    prefix_re = os.environ.get("DSV41_MXFP4_FAST_DECODE_PREFIX_RE", "")
    if prefix_re:
        name = str(getattr(experts, "prefix", "") or "")
        if not re.search(prefix_re, name):
            return False

    # In MarlinExperts.apply, intermediate_cache13=workspace2, intermediate_cache2=workspace13.
    cache13 = workspace2
    cache2 = workspace13
    slots = M * topk
    if (
        cache13.numel() < slots * max(2 * n_local, K_HIDDEN)
        or cache2.numel() < slots * n_local
        or not cache13.is_contiguous()
        or not cache2.is_contiguous()
    ):
        return False

    dq = _dq()
    if not _verdict(w1_scale, w2_scale, dq):
        return False

    dev = hidden_states.device
    ctr = _counters(dev)
    if ctr is None:
        STATS["marlin"] += 1
        return False

    ks = _w13_ks()
    cfg13 = _w13_cfg(dq, ks)
    cfg2 = _w2_cfg(dq, n_local)
    o = ops()

    block_size_m = 8
    sorted_token_ids, expert_ids, num_tokens_post_padded = (
        marlin_mod.moe_align_block_size(
            topk_ids, block_size_m, global_num_experts, expert_map
        )
    )

    N2 = 2 * n_local
    part = torch.empty(ks * slots * N2, dtype=torch.float32, device=dev)
    act_in = cache13.reshape(-1)[: slots * N2].view(slots, N2)
    h = cache2.reshape(-1)[: slots * n_local].view(slots, n_local)
    out = cache13.reshape(-1)[: slots * K_HIDDEN].view(slots, K_HIDDEN)
    tw = topk_weights.view(-1)
    s13, s2 = w1_scale.view(torch.uint8), w2_scale.view(torch.uint8)
    try:
        o.gemm(
            hidden_states,
            w1,
            s13,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            tw,
            topk,
            slots,
            K_HIDDEN,
            N2,
            True,
            ks,
            cfg13,
            dq,
            ctr,
            part,
        )
        o.ksum(part, ks, slots, N2, act_in)
        experts.activation(
            activation, h, act_in, topk_ids=topk_ids, expert_map=expert_map
        )
        if os.environ.get("VLLM_DSPARK_ADAPTIVE_DEPTH", ""):
            # Masked verify rows (topk_ids == -1) are skipped by det_align + w2;
            # zero `out` AFTER activation (act_in aliases out on cache13, so
            # zeroing before ksum was clobbered by uninitialized writes).
            out.zero_()
        o.gemm(
            h,
            w2,
            s2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            tw,
            topk,
            slots,
            n_local,
            K_HIDDEN,
            False,
            1,
            cfg2,
            dq,
            ctr,
            out,
        )
    except BaseException:
        if not _capturing():
            ctr.zero_()
        raise

    experts.moe_sum(out.view(M, topk, K_HIDDEN), output, topk_ids, expert_map)
    STATS["fast"] += 1
    if not _logged and not _capturing():
        _logged = True
        logger.info(
            "DSV41_MXFP4_FAST_DECODE active: M=%d N_LOCAL=%d topk=%d dq=%d w13 ks=%d "
            "cfg13=%d cfg2=%d (<= %d rows)",
            M,
            n_local,
            topk,
            dq,
            ks,
            cfg13,
            cfg2,
            max_m,
        )
    return True
