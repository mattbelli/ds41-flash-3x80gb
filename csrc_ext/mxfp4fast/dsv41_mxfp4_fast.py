# SPDX-License-Identifier: Apache-2.0
"""dsv41_mxfp4_fast.py - fast deterministic MXFP4 MoE decode for DeepSeek V4.1 Flash at TP3 on sm_80
(ds41-opt3 / opt3-mxfp4, 2026-11-26). Installed at /opt/dsv41-mxfp4-fast/ and loaded by
vllm/model_executor/layers/fused_moe/experts/marlin_moe.py only when DSV41_MXFP4_FAST_DECODE=1
(patch_mxfp4_fast_decode.py). Default off: the module is never imported and vLLM's Marlin path is unchanged.

When on, fused_marlin_moe calls with M <= DSV41_MXFP4_FAST_DECODE_MAX_M rows (default 32: every decode / DSpark
verify graph, max 24 rows) replace the two Marlin GEMMs with the _dsv41_mxfp4_fast_C kernels (port of vllm-sm80
dsv4_moe mxfp4_decode_v2.cu), reading the SAME Marlin-packed MXFP4 weights and e8m0 scales (no copy, no new VRAM
beyond a 2-int counter per stream and the per-call fp32 split-K partials, <= 4.7 MiB at 32 rows):
    w13 GEMM (split-K, fp32 partials) -> ksum (fixed order, bf16) -> the caller's activation (unchanged:
    silu_and_mul_with_clamp, limit 10) -> w2 GEMM (router weight applied like Marlin) -> the caller's moe_sum.
M > MAX_M (prefill) keeps Marlin, i.e. the deterministic _mxfix_C kernel when DSV41_MXFP4_DET=1.

Eligible calls (anything else returns None = Marlin): bf16 activations, float4_e2m1f weights with e8m0 scales, no
bias / zero points / global scales / act-order / 8-bit activations, router weight on the output, block size 8,
no expert_map, hidden 5120 and local intermediate 768 (the compiled TP3 shapes), sm_8x, and a layer whose e8m0
scales passed the range check (dq 0: max <= 128; dq 1-3: max <= 254). The check runs once per layer at load
(register(), outside CUDA-graph capture); a layer first seen inside a capture is left on Marlin.

Knobs (engine env): DSV41_MXFP4_FAST_DECODE_MAX_M (32), _DQ (2: no per-weight multiply; 0 = v1 dequant,
bitwise like the source's v1), _W13_KS (4 or 8 split-K slices for w13), _CFG13 / _CFG2 ((CR, TW) variant, see the
.cu; default: the source's choice for its dq and M), _PREFIX_RE (only layers whose name matches; default all,
which includes the DSpark drafter's MXFP4 MoE), DSV41_MXFP4_FAST_LIB (library path).
"""
from __future__ import annotations

import os
import re

import torch

LIB = os.environ.get("DSV41_MXFP4_FAST_LIB", "/opt/dsv41-mxfp4-fast/_dsv41_mxfp4_fast_C.abi3.so")
ON = os.environ.get("DSV41_MXFP4_FAST_DECODE", "0") == "1"
MAX_M = int(os.environ.get("DSV41_MXFP4_FAST_DECODE_MAX_M", "32"))
DQ = int(os.environ.get("DSV41_MXFP4_FAST_DECODE_DQ", "2"))
W13_KS = int(os.environ.get("DSV41_MXFP4_FAST_DECODE_W13_KS", "4"))
PREFIX_RE = os.environ.get("DSV41_MXFP4_FAST_DECODE_PREFIX_RE", "")
_CFG13 = os.environ.get("DSV41_MXFP4_FAST_DECODE_CFG13", "")
_CFG2 = os.environ.get("DSV41_MXFP4_FAST_DECODE_CFG2", "")

if W13_KS not in (4, 8):
    raise ValueError(f"DSV41_MXFP4_FAST_DECODE_W13_KS={W13_KS}: compiled for 4 or 8")
if DQ not in (0, 1, 2, 3):
    raise ValueError(f"DSV41_MXFP4_FAST_DECODE_DQ={DQ}: 0..3")
K_HIDDEN, N_LOCAL = 5120, 768  # compiled shapes: w13 [K=5120, N=1536], w2 [K=768, N=5120]
SCALE_MAX = 128 if DQ == 0 else 254
STATS = {"fast": 0, "marlin": 0, "layers_ok": 0, "layers_rejected": 0}

_ops = None
_VERDICT: dict[int, bool] = {}            # w13 scale data_ptr -> layer may use the fast path
_CTR: dict[tuple[int, int], torch.Tensor] = {}   # (device, stream) -> 2 int32 work counters
_CTR_CAPTURE: dict[int, torch.Tensor] = {}       # device -> counters for streams first seen inside a capture
_logged = False

try:
    from vllm.logger import init_logger

    logger = init_logger("dsv41_mxfp4_fast")
except Exception:  # noqa: BLE001
    import logging

    logger = logging.getLogger("dsv41_mxfp4_fast")


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001  (no CUDA runtime)
        return False


def _gpu_ok(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] == 8  # sm_80 cubin (runs on sm_8x)


def ops():
    """Load the library once and check its ABI. Raises (engine start fails) if the switch is on and it is broken."""
    global _ops
    if _ops is None:
        torch.ops.load_library(LIB)
        o = torch.ops._dsv41_mxfp4_fast_C
        if int(o.abi()) != 1:
            raise RuntimeError(f"{LIB}: unexpected _dsv41_mxfp4_fast_C ABI {int(o.abi())}")
        _ops = o
    return _ops


def _cfg(env: str, m: int) -> int:
    if env:
        return int(env)
    # the source's tile choice (dsv4_mxfp4_decode._try_run_v2) for M <= 64: (CR=8, TW=1) for dq 0/3,
    # (CR=16, TW=1) otherwise; (CR=16) does not divide R=40 (w13 KS=8)
    return 2 if DQ in (0, 3) else 4


def _w13_cfg(m: int) -> int:
    c = _cfg(_CFG13, m)
    return 2 if (W13_KS == 8 and (c & 15) == 4) else c


def _counters(dev: torch.device) -> torch.Tensor | None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    t = _CTR.get(key)
    if t is None:
        if _capturing():
            return _CTR_CAPTURE.get(dev.index)
        t = torch.zeros(2, dtype=torch.int32, device=dev)
        _CTR[key] = t
    return t


def _scale_max(s: torch.Tensor) -> int:
    return int(s.view(torch.uint8).max().item())


def register(layer) -> bool:
    """Called once per Marlin MXFP4 MoE layer right after its staged repack (load time, outside graph capture):
    loads the library (fails the start if it is broken), checks the e8m0 range, allocates the capture counters."""
    if not ON:
        return False
    o = ops()  # noqa: F841
    s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    name = str(getattr(layer, "layer_name", "") or getattr(layer, "prefix", ""))
    ok = True
    why = ""
    if PREFIX_RE and not re.search(PREFIX_RE, name):
        ok, why = False, f"not matched by DSV41_MXFP4_FAST_DECODE_PREFIX_RE={PREFIX_RE!r}"
    elif s13.element_size() != 1 or s2.element_size() != 1:
        ok, why = False, "scales are not e8m0 bytes"
    else:
        hi = max(_scale_max(s13), _scale_max(s2))
        if hi > SCALE_MAX:
            ok, why = False, f"e8m0 scale {hi} > {SCALE_MAX} (dq {DQ})"
    _VERDICT[s13.data_ptr()] = ok
    STATS["layers_ok" if ok else "layers_rejected"] += 1
    dev = s13.device
    if dev.type == "cuda" and dev.index not in _CTR_CAPTURE:
        _CTR_CAPTURE[dev.index] = torch.zeros(2, dtype=torch.int32, device=dev)
    logger.info("DSV41_MXFP4_FAST_DECODE: %s %s%s", name or "MoE layer", "fast decode <= %d rows" % MAX_M
                if ok else "stays on Marlin: ", "" if ok else why)
    return ok


def _verdict(w1_scale: torch.Tensor) -> bool:
    ok = _VERDICT.get(w1_scale.data_ptr())
    if ok is None:  # not registered (another loader path): check now, never inside a capture
        if _capturing():
            return False
        ok = _scale_max(w1_scale) <= SCALE_MAX
        _VERDICT[w1_scale.data_ptr()] = ok
    return ok


def eligible(*, hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, quant_type, bias1, bias2,
             global_scale1, global_scale2, input_global_scale1, input_global_scale2, w1_zeros, w2_zeros,
             g_idx1, g_idx2, sort_indices1, sort_indices2, expert_map, apply_router_weight_on_input,
             block_size_m, input_dtype, is_k_full, activation, intermediate_cache13, intermediate_cache2,
             topk) -> bool:
    from vllm.scalar_type import scalar_types

    M, K = hidden_states.shape
    if not (ON and 0 < M <= MAX_M and K == K_HIDDEN and block_size_m == 8 and topk <= 8):
        return False
    if quant_type != scalar_types.float4_e2m1f or hidden_states.dtype != torch.bfloat16:
        return False
    if input_dtype is not None or apply_router_weight_on_input or not is_k_full or expert_map is not None:
        return False
    if any(t is not None for t in (bias1, bias2, global_scale1, global_scale2, input_global_scale1,
                                   input_global_scale2, w1_zeros, w2_zeros)):
        return False
    if any(t is not None and t.numel() > 0 for t in (g_idx1, g_idx2, sort_indices1, sort_indices2)):
        return False
    if activation is None or not activation.is_gated:
        return False
    if w2.size(1) * 16 != N_LOCAL or w1.size(2) != 2 * 2 * N_LOCAL or w2.size(2) != 2 * K_HIDDEN:
        return False
    if w1_scale.element_size() != 1 or w2_scale.element_size() != 1:
        return False
    if not (hidden_states.is_contiguous() and topk_weights.is_contiguous() and topk_weights.dtype == torch.float32
            and _gpu_ok(hidden_states)):
        return False
    slots = M * topk
    if intermediate_cache13 is None or intermediate_cache2 is None:
        return False
    if (intermediate_cache13.numel() < slots * max(2 * N_LOCAL, K_HIDDEN)
            or intermediate_cache2.numel() < slots * N_LOCAL
            or not intermediate_cache13.is_contiguous() or not intermediate_cache2.is_contiguous()):
        return False
    return _verdict(w1_scale)


def run(*, hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, sorted_token_ids, expert_ids,
        num_tokens_post_padded, intermediate_cache13, intermediate_cache2, activate) -> torch.Tensor | None:
    """Returns the [M * topk, K] w2 output (router weights applied) for the caller's moe_sum, or None."""
    global _logged
    dev = hidden_states.device
    ctr = _counters(dev)
    if ctr is None:
        STATS["marlin"] += 1
        return None
    o = ops()
    M = hidden_states.size(0)
    topk = topk_ids.size(1)
    slots = M * topk
    N2 = 2 * N_LOCAL
    ks = W13_KS
    part = torch.empty(ks * slots * N2, dtype=torch.float32, device=dev)
    act_in = intermediate_cache13.reshape(-1)[: slots * N2].view(slots, N2)
    h = intermediate_cache2.reshape(-1)[: slots * N_LOCAL].view(slots, N_LOCAL)
    out = intermediate_cache13.reshape(-1)[: slots * K_HIDDEN].view(slots, K_HIDDEN)
    tw = topk_weights.view(-1)
    s13, s2 = w1_scale.view(torch.uint8), w2_scale.view(torch.uint8)
    try:
        o.gemm(hidden_states, w1, s13, sorted_token_ids, expert_ids, num_tokens_post_padded, tw, topk, slots,
               K_HIDDEN, N2, True, ks, _w13_cfg(M), DQ, ctr, part)
        o.ksum(part, ks, slots, N2, act_in)
        activate(h, act_in)
        o.gemm(h, w2, s2, sorted_token_ids, expert_ids, num_tokens_post_padded, tw, topk, slots,
               N_LOCAL, K_HIDDEN, False, 1, _cfg(_CFG2, M), DQ, ctr, out)
    except BaseException:
        # a w13 launch without its w2 partner would leave the w13 counter non-zero for the next call
        if not _capturing():
            ctr.zero_()
        raise
    STATS["fast"] += 1
    if not _logged and not _capturing():
        _logged = True
        logger.info("DSV41_MXFP4_FAST_DECODE active: M=%d topk=%d dq=%d w13 ks=%d cfg13=%d cfg2=%d (<= %d rows; "
                    "larger batches keep Marlin)", M, topk, DQ, ks, _w13_cfg(M), _cfg(_CFG2, M), MAX_M)
    return out
