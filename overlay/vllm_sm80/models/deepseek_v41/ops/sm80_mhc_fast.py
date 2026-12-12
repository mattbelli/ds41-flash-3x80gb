# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast pure-FP32 fused delayed mHC on sm_80 (``VLLM_DEEPSEEK_V41_FAST_MHC=1``).

Port of the proven production V1 ``dsv41_mhc_fused.py`` + ``dsv41_mhc_pcfg.py``
kernels onto the V2 ``sm80_model`` / ``sm80_mhc_side`` contract:

- Kernel A (``_fast_mhc_a``): pure FP32, single launch per sublayer boundary
  fusing post-mapping (optional ``DO_POST``), BF16 residual store, carried-pre
  collapse (``HAS_PRE_IN`` or identity stream 0), BF16 collapsed store, ``csq``
  (collapsed squared sum for RMSNorm), ``sq`` (stream squared sum), and split-K
  projection partials ``mix``. High-occupancy decode grids (``80x3`` for
  ``T<=16``, ``20x3`` for ``17<=T<256``) plus the prefill ``pcfg`` tile
  ``(20, 16, 32, 16, 4)`` for ``T>=256`` (1 output tile reading streams once).
- Kernel B (``_fast_mhc_b``):
  - ``PART=1``: chunked RMSNorm (``grid=(T, H // BH)``, e.g. 30 1-warp CTAs at
    ``T=6, H=5120`` -> ~3 us), reading the pre-collapsed BF16 buffer and ``csq``.
  - ``PART=2``: pure-FP32 split reduction + sigmoid + 20-iter Sinkhorn
    (``grid=(T, 1)``, 1 warp/row -> ~6-8 us), deferred via ``sm80_mhc_side``
    beside the sublayer's TP all-reduce so it never clamps ``ring3``.
  - ``PART=0``: both in one launch (``grid=(T, H // BH + 1)``) for prefill or
    when ``VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=0``.

Same contracts, BF16 rounding points, and return tuples as ``ops/sm80_mhc.py``
and ``ops/sm80_mhc_fused.py``. Opt-in behind ``VLLM_DEEPSEEK_V41_FAST_MHC=1``.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch
from triton.language.extra import libdevice

from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.triton_utils import tl, triton
from vllm_sm80.models.deepseek_v41.ops import sm80_mhc_side
from vllm_sm80.models.deepseek_v41.ops.sm80_mhc import mhc_post

__all__ = [
    "FAST_MHC_WARMUP",
    "SUPPORTS_MHC_SIDE_STREAM",
    "mhc_fused_post_pre_delayed",
    "mhc_post",
    "mhc_pre_delayed",
    "register_warmup",
    "supports",
    "tile_config",
]

HC = 4
NOUT = (2 + HC) * HC
SUPPORTS_MHC_SIDE_STREAM = True

PART_BOTH, PART_LAYER_INPUT, PART_COEFFICIENTS = 0, 1, 2
# Representative row counts covering every tile regime (1, 2..16, 17..255, >=256).
WARMUP_ROWS = (1, 6, 24, 256)


def _accurate_math() -> bool:
    """Use CUDA libdevice + hardware BF16 RNE on GPU; interpreter-safe fallbacks
    under ``TRITON_INTERPRET=1`` (CPU unit tests)."""
    return os.environ.get("TRITON_INTERPRET", "0") != "1"


def supports(hc_mult: int, hidden_size: int) -> str | None:
    """None when the fast fused kernels serve these shapes, else the reason."""
    if hc_mult != HC:
        return f"hc_mult {hc_mult}, not {HC}"
    if hidden_size <= 0 or hidden_size % 64 != 0:
        return f"hidden size {hidden_size} is not a multiple of 64"
    return None


def _pick_splits(hidden: int, target_splits: int, bk: int) -> int:
    """Largest divisor of ``hidden // bk`` up to ``target_splits``."""
    assert hidden % bk == 0, f"hidden {hidden} must be divisible by bk {bk}"
    max_s = hidden // bk
    if max_s % target_splits == 0:
        return target_splits
    for s in range(min(target_splits, max_s), 0, -1):
        if max_s % s == 0:
            return s
    return 1


def tile_config(num_tokens: int, hidden: int = 5120) -> tuple[int, int, int, int, int]:
    """``(splits, BT, BO, BK, num_warps)`` swept on sm_80 (Prod V1
    ``dsv41_mhc_fused`` + ``dsv41_mhc_pcfg``)."""
    if num_tokens <= 1:
        splits, bt, bo, bk, nw = 80, 1, 8, 64, 1
    elif num_tokens <= 16:
        splits, bt, bo, bk, nw = 80, 4, 8, 32, 1
    elif num_tokens < 256:
        splits, bt, bo, bk, nw = 20, 8, 8, 32, 2
    else:
        # Prefill pcfg (20, 16, 32, 16, 4): single 32-wide output tile reads
        # residual streams once instead of 3x; 16-token tiles amortize fn reads.
        splits, bt, bo, bk, nw = 20, 16, 32, 16, 4
    splits = _pick_splits(hidden, splits, bk)
    return splits, bt, bo, bk, nw


def _norm_chunk_size(hidden: int) -> int:
    for bh in (1024, 512, 256, 128, 64):
        if hidden % bh == 0:
            return bh
    raise ValueError(f"hidden size {hidden} is not a multiple of 64")


@triton.jit
def _exp(v, ACCURATE: tl.constexpr):
    if ACCURATE:
        return libdevice.exp(v)
    else:
        return tl.exp(v)


@triton.jit
def _rsqrt(v, ACCURATE: tl.constexpr):
    if ACCURATE:
        return libdevice.rsqrt(v)
    else:
        return 1.0 / tl.sqrt(v)


@triton.jit
def _to_bf16(v, ACCURATE: tl.constexpr):
    """Round FP32 ``v`` to BF16 (nearest-even). On CUDA, ``v.to(tl.bfloat16)``
    emits ``cvt.rn.bf16.f32``; under ``TRITON_INTERPRET=1`` emulate RNE since
    the interpreter truncates float32->bfloat16 casts."""
    if ACCURATE:
        return v.to(tl.bfloat16)
    else:
        b = v.to(tl.int32, bitcast=True)
        r = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
        rounded = tl.where(v == v, r.to(tl.float32, bitcast=True), v)
        return rounded.to(tl.bfloat16)


@triton.jit(do_not_specialize=["T"])
def _fast_mhc_a(
    x_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    fn_ptr,
    res_out_ptr,
    col_ptr,
    mix_ptr,
    sq_ptr,
    csq_ptr,
    T,
    H: tl.constexpr,
    NOUT: tl.constexpr,
    HPS: tl.constexpr,
    BT: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
    DO_POST: tl.constexpr,
    HAS_PRE_IN: tl.constexpr,
    ACCURATE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_t = tl.program_id(2)
    offs_t = pid_t * BT + tl.arange(0, BT)
    offs_o = pid_o * BO + tl.arange(0, BO)
    offs_k = tl.arange(0, BK)
    tmask = offs_t < T
    omask = offs_o < NOUT
    t_i64 = offs_t.to(tl.int64)
    t4 = t_i64 * 4
    if DO_POST:
        p0 = tl.load(post_ptr + t4 + 0, mask=tmask, other=0.0)[:, None]
        p1 = tl.load(post_ptr + t4 + 1, mask=tmask, other=0.0)[:, None]
        p2 = tl.load(post_ptr + t4 + 2, mask=tmask, other=0.0)[:, None]
        p3 = tl.load(post_ptr + t4 + 3, mask=tmask, other=0.0)[:, None]
        t16 = t_i64 * 16
        c00 = tl.load(comb_ptr + t16 + 0, mask=tmask, other=0.0)[:, None]
        c01 = tl.load(comb_ptr + t16 + 1, mask=tmask, other=0.0)[:, None]
        c02 = tl.load(comb_ptr + t16 + 2, mask=tmask, other=0.0)[:, None]
        c03 = tl.load(comb_ptr + t16 + 3, mask=tmask, other=0.0)[:, None]
        c10 = tl.load(comb_ptr + t16 + 4, mask=tmask, other=0.0)[:, None]
        c11 = tl.load(comb_ptr + t16 + 5, mask=tmask, other=0.0)[:, None]
        c12 = tl.load(comb_ptr + t16 + 6, mask=tmask, other=0.0)[:, None]
        c13 = tl.load(comb_ptr + t16 + 7, mask=tmask, other=0.0)[:, None]
        c20 = tl.load(comb_ptr + t16 + 8, mask=tmask, other=0.0)[:, None]
        c21 = tl.load(comb_ptr + t16 + 9, mask=tmask, other=0.0)[:, None]
        c22 = tl.load(comb_ptr + t16 + 10, mask=tmask, other=0.0)[:, None]
        c23 = tl.load(comb_ptr + t16 + 11, mask=tmask, other=0.0)[:, None]
        c30 = tl.load(comb_ptr + t16 + 12, mask=tmask, other=0.0)[:, None]
        c31 = tl.load(comb_ptr + t16 + 13, mask=tmask, other=0.0)[:, None]
        c32 = tl.load(comb_ptr + t16 + 14, mask=tmask, other=0.0)[:, None]
        c33 = tl.load(comb_ptr + t16 + 15, mask=tmask, other=0.0)[:, None]
    if HAS_PRE_IN:
        q0 = tl.load(pre_ptr + t4 + 0, mask=tmask, other=0.0)[:, None]
        q1 = tl.load(pre_ptr + t4 + 1, mask=tmask, other=0.0)[:, None]
        q2 = tl.load(pre_ptr + t4 + 2, mask=tmask, other=0.0)[:, None]
        q3 = tl.load(pre_ptr + t4 + 3, mask=tmask, other=0.0)[:, None]

    acc = tl.zeros((BT, BO, BK), tl.float32)
    sq = tl.zeros((BT, BK), tl.float32)
    csq = tl.zeros((BT, BK), tl.float32)
    rbase = t_i64[:, None] * (4 * H)
    xbase = t_i64[:, None] * H
    fbase = offs_o.to(tl.int64)[:, None] * (4 * H)
    store_ok = tmask[:, None] & (pid_o == 0)
    for kk in range(0, HPS, BK):
        h = (pid_s * HPS + kk + offs_k)[None, :]
        lm = tmask[:, None]
        r0 = tl.load(res_ptr + rbase + 0 * H + h, mask=lm, other=0.0).to(tl.float32)
        r1 = tl.load(res_ptr + rbase + 1 * H + h, mask=lm, other=0.0).to(tl.float32)
        r2 = tl.load(res_ptr + rbase + 2 * H + h, mask=lm, other=0.0).to(tl.float32)
        r3 = tl.load(res_ptr + rbase + 3 * H + h, mask=lm, other=0.0).to(tl.float32)
        if DO_POST:
            xv = tl.load(x_ptr + xbase + h, mask=lm, other=0.0).to(tl.float32)
            n0 = _to_bf16(
                tl.fma(c30, r3, tl.fma(c20, r2, tl.fma(c10, r1, tl.fma(p0, xv, c00 * r0)))),
                ACCURATE,
            )
            n1 = _to_bf16(
                tl.fma(c31, r3, tl.fma(c21, r2, tl.fma(c11, r1, tl.fma(p1, xv, c01 * r0)))),
                ACCURATE,
            )
            n2 = _to_bf16(
                tl.fma(c32, r3, tl.fma(c22, r2, tl.fma(c12, r1, tl.fma(p2, xv, c02 * r0)))),
                ACCURATE,
            )
            n3 = _to_bf16(
                tl.fma(c33, r3, tl.fma(c23, r2, tl.fma(c13, r1, tl.fma(p3, xv, c03 * r0)))),
                ACCURATE,
            )
            tl.store(res_out_ptr + rbase + 0 * H + h, n0, mask=store_ok)
            tl.store(res_out_ptr + rbase + 1 * H + h, n1, mask=store_ok)
            tl.store(res_out_ptr + rbase + 2 * H + h, n2, mask=store_ok)
            tl.store(res_out_ptr + rbase + 3 * H + h, n3, mask=store_ok)
            r0 = n0.to(tl.float32)
            r1 = n1.to(tl.float32)
            r2 = n2.to(tl.float32)
            r3 = n3.to(tl.float32)
        if HAS_PRE_IN:
            col = _to_bf16(
                tl.fma(q3, r3, tl.fma(q2, r2, tl.fma(q1, r1, q0 * r0))),
                ACCURATE,
            )
        else:
            col = _to_bf16(r0, ACCURATE)
        tl.store(col_ptr + xbase + h, col, mask=store_ok)
        colf = col.to(tl.float32)
        csq += colf * colf
        sq += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
        fm = omask[:, None]
        f0 = tl.load(fn_ptr + fbase + 0 * H + h, mask=fm, other=0.0)
        f1 = tl.load(fn_ptr + fbase + 1 * H + h, mask=fm, other=0.0)
        f2 = tl.load(fn_ptr + fbase + 2 * H + h, mask=fm, other=0.0)
        f3 = tl.load(fn_ptr + fbase + 3 * H + h, mask=fm, other=0.0)
        acc += r0[:, None, :] * f0[None, :, :]
        acc += r1[:, None, :] * f1[None, :, :]
        acc += r2[:, None, :] * f2[None, :, :]
        acc += r3[:, None, :] * f3[None, :, :]
    res = tl.sum(acc, axis=2)
    T_i64 = tl.cast(T, tl.int64)
    pid_s_i64 = tl.cast(pid_s, tl.int64)
    tl.store(
        mix_ptr + pid_s_i64 * T_i64 * NOUT + t_i64[:, None] * NOUT + offs_o[None, :],
        res,
        mask=tmask[:, None] & omask[None, :],
    )
    smask = tmask & (pid_o == 0)
    tl.store(sq_ptr + pid_s_i64 * T_i64 + t_i64, tl.sum(sq, axis=1), mask=smask)
    tl.store(csq_ptr + pid_s_i64 * T_i64 + t_i64, tl.sum(csq, axis=1), mask=smask)


@triton.jit(do_not_specialize=["T", "S"])
def _fast_mhc_b(
    col_ptr,
    nw_ptr,
    mix_ptr,
    sq_ptr,
    csq_ptr,
    scale_ptr,
    base_ptr,
    li_ptr,
    post_ptr,
    comb_ptr,
    pre_out_ptr,
    T,
    S,
    H: tl.constexpr,
    NOUT: tl.constexpr,
    SP: tl.constexpr,
    BH: tl.constexpr,
    rms_numel,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    norm_eps,
    REPEAT: tl.constexpr,
    PART: tl.constexpr,
    ACCURATE: tl.constexpr,
):
    # PART 1: RMSNorm of one hidden chunk per program.
    # PART 2: split reduction + mixes + pure-FP32 Sinkhorn (one program per token).
    # PART 0: both, Sinkhorn in the extra last program (c == H // BH).
    t = tl.program_id(0)
    c = tl.program_id(1)
    t_i64 = tl.cast(t, tl.int64)
    T_i64 = tl.cast(T, tl.int64)
    offs_s = tl.arange(0, SP)
    smask = offs_s < S
    offs_s_i64 = offs_s.to(tl.int64)
    do_sk = (PART == 2) or ((PART == 0) and (c == H // BH))
    if not do_sk:
        csq = tl.sum(
            tl.load(csq_ptr + offs_s_i64 * T_i64 + t_i64, mask=smask, other=0.0),
            axis=0,
        )
        rn = _rsqrt(csq / H + norm_eps, ACCURATE)
        h = c * BH + tl.arange(0, BH)
        col = tl.load(col_ptr + t_i64 * H + h).to(tl.float32)
        w = tl.load(nw_ptr + h).to(tl.float32)
        tl.store(li_ptr + t_i64 * H + h, _to_bf16(col * rn * w, ACCURATE))
    else:
        sq = tl.sum(
            tl.load(sq_ptr + offs_s_i64 * T_i64 + t_i64, mask=smask, other=0.0),
            axis=0,
        )
        rms = _rsqrt(sq / rms_numel + rms_eps, ACCURATE)
        mbase = offs_s_i64[:, None] * (T_i64 * NOUT) + t_i64 * NOUT
        j4 = tl.arange(0, 4)
        pre = (
            tl.sum(
                tl.load(mix_ptr + mbase + j4[None, :], mask=smask[:, None], other=0.0),
                axis=0,
            )
            * rms
        )
        pst = (
            tl.sum(
                tl.load(
                    mix_ptr + mbase + 4 + j4[None, :], mask=smask[:, None], other=0.0
                ),
                axis=0,
            )
            * rms
        )
        s0 = tl.load(scale_ptr + 0)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)
        b_pre = tl.load(base_ptr + j4)
        b_pst = tl.load(base_ptr + 4 + j4)
        tl.store(
            pre_out_ptr + t_i64 * 4 + j4,
            1.0 / (1.0 + _exp(-(pre * s0 + b_pre), ACCURATE)) + pre_eps,
        )
        tl.store(
            post_ptr + t_i64 * 4 + j4,
            1.0 / (1.0 + _exp(-(pst * s1 + b_pst), ACCURATE)) * post_mult,
        )
        jk = j4[:, None] * 4 + j4[None, :]
        cmix = tl.load(
            mix_ptr
            + offs_s_i64[:, None, None] * (T_i64 * NOUT)
            + t_i64 * NOUT
            + 8
            + jk[None, :, :],
            mask=smask[:, None, None],
            other=0.0,
        )
        cm = tl.sum(cmix, axis=0) * rms * s2 + tl.load(base_ptr + 8 + jk)
        cm = _exp(cm - tl.max(cm, axis=1)[:, None], ACCURATE)
        cm = cm / tl.sum(cm, axis=1)[:, None] + sk_eps
        cm = cm / (tl.sum(cm, axis=0)[None, :] + sk_eps)
        for _ in tl.static_range(REPEAT - 1):
            cm = cm / (tl.sum(cm, axis=1)[:, None] + sk_eps)
            cm = cm / (tl.sum(cm, axis=0)[None, :] + sk_eps)
        tl.store(comb_ptr + t_i64 * 16 + jk, cm)


def _delayed(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor | None,
    comb_res_mix: torch.Tensor | None,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if hc_pre_eps != hc_sinkhorn_eps:
        raise ValueError("The DeepSeek-V4.1 reference uses one hc_eps")
    if sinkhorn_repeat < 1:
        raise ValueError(f"sinkhorn_repeat {sinkhorn_repeat} < 1")
    if residual.dim() != 3:
        raise ValueError(
            f"streams must be [tokens, hc, hidden], got {tuple(residual.shape)}"
        )
    T, hc, hidden = residual.shape
    reason = supports(hc, hidden)
    if reason is not None:
        raise ValueError(f"fast fused delayed mHC: {reason}")
    assert residual.dtype == torch.bfloat16, residual.dtype
    assert fn.dtype == torch.float32 and fn.shape == (NOUT, hc * hidden), (
        fn.dtype,
        fn.shape,
    )
    assert hc_scale.dtype == torch.float32 and hc_base.dtype == torch.float32

    # Join any previous call's deferred coefficients before Kernel A reads them.
    sm80_mhc_side.flush()

    dev = residual.device
    res = residual.contiguous()
    post = torch.empty(T, hc, 1, dtype=torch.float32, device=dev)
    comb = torch.empty(T, hc, hc, dtype=torch.float32, device=dev)
    next_pre = torch.empty(T, hc, dtype=torch.float32, device=dev)
    if T == 0:
        layer_input = torch.empty(0, hidden, dtype=residual.dtype, device=dev)
        return (res if x is None else res.clone()), post, comb, layer_input, next_pre

    do_post = x is not None
    if do_post:
        assert x is not None
        assert x.dtype == torch.bfloat16 and x.shape == (T, hidden), (x.dtype, x.shape)
        assert post_layer_mix is not None and comb_res_mix is not None
        assert (
            post_layer_mix.dtype == torch.float32
            and comb_res_mix.dtype == torch.float32
        )
        res_out = torch.empty_like(res)
        xin = x.reshape(T, hidden).contiguous()
        post_in = post_layer_mix.reshape(T, hc).contiguous()
        comb_in = comb_res_mix.reshape(T, hc * hc).contiguous()
        streams = res_out
    else:
        res_out = res
        xin = post_in = comb_in = res
        streams = res

    has_pre_in = pre_mix is not None
    if has_pre_in:
        assert pre_mix is not None and pre_mix.dtype == torch.float32, pre_mix.dtype
        pre_in = pre_mix.reshape(T, hc).contiguous()
    else:
        pre_in = next_pre  # not read when HAS_PRE_IN=False

    splits, bt, bo, bk, nw = tile_config(T, hidden)
    hps = hidden // splits
    assert hps * splits == hidden and hps % bk == 0

    col = torch.empty(T, hidden, dtype=torch.bfloat16, device=dev)
    mix = torch.empty(splits, T, NOUT, dtype=torch.float32, device=dev)
    sq = torch.empty(splits, T, dtype=torch.float32, device=dev)
    csq = torch.empty(splits, T, dtype=torch.float32, device=dev)
    fnc = fn.contiguous()
    accurate = _accurate_math()

    _fast_mhc_a[(splits, triton.cdiv(NOUT, bo), triton.cdiv(T, bt))](
        xin,
        res,
        post_in,
        comb_in,
        pre_in,
        fnc,
        res_out,
        col,
        mix,
        sq,
        csq,
        T,
        H=hidden,
        NOUT=NOUT,
        HPS=hps,
        BT=bt,
        BO=bo,
        BK=bk,
        DO_POST=do_post,
        HAS_PRE_IN=has_pre_in,
        ACCURATE=accurate,
        num_warps=nw,
    )

    scale = hc_scale.contiguous()
    base = hc_base.contiguous()
    bh = _norm_chunk_size(hidden)
    nch = hidden // bh
    sp = triton.next_power_of_2(splits)
    has_norm = norm_weight is not None
    if has_norm:
        assert norm_weight is not None
        assert norm_weight.dtype == torch.bfloat16, norm_weight.dtype
        nw_t = norm_weight.contiguous()
        layer_input = torch.empty(T, hidden, dtype=torch.bfloat16, device=dev)
    else:
        nw_t = col  # not read when PART=2 only
        layer_input = col

    def _launch_b(part: int) -> None:
        if part == PART_BOTH:
            grid = (T, nch + 1)
        elif part == PART_LAYER_INPUT:
            grid = (T, nch)
        else:
            grid = (T, 1)
        _fast_mhc_b[grid](
            col,
            nw_t,
            mix,
            sq,
            csq,
            scale,
            base,
            layer_input,
            post,
            comb,
            next_pre,
            T,
            splits,
            H=hidden,
            NOUT=NOUT,
            SP=sp,
            BH=bh,
            rms_numel=float(hc * hidden),
            rms_eps=float(rms_eps),
            pre_eps=float(hc_pre_eps),
            sk_eps=float(hc_sinkhorn_eps),
            post_mult=float(hc_post_mult_value),
            norm_eps=float(norm_eps),
            REPEAT=int(sinkhorn_repeat),
            PART=part,
            ACCURATE=accurate,
            num_warps=1,
        )

    if sm80_mhc_side.defers(T, dev):
        if has_norm:
            _launch_b(PART_LAYER_INPUT)
        sm80_mhc_side.defer(lambda: _launch_b(PART_COEFFICIENTS))
    elif has_norm:
        _launch_b(PART_BOTH)
    else:
        _launch_b(PART_COEFFICIENTS)

    return streams, post, comb, layer_input, next_pre


def mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``sm80_mhc.mhc_pre_delayed`` contract: post [T, 4, 1], comb [T, 4, 4],
    layer_input [T, H] BF16, next_pre [T, 4] FP32."""
    _, post, comb, layer_input, next_pre = _delayed(
        None,
        residual,
        None,
        None,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
        norm_eps,
    )
    return post, comb, layer_input, next_pre


def mhc_fused_post_pre_delayed(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    capture_aux: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """``sm80_mhc.mhc_fused_post_pre_delayed`` contract: streams [T, 4, H],
    post [T, 4, 1], comb [T, 4, 4], layer_input [T, H], next_pre [T, 4], and
    aux [T, H] BF16 mean (empty unless ``capture_aux``)."""
    streams, post, comb, layer_input, next_pre = _delayed(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
        norm_eps,
    )
    aux = (
        streams.mean(dim=1)
        if capture_aux
        else streams.new_empty(0, streams.shape[-1])
    )
    return streams, post, comb, layer_input, next_pre, aux


_WARMUP_SHAPES: set[tuple[int, int]] = set()


class FastMhcWarmup(VllmJitKernel["FastMhcWarmup.Key"]):
    """Boot-time Triton compile of ``_fast_mhc_a`` and ``_fast_mhc_b`` across
    every tile regime (1, 2..16, 17..255, >=256), ``do_post``/``has_pre_in``
    combinations, and both inline and side-stream ``PART`` modes so CUDA graph
    capture never triggers JIT compilation."""

    @dataclass(frozen=True)
    class Key:
        rows: int
        hidden: int
        sinkhorn_repeat: int

    def get_warmup_keys(self, vllm_config) -> list["FastMhcWarmup.Key"]:
        sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
        # One representative row per tile config plus every capture size that
        # can hit a distinct specialization (e.g. T=1, 6, 24, 256).
        keys: dict[tuple[tuple[int, int, int, int, int], bool, int, int], FastMhcWarmup.Key] = {}
        shapes = sorted(_WARMUP_SHAPES) or [(5120, 20)]
        cand_rows = sorted({int(s) for s in sizes if int(s) >= 1}.union(WARMUP_ROWS))
        for hidden, sink in shapes:
            for r in cand_rows:
                side_ok = r <= sm80_mhc_side.MAX_ROWS
                sig = (tile_config(r, hidden), side_ok, hidden, sink)
                keys.setdefault(sig, self.Key(r, hidden, sink))
        return list(keys.values())

    def compile(self, compile_key: "FastMhcWarmup.Key") -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        T = compile_key.rows
        hidden = compile_key.hidden
        sink = compile_key.sinkhorn_repeat
        bf16 = torch.bfloat16
        common = (
            torch.zeros(NOUT, HC * hidden, dtype=torch.float32, device=dev),
            torch.ones(3, dtype=torch.float32, device=dev),
            torch.zeros(NOUT, dtype=torch.float32, device=dev),
            1e-20,
            1e-6,
            1e-6,
            2.0,
            sink,
        )
        residual = torch.zeros(T, HC, hidden, dtype=bf16, device=dev)
        norm = torch.ones(hidden, dtype=bf16, device=dev)
        carried = torch.full((T, HC), 0.25, dtype=torch.float32, device=dev)
        scopes = [contextlib.nullcontext()]
        if sm80_mhc_side.IN_USE and T <= sm80_mhc_side.MAX_ROWS:
            scopes.append(sm80_mhc_side.LAYER)
        for scope in scopes:
            with scope:
                for pre_mix in (None, carried):
                    mhc_pre_delayed(residual, *common, pre_mix=pre_mix, norm_weight=norm)
                    mhc_fused_post_pre_delayed(
                        torch.zeros(T, hidden, dtype=bf16, device=dev),
                        residual,
                        torch.ones(T, HC, 1, dtype=torch.float32, device=dev),
                        torch.full((T, HC, HC), 0.25, dtype=torch.float32, device=dev),
                        *common,
                        pre_mix=pre_mix,
                        norm_weight=norm,
                    )
        torch.cuda.synchronize(dev)


FAST_MHC_WARMUP = FastMhcWarmup()


def register_warmup(hidden_size: int, sinkhorn_iters: int) -> None:
    _WARMUP_SHAPES.add((int(hidden_size), int(sinkhorn_iters)))
    FAST_MHC_WARMUP.register_warmup()
