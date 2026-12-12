# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-batch BF16 split-K MoE router GEMM for DeepSeek-V4.1 on sm_80.

Ported from the production V1 ``dsv41_router_mm.py`` kernel (GNmac-lab, MIT)
and adapted cleanly to the vLLM V2 / ``vllm_sm80`` warmup & gate lifecycle.

Computes ``x [M <= 64, K] bf16 @ W [N, K]^T bf16 -> [M, N] fp32`` via an 8-way
split-K Triton tensor-core GEMM plus a deterministic fixed-order reduction.
At DeepSeek-V4.1 decode shapes (``M = 6..24, K = 5120, N = 384`` target and
``N = 128`` DSpark draft), this runs in ~6.4 us on A100 vs ~28-31 us for FP32
cuBLAS SGEMM, and returns standard FP32 logits directly so every target layer
(both modular FITQ/EXL3 and MXFP4 Marlin) and every DSpark draft layer consume
it without any pending-state coupling.

Activated by ``VLLM_DEEPSEEK_V41_FAST_ROUTER=1`` (default off).
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass, field

import torch
from torch import nn

from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.triton_utils import tl, triton

MAX_ROWS = 64
_BN = 64
_BK = 128
_SPLIT = 8
_WARPS = 4
_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


@triton.jit(do_not_specialize=["M"])
def _router_partial(
    x_ptr,
    w_ptr,
    p_ptr,
    M,
    N: tl.constexpr,
    sxm,
    swn,
    KCHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_lo = pid_k * KCHUNK
    sxm64 = sxm.to(tl.int64)
    swn64 = swn.to(tl.int64)
    m64 = offs_m.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    for k0 in range(k_lo, k_lo + KCHUNK, BK):
        offs_k = (k0 + tl.arange(0, BK)).to(tl.int64)
        a = tl.load(
            x_ptr + m64[:, None] * sxm64 + offs_k[None, :],
            mask=m_mask,
            other=0.0,
        )
        b = tl.load(
            w_ptr + n64[None, :] * swn64 + offs_k[:, None],
            mask=n_mask,
            other=0.0,
        )
        acc += tl.dot(a, b)
    tl.store(
        p_ptr + (pid_k.to(tl.int64) * BM + m64[:, None]) * N + n64[None, :],
        acc,
        mask=m_mask & n_mask,
    )


@triton.jit(do_not_specialize=["M"])
def _router_reduce(
    p_ptr,
    o_ptr,
    M,
    N: tl.constexpr,
    BM: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    total = M.to(tl.int64) * N
    m = offs // N
    n = offs % N
    ok = offs < total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(
            p_ptr + (s * BM + m) * N + n,
            mask=ok,
            other=0.0,
        )
    tl.store(o_ptr + offs, acc, mask=ok)


def supports_shape(num_experts: int, hidden_size: int) -> str | None:
    """Why this gate shape cannot run :func:`router_mm`, or None."""
    if num_experts <= 0:
        return f"invalid expert count {num_experts}"
    if hidden_size <= 0 or hidden_size % (_SPLIT * _BK) != 0:
        return (
            f"hidden size {hidden_size} is not a multiple of "
            f"{_SPLIT * _BK}"
        )
    return None


def serves(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``(x, w)`` can take :func:`router_mm`."""
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.shape[1] == w.shape[1]
        and x.shape[1] % (_SPLIT * _BK) == 0
        and x.stride(1) == 1
        and w.stride(1) == 1
    )


def _bm_for(m: int) -> int:
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    return 64


def router_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute ``x @ w.T`` in FP32 via deterministic 8-way split-K Triton GEMM.

    ``x``: ``[M <= 64, K]`` BF16, unit inner stride.
    ``w``: ``[N, K]`` BF16, unit inner stride.
    Returns contiguous ``[M, N]`` FP32.
    """
    m, k = x.shape
    n = w.shape[0]
    bm = _bm_for(m)
    part = torch.empty(_SPLIT * bm, n, dtype=torch.float32, device=x.device)
    out = torch.empty(m, n, dtype=torch.float32, device=x.device)
    kwargs = {} if _INTERPRET else {"num_warps": _WARPS}
    _router_partial[(triton.cdiv(n, _BN), _SPLIT)](
        x,
        w,
        part,
        m,
        n,
        x.stride(0),
        w.stride(0),
        k // _SPLIT,
        BM=bm,
        BN=_BN,
        BK=_BK,
        **kwargs,
    )
    _router_reduce[(triton.cdiv(m * n, 512),)](
        part,
        out,
        m,
        n,
        BM=bm,
        SPLIT=_SPLIT,
        BLOCK=512,
    )
    return out


_ADOPTED: "weakref.WeakSet[nn.Module]" = weakref.WeakSet()
_WARMUP_ROWS = (1, 17, 33)


class FastRouterWarmup(VllmJitKernel["FastRouterWarmup.Key"]):
    """Boot-time compile of :func:`router_mm` for every adopted gate shape
    (target ``N=384`` and DSpark draft ``N=128``) across all three ``BM`` tiers
    (16, 32, 64) before CUDA graph capture."""

    @dataclass(frozen=True)
    class Key:
        rows: int
        outputs: int
        inputs: int
        gate: object = field(compare=False, hash=False, repr=False)

    def get_warmup_keys(self) -> list["FastRouterWarmup.Key"]:
        keys: dict = {}
        for gate in list(_ADOPTED):
            w = gate.weight
            if w.device.type != "cuda":
                continue
            for rows in _WARMUP_ROWS:
                key = self.Key(rows, w.shape[0], w.shape[1], gate)
                keys.setdefault(key, None)
        return list(keys)

    def compile(self, compile_key: "FastRouterWarmup.Key") -> None:
        w = compile_key.gate.weight
        x = torch.zeros(
            compile_key.rows,
            compile_key.inputs,
            dtype=torch.bfloat16,
            device=w.device,
        )
        router_mm(x, w)
        torch.cuda.synchronize(w.device)


FAST_ROUTER_WARMUP = FastRouterWarmup()


def register_warmup(gate: nn.Module) -> None:
    _ADOPTED.add(gate)
    FAST_ROUTER_WARMUP.register_warmup()
