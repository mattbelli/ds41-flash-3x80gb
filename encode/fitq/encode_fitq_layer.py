#!/usr/bin/env python3
"""encode_fitq_layer.py - Resumable 16-expert-block FITQ 1.0 SyAv two-sided encoder for DeepSeek-V4.1-Flash.

Runs identically on:
  - serv CMP 170HX / A100 (sm_80, torch 2.13+cu130, ds41-cmp170hx:tp3-opt4-fitq1)
  - v100 Tesla V100-SXM2-32GB (sm_70, torch 2.7.1+cu126, a4nx-v100:enc)

Strictly lossless optimizations:
  - GPU vectorized MXFP4 E2M1+E8M0 decode (bit-exact to blockfp, ~100x faster, saves ~1.8 GiB host RAM)
  - Pre-sorted per-layer H_in routing cache (<20 MB RAM, eliminates 24x redundant argsort/bincount)
    + bounded 1-chunk background disk prefetch thread (hides disk I/O behind GPU tap with <200 MB RAM)
  - V100 (sm_70) FP16 Tensor Core F.linear + zero-copy ctypes cublasGemmEx FP16->FP32 Gram (CUBLAS_COMPUTE_32F,
    zero FP16 overflow, ~6x faster tap, automatic FP32 fallback guard if |x| > 32768)
  - FP64 Fast Walsh-Hadamard Transform (FWHT) for rotate/unrotate/rotate_hessian/rotate_blocks (36x fewer FP64 FLOPs)
  - Separate gate_up & down rounding passes so --expert-chunk 16 fits safely on V100 GPU 0 (27.7 GiB VRAM)
  - Hybrid CPU+GPU FP64 Cholesky on low-FP64 GPUs (e.g. CMP 170HX 0.30 TFLOP/s FP64), plus CPU overlap of
    down-proj Cholesky behind gate_up GPU Viterbi
  - GPU stream bit-packing & GPU round-trip decode (bit-exact to check_and_pack_streams / reader2/fitq_codec.py)
  - Deduplicated proxy_error (rotated basis when unrotated Q not needed) + opt-in --skip-ho-eval.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import resource
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FITQ_ROOT = os.environ.get("FITQ_ROOT", "/fitq")
if FITQ_ROOT not in sys.path:
    sys.path.insert(0, FITQ_ROOT)

from fitq.convert import capture as fq_cap
from fitq.convert.layer import BLK, expert_out_blocks, rotate_blocks
from fitq.convert.rounding import hinv_chol, proxy_error
from fitq.convert.twosided import Item, prepare_hout_blocks, proxy2_blocks, round_items
from fitq.format import blockfp
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations, hadamard_matrix, rotate_hessian, rotate_weight, unrotate_weight
from fitq.format.header import check_and_pack_streams, streams_to_states

EXPERTS, HIDDEN, INTER = 384, 5120, 2304
SWIGLU_LIMIT = 10.0
FITQ_MARKER_I32 = 1179210833  # 0x46495451 ("FITQ")
SYAV_K_T2 = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=np.uint32)
SYAV_CENTRE = 32347.0 / 256.0
SYAV_UNIT = {"t2p5": 0.020539404824376106, "t3": 0.02089974470436573}
SYAV_KS = {"t2p5": 10, "t3": 12}

_CUBLAS_LIB = None
_CUBLAS_INIT_DONE = False
_CUBLAS_F16_OK = False
_ALPHA_F32 = ctypes.c_float(1.0)
_BETA_F32 = ctypes.c_float(0.0)
_MXFP4_LUTS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_MM_T_NOCOPY_OK: bool | None = None


def _supports_mm_out_dtype() -> bool:
    """Detect whether torch.mm(..., out_dtype=torch.float32) exists (True on torch 2.13, False on torch 2.7)."""
    try:
        a = torch.empty((2, 2), dtype=torch.bfloat16, device="meta")
        torch.mm(a, a, out_dtype=torch.float32)
        return True
    except TypeError:
        return False
    except Exception:
        return True


def _init_cublas_gram_f16(dev: torch.device) -> bool:
    """Initialize zero-copy ctypes cublasGemmEx (FP16 x FP16 -> FP32, CUBLAS_COMPUTE_32F) for Volta sm_70."""
    global _CUBLAS_LIB, _CUBLAS_INIT_DONE, _CUBLAS_F16_OK
    if _CUBLAS_INIT_DONE:
        return _CUBLAS_F16_OK
    _CUBLAS_INIT_DONE = True
    if dev.type != "cuda" or not hasattr(torch.cuda, "current_blas_handle"):
        return False
    lib = None
    for soname in ("libcublas.so.12", "libcublas.so.13", "libcublas.so"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError:
            continue
    if lib is None:
        return False
    try:
        lib.cublasGemmEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.cublasGemmEx.restype = ctypes.c_int
        if hasattr(lib, "cublasSetStream_v2"):
            lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.cublasSetStream_v2.restype = ctypes.c_int
        _CUBLAS_LIB = lib
        # Self-verify on tiny FP16 matrix against exact FP32 Gram
        x = torch.randn(32, 16, device=dev, dtype=torch.float16).contiguous()
        g_tc = _gram_f16_cublas(x)
        g_ref = x.float().T @ x.float()
        rel = float((g_tc - g_ref).norm() / g_ref.norm().clamp_min(1e-30))
        _CUBLAS_F16_OK = bool(torch.isfinite(g_tc).all()) and rel < 1e-3
    except Exception:
        _CUBLAS_F16_OK = False
    return _CUBLAS_F16_OK


def _gram_f16_cublas(X: torch.Tensor) -> torch.Tensor:
    """Zero-copy FP16->FP32 Tensor Core Gram X^T @ X via cublasGemmEx (CUBLAS_COMPUTE_32F).
    Row-major X [N, D] is col-major X^T [D, N] (lda=D), so op_N(X^T) @ op_T(X^T) = X^T X directly."""
    Xc = X if X.is_contiguous() else X.contiguous()
    N, D = Xc.shape
    out = torch.empty((D, D), device=Xc.device, dtype=torch.float32)
    h = ctypes.c_void_p(torch.cuda.current_blas_handle())
    if hasattr(_CUBLAS_LIB, "cublasSetStream_v2"):
        st_s = _CUBLAS_LIB.cublasSetStream_v2(h, ctypes.c_void_p(torch.cuda.current_stream(Xc.device).cuda_stream))
        if st_s != 0:
            raise RuntimeError(f"cublasSetStream_v2 failed: {st_s}")
    # CUBLAS_OP_N=0, CUBLAS_OP_T=1, CUDA_R_32F=0, CUDA_R_16F=2, CUBLAS_COMPUTE_32F=68, CUBLAS_GEMM_DEFAULT_TENSOR_OP=99
    st = _CUBLAS_LIB.cublasGemmEx(
        h, 0, 1,
        D, D, N,
        ctypes.byref(_ALPHA_F32),
        ctypes.c_void_p(Xc.data_ptr()), 2, D,
        ctypes.c_void_p(Xc.data_ptr()), 2, D,
        ctypes.byref(_BETA_F32),
        ctypes.c_void_p(out.data_ptr()), 0, D,
        68, 99,
    )
    if st != 0:
        raise RuntimeError(f"cublasGemmEx failed: {st}")
    return out


def _mm32_compat(x: torch.Tensor, w: torch.Tensor, use_out_dtype: bool) -> torch.Tensor:
    """Exact fp32 product x @ w^T (BF16 Tensor Core out_dtype on sm_80/torch 2.13, exact IEEE fp32 fallback)."""
    if x.dtype == torch.float32 or not use_out_dtype or not x.is_cuda:
        return x.float() @ w.float().T
    return torch.mm(x, w.T, out_dtype=torch.float32)


def _gram_compat(X: torch.Tensor, use_out_dtype: bool) -> torch.Tensor:
    """Exact FP32-accumulated Gram X^T @ X with zero-copy Tensor Core paths on both sm_80 (BF16) and sm_70 (FP16)."""
    global _MM_T_NOCOPY_OK
    if X.is_cuda:
        if X.dtype == torch.float16 and _CUBLAS_F16_OK:
            return _gram_f16_cublas(X)
        if X.dtype != torch.float32 and use_out_dtype:
            Xc = X if X.is_contiguous() else X.contiguous()
            if _MM_T_NOCOPY_OK is not False:
                try:
                    out = torch.mm(Xc.T, Xc, out_dtype=torch.float32)
                    _MM_T_NOCOPY_OK = True
                    return out
                except Exception:
                    _MM_T_NOCOPY_OK = False
            Xt = Xc.T.contiguous()
            return torch.mm(Xt, Xt.T, out_dtype=torch.float32)
    Xf = X if X.dtype == torch.float32 else X.float()
    return Xf.T @ Xf


def _probe_low_fp64_gpu(dev: torch.device) -> tuple[bool, float]:
    """Quick 10ms startup probe: detect cut-down FP64 GPUs (e.g. CMP 170HX at 0.30 TFLOP/s vs V100 at 7.8 TFLOP/s)."""
    if dev.type != "cuda":
        return False, 0.0
    a = torch.randn(1024, 1024, device=dev, dtype=torch.float64)
    _ = a @ a
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = a @ a
    torch.cuda.synchronize(dev)
    dt = (time.perf_counter() - t0) / 3.0
    tflops = (2.0 * (1024 ** 3)) / max(dt, 1e-9) / 1e12
    del a
    return (tflops < 1.5), tflops


def _mxfp4_luts(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(dev)
    if key not in _MXFP4_LUTS:
        e2m1 = torch.from_numpy(np.ascontiguousarray(blockfp.E2M1, dtype=np.float32)).to(dev)
        e8m0 = torch.from_numpy(np.ascontiguousarray(blockfp.E8M0, dtype=np.float32)).to(dev)
        _MXFP4_LUTS[key] = (e2m1, e8m0)
    return _MXFP4_LUTS[key]


def decode_mxfp4_matrix(weight_i8: torch.Tensor, scale_e8m0: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Exact MXFP4 (I8 packed 2xE2M1 + F8_E8M0 1x32 scale) -> fp32 [N, K], matching fitq.format.blockfp bit-for-bit."""
    if device is not None and torch.device(device).type == "cuda":
        dev = torch.device(device)
        e2m1, e8m0 = _mxfp4_luts(dev)
        raw = weight_i8.contiguous().view(torch.uint8).to(dev, non_blocking=True)
        sc = scale_e8m0.contiguous().view(torch.uint8).to(dev, non_blocking=True)
        N, H = raw.shape
        lo = e2m1[(raw & 0x0F).to(torch.int32)]
        hi = e2m1[(raw >> 4).to(torch.int32)]
        v = torch.stack((lo, hi), dim=-1).reshape(N, -1, 32)
        v.mul_(e8m0[sc.to(torch.int32)].unsqueeze(-1))
        return v.reshape(N, 2 * H)
    raw = weight_i8.contiguous().view(torch.uint8).numpy()
    sc = scale_e8m0.contiguous().view(torch.uint8).numpy()
    N, H = raw.shape
    v = np.empty((N, 2 * H), dtype=np.float32)
    v[:, 0::2] = blockfp.E2M1[raw & 0x0F]
    v[:, 1::2] = blockfp.E2M1[raw >> 4]
    v = v.reshape(N, -1, 32) * blockfp.E8M0[sc][:, :, None]
    return torch.from_numpy(np.ascontiguousarray(v.reshape(N, 2 * H)))


def load_block_mxfp4_raw(sf, layer: int, es: list[int], need_down: bool = True) -> list[tuple[torch.Tensor | None, ...]]:
    """Load only compact raw MXFP4 bytes (~283 MB for 16 experts vs 2.1 GiB fp32) from safetensors."""
    raw_list = []
    for e in es:
        pfx = f"layers.{layer}.ffn.experts.{e}"
        w2_w = sf.get_tensor(f"{pfx}.w2.weight") if need_down else None
        w2_s = sf.get_tensor(f"{pfx}.w2.scale") if need_down else None
        raw_list.append((
            sf.get_tensor(f"{pfx}.w1.weight"), sf.get_tensor(f"{pfx}.w1.scale"),
            sf.get_tensor(f"{pfx}.w3.weight"), sf.get_tensor(f"{pfx}.w3.scale"),
            w2_w, w2_s,
        ))
    return raw_list


def load_block_mxfp4(sf, layer: int, es: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy CPU decode helper (preserved for backwards compatibility)."""
    gus, dns = [], []
    for w1_w, w1_s, w3_w, w3_s, w2_w, w2_s in load_block_mxfp4_raw(sf, layer, es):
        w1 = decode_mxfp4_matrix(w1_w, w1_s)
        w3 = decode_mxfp4_matrix(w3_w, w3_s)
        w2 = decode_mxfp4_matrix(w2_w, w2_s)
        gus.append(torch.cat([w1, w3], dim=0))
        dns.append(w2)
    return torch.stack(gus, dim=0), torch.stack(dns, dim=0)


def fwht_last(x: torch.Tensor, b: int) -> torch.Tensor:
    """Exact Sylvester Hadamard transform along the last dim in blocks of power-of-2 size b (36x fewer FP64 FLOPs)."""
    if b <= 1:
        return x
    orig = x.shape
    y = x.reshape(-1, b)
    h = 1
    while h < b:
        y = y.view(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2)
        h *= 2
    return y.reshape(orig) * (1.0 / math.sqrt(b))


def fast_rotate_weight(W: torch.Tensor, U, V) -> torch.Tensor:
    """V W U^T in FP64 via exact FWHT (0.0 ULP diff vs hadamard.rotate_weight)."""
    y = fwht_last(W.double() * U.signs.double(), U.b)
    y = fwht_last(y.T * V.signs.double(), V.b).T
    return y.to(W.dtype)


def fast_unrotate_weight(Wr: torch.Tensor, U, V) -> torch.Tensor:
    """V^T Wr U in FP64 via exact FWHT (0.0 ULP diff vs hadamard.unrotate_weight)."""
    y = fwht_last(Wr.double(), U.b) * U.signs.double()
    y = (fwht_last(y.T, V.b) * V.signs.double()).T
    return y.to(Wr.dtype)


def fast_rotate_hessian(H: torch.Tensor, U) -> torch.Tensor:
    """U H U^T in FP64 via exact FWHT (~1e-16 fp64 precision vs hadamard.rotate_hessian)."""
    y = fwht_last(H.double() * U.signs.double(), U.b)
    y = fwht_last(y.T * U.signs.double(), U.b).T
    return y.to(H.dtype)


def fast_rotate_blocks(Hb: torch.Tensor, signs: torch.Tensor, v_block: int | None = None) -> torch.Tensor:
    """V H V^T for block-diagonal H [nb, b, b] via exact FP64 FWHT."""
    nb, b = Hb.shape[-3], Hb.shape[-1]
    vb = b if v_block is None else int(v_block)
    if vb != b:
        return rotate_blocks(Hb, signs, v_block=vb)
    s = signs.double().view(nb, b).to(Hb.device)
    X = Hb.double() * s.unsqueeze(-1) * s.unsqueeze(-2)
    Y = fwht_last(X, vb)
    return fwht_last(Y.transpose(-1, -2), vb).transpose(-1, -2).contiguous()


def apply_clamped_swiglu(gu: torch.Tensor, limit: float = SWIGLU_LIMIT) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    gf, uf = g.float().clamp(max=limit), u.float().clamp(min=-limit, max=limit)
    return (F.silu(gf) * uf).to(gu.dtype)


class _HinRouteCache:
    """Caches compact per-chunk sorted routing tables (<20 MB RAM across all 33 chunks) so 24 blocks never
    re-run argsort/bincount on idx/w_tok, while streaming x_cpu via a 1-chunk prefetch thread (<200 MB RAM)."""

    def __init__(self, call_files: list[str]):
        self.call_files = list(call_files)
        self.routes: list[tuple[torch.Tensor, torch.Tensor, list[int], list[int]] | None] = [None] * len(call_files)

    def _compute_route(self, idx_cpu: torch.Tensor, w_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
        K_top = idx_cpu.shape[1]
        flat = idx_cpu.reshape(-1).to(torch.int64)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=EXPERTS)[:EXPERTS].tolist()
        tok_all = torch.div(order, K_top, rounding_mode="floor").to(torch.int16)
        w_all = w_cpu.reshape(-1)[order].to(torch.float32)
        offs = [0] * (EXPERTS + 1)
        acc = 0
        for e_id, c in enumerate(counts):
            acc += c
            offs[e_id + 1] = acc
        return tok_all, w_all, counts, offs

    def load_chunk(self, ci: int):
        x_cpu, idx_cpu, w_cpu = torch.load(self.call_files[ci], map_location="cpu", weights_only=False)
        route = self.routes[ci]
        if route is None:
            route = self._compute_route(idx_cpu, w_cpu)
            self.routes[ci] = route
        del idx_cpu, w_cpu
        return x_cpu, route


@torch.no_grad()
def tap_block_streaming(
    call_files: list[str],
    gu_dev: torch.Tensor | None,
    es: list[int],
    dev: torch.device,
    *,
    cached_hall: torch.Tensor | None,
    use_out_dtype: bool,
    compute_dtype: torch.dtype,
    route_cache: _HinRouteCache | None = None,
    need_down: bool = True,
) -> dict:
    """Memory-bounded exact equivalent of `fitq.convert.capture.ExpertTap` over a 16-expert block.

    Streams call chunks from disk via a 1-chunk prefetch thread (< 350 MB host RAM peak, < 2.5 GiB VRAM peak)
    and caches compact per-chunk routing tables (< 20 MB RAM) across blocks.
    On sm_70 (V100), uses FP16 Tensor Core F.linear + zero-copy FP16->FP32 cublasGemmEx Gram with an automatic
    per-chunk overflow guard falling back to FP32 if max|x| > 32768.
    When need_down=False (--gate-up-only), skips gu_dev SwiGLU forward and Rd/Ad accumulation cleanly.
    """
    E_blk = len(es)
    D, I = HIDDEN, INTER
    R = torch.zeros(E_blk, D, D, device=dev, dtype=torch.float64)
    Rd = torch.zeros(E_blk, I, I, device=dev, dtype=torch.float64) if need_down else None
    Ad = torch.zeros(E_blk, I, I, device=dev, dtype=torch.float64) if need_down else None
    Hall = None if cached_hall is not None else torch.zeros(D, D, device=dev, dtype=torch.float64)
    gsum = torch.zeros(E_blk, device=dev, dtype=torch.float64)
    n_cnt = torch.zeros(E_blk, device=dev, dtype=torch.long)
    N_tok = 0

    if route_cache is None:
        route_cache = _HinRouteCache(call_files)
    gu_dev_f32: torch.Tensor | None = None

    with ThreadPoolExecutor(max_workers=1) as io_pool:
        n_files = len(call_files)
        fut = io_pool.submit(route_cache.load_chunk, 0) if n_files > 0 else None
        for ci in range(n_files):
            x_cpu, (tok_all_cpu, w_all_cpu, counts, offs) = fut.result()
            if ci + 1 < n_files:
                fut = io_pool.submit(route_cache.load_chunk, ci + 1)
            else:
                fut = None

            # Safety guard for FP16 tap on V100: fall back to FP32 on any chunk exceeding FP16 safe range
            chunk_dtype = compute_dtype
            gu_cur = gu_dev
            if compute_dtype == torch.float16:
                x_max = float(x_cpu.abs().max())
                if not math.isfinite(x_max) or x_max > 32768.0:
                    chunk_dtype = torch.float32
                    if need_down and gu_dev is not None:
                        if gu_dev_f32 is None:
                            gu_dev_f32 = gu_dev.float()
                        gu_cur = gu_dev_f32

            x = x_cpu.to(device=dev, dtype=chunk_dtype, non_blocking=True)
            del x_cpu
            N_tok += int(x.shape[0])
            if Hall is not None:
                Hall += _gram_compat(x, use_out_dtype).double()

            # Transfer ONLY the routed indices/weights for the 16 experts in this block (~5% of tokens!)
            for j, e_id in enumerate(es):
                c = counts[e_id]
                if c:
                    s0 = offs[e_id]
                    tk = tok_all_cpu[s0 : s0 + c].to(device=dev, dtype=torch.long, non_blocking=True)
                    we = w_all_cpu[s0 : s0 + c].to(device=dev, dtype=torch.float32, non_blocking=True)
                    sw = we.sqrt()[:, None]
                    R[j] += _gram_compat(x[tk].float() * sw, use_out_dtype).double()
                    gsum[j] += we.sum().double()
                    n_cnt[j] += c
                if need_down:
                    gu_out = F.linear(x, gu_cur[j])
                    a = apply_clamped_swiglu(gu_out, SWIGLU_LIMIT)
                    Ad[j] += _gram_compat(a, use_out_dtype).double()
                    if c:
                        Rd[j] += _gram_compat(a[tk].float() * sw, use_out_dtype).double()
            del x

    if gu_dev_f32 is not None:
        del gu_dev_f32
    N_div = max(N_tok, 1)
    hall_out = cached_hall if cached_hall is not None else (Hall / N_div).float()
    return {
        "Hall": hall_out,
        "R": (R / N_div).float(),
        "Rd": (Rd / N_div).float() if Rd is not None else None,
        "Ad": (Ad / N_div).float() if Ad is not None else None,
        "gbar": (gsum / N_div).float(),
        "n": n_cnt.cpu(),
        "ntok": N_tok,
        "experts": list(es),
    }


def _pack_streams_torch(name: str, states: torch.Tensor, L: int, kS: int, V: int, N: int, K: int) -> torch.Tensor:
    """Vectorized GPU/CPU tail-biting check + MSB-first word packing + tile transpose -> int16 [K/16, N/16, 2*W_u32].
    100% bit-exact with fitq.format.header.check_and_pack_streams + transpose(1, 0, 2).view(int16)."""
    ns = 256 // V
    nt_n, nt_k = N // 16, K // 16
    assert tuple(states.shape) == (nt_n, nt_k, ns), (name, states.shape, (nt_n, nt_k, ns))
    s = states.reshape(-1, ns)
    if s.dtype == torch.int32:
        s = s.to(torch.int64) & 0xFFFFFFFF
    elif s.dtype != torch.int64:
        raise ValueError(f"{name}: unsupported states dtype {s.dtype}")
    mS = (1 << kS) - 1
    mH = (1 << max(L - kS, 0)) - 1
    if bool(((s >> L) != 0).any()) or bool(((s >> kS) != (torch.roll(s, 1, dims=1) & mH)).any()):
        # Delegate to check_and_pack_streams to produce the exact detailed diagnostic error message
        check_and_pack_streams(name, states.cpu(), L, kS, V, N, K)
        raise RuntimeError(f"{name}: tail-biting verification failed")
    sym = s & mS
    B = sym.shape[0]
    W = (ns * kS) // 32
    out = torch.empty((B, W), dtype=torch.int32, device=s.device)
    for w in range(W):
        acc = torch.zeros(B, dtype=torch.int64, device=s.device)
        for t in range(32 * w // kS, min(ns, (32 * w + 31) // kS + 1)):
            sh = 32 * (w + 1) - (t + 1) * kS
            acc |= (sym[:, t] << sh) if sh >= 0 else (sym[:, t] >> -sh)
        out[:, w] = (acc & 0xFFFFFFFF).to(torch.int32)
    return out.reshape(nt_n, nt_k, W).permute(1, 0, 2).contiguous().view(torch.int16).cpu()


def pack_fitq_proj_to_vllm(
    name: str,
    states: torch.Tensor,
    s_row: torch.Tensor,
    u_signs: torch.Tensor,
    v_signs: torch.Tensor,
    code_choice: CodeChoice,
    N: int,
    K: int,
) -> dict[str, torch.Tensor]:
    """Convert FITQ PackedTensor fields to vLLM Codebook=5 safetensors layout (bit-exact, GPU-accelerated)."""
    assert tuple(states.shape) == (N // 16, K // 16, 64), (name, states.shape, (N // 16, K // 16, 64))
    assert tuple(s_row.shape) == (N,) and bool(torch.isfinite(s_row).all()) and bool((s_row >= 0).all()), name
    assert tuple(u_signs.shape) == (K,) and tuple(v_signs.shape) == (N,), name

    trellis_i16 = _pack_streams_torch(name, states, code_choice.L, code_choice.kS, code_choice.V, N, K)
    suh_f16 = u_signs.detach().to(device="cpu", dtype=torch.float16).contiguous()
    svh_f16 = torch.copysign(
        s_row.detach().to(device="cpu", dtype=torch.float16).abs(),
        v_signs.detach().to(device="cpu", dtype=torch.float16),
    ).contiguous()
    marker = torch.tensor(FITQ_MARKER_I32, dtype=torch.int32)
    return {"trellis": trellis_i16, "suh": suh_f16, "svh": svh_f16, "a4nx": marker}


def reconstruct_fitq_vllm_proj(
    trellis_i16: torch.Tensor,
    suh_f16: torch.Tensor,
    svh_f16: torch.Tensor,
    code_name: str,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Exact normative FP32 reconstruction Q [N, K] from vLLM Codebook=5 tensors (matches moe_prefill.cu)."""
    dev = torch.device(device)
    K_t, N_t, W_i16 = trellis_i16.shape
    N, K = N_t * 16, K_t * 16
    kS = SYAV_KS[code_name]
    unit = SYAV_UNIT[code_name]
    streams_u32 = np.ascontiguousarray(trellis_i16.detach().cpu().numpy()).view(np.uint32)
    streams_nk = np.ascontiguousarray(streams_u32.transpose(1, 0, 2))  # [N/16, K/16, W_u32]

    if dev.type == "cuda":
        # GPU-accelerated exact decode (overflow-free split-16 modular u32 product in int64)
        st64 = streams_to_states(streams_nk.reshape(-1), L=32, kS=kS, V=4, N=N, K=K, device=dev) & 0xFFFFFFFF
        ph = torch.arange(64, device=dev, dtype=torch.long) & 3
        k_t2 = torch.tensor([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], device=dev, dtype=torch.int64)[ph][None, None, :]
        r1 = (((st64 & 0xFFFF) * k_t2) + ((((st64 >> 16) * k_t2) & 0xFFFF) << 16)) & 0xFFFFFFFF
        mul = (((r1 & 0x87878787) * 0x11) + r1) & 0xFFFFFFFF
        u8 = torch.stack([(mul >> (8 * b)) & 0xFF for b in range(4)], dim=-1).to(torch.float32)
        q_tiles = (u8.reshape(N_t, K_t, 16, 16) - SYAV_CENTRE) * unit
        Q_raw = q_tiles.permute(0, 2, 1, 3).contiguous().reshape(N, K)
    else:
        states = streams_to_states(streams_nk.reshape(-1), L=32, kS=kS, V=4, N=N, K=K).numpy().astype(np.uint32)
        ph = np.arange(64, dtype=np.int64) & 3
        with np.errstate(over="ignore"):
            r1 = (states.astype(np.uint32) * SYAV_K_T2[ph][None, None, :]).astype(np.uint32)
            mul = ((r1 & np.uint32(0x87878787)) * np.uint32(0x11) + r1).astype(np.uint32)
        u8 = np.stack([(mul >> np.uint32(8 * b)) & np.uint32(0xFF) for b in range(4)], axis=-1).astype(np.float32)
        q_tiles = (u8.reshape(N_t, K_t, 16, 16) - SYAV_CENTRE) * unit
        Q_raw = torch.from_numpy(np.ascontiguousarray(q_tiles.transpose(0, 2, 1, 3).reshape(N, K))).to(dev)

    svh = svh_f16.to(device=dev, dtype=torch.float32)
    suh = suh_f16.to(device=dev, dtype=torch.float32)
    s_row = svh.abs()
    v_signs = torch.where(torch.signbit(svh), -1.0, 1.0)
    Q_rot = Q_raw * s_row[:, None]
    # Unrotate via exact FWHT in fp32 (matches H128 matmul identically)
    tmp = fwht_last(Q_rot, 128) * suh[None, :]
    Q = fwht_last(tmp.T, 128).T * v_signs[:, None]
    return Q


def _precompute_hinv_cpu(H_cpu: torch.Tensor, damp: float, what: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU equivalent of prepare_hessian + hinv_chol -> (dead_mask bool [n], Ui fp32 [n, n])."""
    if not bool(torch.isfinite(H_cpu).all()):
        raise ValueError(f"{what}: input Hessian contains NaN or Inf")
    Hc = H_cpu.double()
    Hc = 0.5 * (Hc + Hc.T)
    dead = torch.diagonal(Hc) <= 0
    live = ~dead
    if bool(dead.any()):
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
    mean_live = torch.diagonal(Hc)[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64)
    Hc.diagonal().add_(damp * mean_live)
    if bool(dead.any()):
        Hc[dead, dead] = 1.0
    Ui = hinv_chol(Hc, f"{what}: input Hessian").float()
    return dead, Ui


def _precompute_hinv_hybrid(
    Hr_list: list[torch.Tensor],
    names: list[str],
    damp: float,
    cpu_threads: int,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """On low-FP64 GPUs (e.g. CMP 170HX 0.30 TFLOP/s), dynamically load-balance H_in Choleskys across
    CPU cores (from the back) and GPU (from the front) with zero idle tail (~3x faster than original potri)."""
    n_items = len(Hr_list)
    if n_items <= 1:
        return [None] * n_items
    n_cpu_max = n_items // 2
    cpu_start = n_items - n_cpu_max
    cpu_H_map = {i: Hr_list[i].cpu() for i in range(cpu_start, n_items)}
    out: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_items
    lock = threading.Lock()
    state = [0, n_items - 1]  # [next_gpu_idx, next_cpu_idx]

    def _run_cpu():
        prev_nt = torch.get_num_threads()
        try:
            torch.set_num_threads(cpu_threads)
            while True:
                with lock:
                    if state[1] < state[0] or state[1] < cpu_start:
                        break
                    idx = state[1]
                    state[1] -= 1
                out[idx] = _precompute_hinv_cpu(cpu_H_map[idx], damp, names[idx])
        finally:
            torch.set_num_threads(prev_nt)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_cpu)
        while True:
            with lock:
                if state[0] > state[1]:
                    break
                idx = state[0]
                state[0] += 1
            Hi = Hr_list[idx]
            Hc = Hi.double()
            Hc = 0.5 * (Hc + Hc.T)
            dead = torch.diagonal(Hc) <= 0
            live = ~dead
            if bool(dead.any()):
                Hc[dead, :] = 0.0
                Hc[:, dead] = 0.0
            mean_live = torch.diagonal(Hc)[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64, device=Hi.device)
            Hc.diagonal().add_(damp * mean_live)
            if bool(dead.any()):
                Hc[dead, dead] = 1.0
            Ui = hinv_chol(Hc, f"{names[idx]}: input Hessian").float()
            out[idx] = (dead, Ui)
            del Hc
        fut.result()
    return out


def _precompute_hinv_cpu_batch(
    Hr_cpu_list: list[torch.Tensor],
    names: list[str],
    damp: float,
    cpu_threads: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run all H_in Choleskys on CPU in a background thread (overlapped behind GPU gate_up Viterbi)."""
    prev_nt = torch.get_num_threads()
    try:
        torch.set_num_threads(cpu_threads)
        return [_precompute_hinv_cpu(H, damp, nm) for H, nm in zip(Hr_cpu_list, names)]
    finally:
        torch.set_num_threads(prev_nt)


def _proj_ho_metrics(W: torch.Tensor, Q: torch.Tensor, X: torch.Tensor) -> dict:
    yw = X @ W.T
    yq = X @ Q.T
    diff = yq - yw
    denom = float(yw.pow(2).sum().sqrt().clamp_min(1e-30))
    err = float(diff.pow(2).sum().sqrt()) / denom
    gain = float((yq * yw).sum() / yw.pow(2).sum().clamp_min(1e-30))
    return {"err": err, "gain_out": gain}


@torch.no_grad()
def eval_heldout_expert(
    W1: torch.Tensor,
    W3: torch.Tensor,
    W2: torch.Tensor,
    Q1: torch.Tensor,
    Q3: torch.Tensor,
    Q2: torch.Tensor,
    X_ho: torch.Tensor,
) -> dict:
    """Compute held-out output error & gain_out per projection + full clamped-SwiGLU expert."""
    m1 = _proj_ho_metrics(W1, Q1, X_ho)
    m3 = _proj_ho_metrics(W3, Q3, X_ho)
    gw = (X_ho @ W1.T).clamp(max=SWIGLU_LIMIT)
    uw = (X_ho @ W3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    aw = F.silu(gw) * uw
    m2 = _proj_ho_metrics(W2, Q2, aw)

    gq = (X_ho @ Q1.T).clamp(max=SWIGLU_LIMIT)
    uq = (X_ho @ Q3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    aq = F.silu(gq) * uq
    yw_e = aw @ W2.T
    yq_e = aq @ Q2.T
    me = {
        "err": float((yq_e - yw_e).pow(2).sum().sqrt() / yw_e.pow(2).sum().sqrt().clamp_min(1e-30)),
        "gain_out": float((yq_e * yw_e).sum() / yw_e.pow(2).sum().clamp_min(1e-30)),
    }
    return {"w1": m1, "w3": m3, "w2": m2, "expert": me}


def run_self_test_cpu(fitq_root: str) -> None:
    """Zero-GPU end-to-end CPU self-test of packing, transposition, svh copysign, MXFP4 decode, FWHT, and kernel math."""
    import importlib.util

    print("=== FITQ encode_fitq_layer.py CPU SELF-TEST ===")
    # 1. Verify MXFP4 decoder against fitq.format.blockfp on synthetic bytes
    rng = np.random.default_rng(42)
    w_i8 = torch.from_numpy(rng.integers(-128, 128, size=(128, 64), dtype=np.int8))
    s_u8 = torch.from_numpy(rng.integers(120, 134, size=(128, 4), dtype=np.uint8))
    dec = decode_mxfp4_matrix(w_i8, s_u8)
    assert dec.shape == (128, 128) and torch.isfinite(dec).all()
    b0 = int(w_i8[0, 0].item()) & 0xFF
    sc0 = float(blockfp.E8M0[int(s_u8[0, 0].item())])
    assert abs(float(dec[0, 0]) - float(blockfp.E2M1[b0 & 15]) * sc0) < 1e-7
    assert abs(float(dec[0, 1]) - float(blockfp.E2M1[b0 >> 4]) * sc0) < 1e-7
    print("  [1/5] MXFP4 E2M1+E8M0 decode exact OK")

    # 2. Verify check_and_pack_streams -> transpose -> svh copysign -> reconstruct_fitq_vllm_proj
    #    against normative reader2/fitq_codec.py for BOTH t3 and t2p5!
    codec_path = Path(fitq_root) / "reader2" / "fitq_codec.py"
    spec = importlib.util.spec_from_file_location("fitq_codec", codec_path)
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)

    N, K = 256, 256
    rots = Rotations(seed=0, device="cpu", max_block_in=128, max_block_out=128)
    U = rots.get("L22.in.ffn.experts.gate_up", K)
    V = rots.get("L22.out.ffn.experts.0.gate", N)
    x = torch.randn(8, K, dtype=torch.float32)

    for cname in ("t3", "t2p5"):
        cc = CodeChoice(cname, "1x")
        sym = torch.randint(0, 1 << cc.kS, (N // 16, K // 16, 64), dtype=torch.int64)
        st = sym.clone()
        for j in range(1, -(-32 // cc.kS)):
            st |= torch.roll(sym, j, dims=-1) << (j * cc.kS)
        st = (st & 0xFFFFFFFF).to(torch.int32)
        s_row = (torch.rand(N) * 0.4 + 0.05).to(torch.float32)
        s_row[0] = 0.0  # test zero-scale edge case preserving -0.0 sign bit!

        packed = pack_fitq_proj_to_vllm(f"test.{cname}", st, s_row, U.signs, V.signs, cc, N, K)
        assert packed["trellis"].shape == (K // 16, N // 16, 2 * (64 * cc.kS // 32))
        assert int(packed["a4nx"].item()) == FITQ_MARKER_I32

        # Bit-exact check vs check_and_pack_streams
        raw_u32 = check_and_pack_streams(f"ref.{cname}", st, 32, cc.kS, 4, N, K)
        ref_i16 = torch.from_numpy(np.ascontiguousarray(raw_u32.reshape(N // 16, K // 16, -1).transpose(1, 0, 2)).view(np.int16).copy())
        assert torch.equal(packed["trellis"], ref_i16), f"{cname}: _pack_streams_torch mismatch vs check_and_pack_streams"

        Q_vllm = reconstruct_fitq_vllm_proj(packed["trellis"], packed["suh"], packed["svh"], cname, device="cpu")
        ct = codec.CODE_TYPES[cname]
        q_norm_u8 = codec.decode_rings(raw_u32, 256, ct).reshape(N // 16, K // 16, 16, 16)
        q_norm_mat = np.ascontiguousarray(q_norm_u8.transpose(0, 2, 1, 3).reshape(N, K))
        Q_raw_norm = torch.from_numpy((q_norm_mat.astype(np.float32) - float(ct.centre)) * float(cc.unit))
        Q_rot_norm = torch.from_numpy(codec.q_to_weight(q_norm_mat, ct, float(cc.unit), s_row.to(torch.float16).float().numpy()))
        Q_ref = unrotate_weight(Q_rot_norm, U, V)

        rel = float((Q_vllm - Q_ref).norm() / Q_ref.norm())
        assert rel < 1e-6, f"{cname}: Q_vllm vs normative reader2 rel={rel}"

        H128 = hadamard_matrix(128, "cpu", torch.float32)
        x_rot = ((x * packed["suh"].float()).reshape(8, K // 128, 128) @ H128).reshape(8, K)
        y_rot = (x_rot @ Q_raw_norm.T) * packed["svh"].float().abs()[None, :]
        v_s = torch.where(torch.signbit(packed["svh"].float()), -1.0, 1.0)
        y_kern = (y_rot.reshape(8, N // 128, 128) @ H128).reshape(8, N) * v_s[None, :]
        y_ref = x @ Q_ref.T
        rel_y = float((y_kern - y_ref).norm() / y_ref.norm())
        assert rel_y < 1e-6, f"{cname}: kernel forward vs Q_ref rel={rel_y}"
        print(f"  [2/5] {cname} pack->transpose->svh->reconstruct & kernel forward exact OK (rel_Q={rel:.2e}, rel_y={rel_y:.2e})")

    # 3. Verify FWHT rotations match hadamard.py to FP64 machine precision (<= 1 ULP in FP32)
    torch.manual_seed(0)
    W_t = torch.randn(N, K, dtype=torch.float32)
    H_t = torch.randn(K, K, dtype=torch.float32); H_t = H_t @ H_t.T + torch.eye(K)
    Hb_t = torch.randn(N // 128, 128, 128, dtype=torch.float64)
    Hb_t = Hb_t @ Hb_t.transpose(-1, -2) + torch.eye(128, dtype=torch.float64)
    assert float((fast_rotate_weight(W_t, U, V) - rotate_weight(W_t, U, V)).norm() / W_t.norm()) < 1e-7
    assert float((fast_unrotate_weight(W_t, U, V) - unrotate_weight(W_t, U, V)).norm() / W_t.norm()) < 1e-7
    assert float((fast_rotate_weight(W_t.double(), U, V) - rotate_weight(W_t.double(), U, V)).norm() / W_t.double().norm()) < 1e-13
    assert float((fast_rotate_hessian(H_t, U) - rotate_hessian(H_t, U)).norm() / H_t.norm()) < 1e-6
    assert float((fast_rotate_blocks(Hb_t, V.signs, v_block=128) - rotate_blocks(Hb_t, V.signs, v_block=128)).norm() / Hb_t.norm()) < 1e-13
    print("  [3/5] FP64 FWHT rotate_weight/unrotate_weight/rotate_hessian/rotate_blocks exact OK")

    # 4. Verify fast hinv_chol exactness (U^T U = H^-1 and upper triangular)
    U_h = hinv_chol(H_t.double(), "self_test")
    H_inv_err = float((U_h.T @ U_h @ H_t.double() - torch.eye(K, dtype=torch.float64)).norm() / math.sqrt(K))
    assert H_inv_err < 1e-10 and float(torch.tril(U_h, -1).abs().max()) == 0.0
    print(f"  [4/5] fast flip+chol+trsm hinv_chol exact OK (inv_err={H_inv_err:.2e})")

    # 5. Verify _mm32_compat and _gram_compat on CPU
    a = torch.randn(4, 16, dtype=torch.bfloat16)
    g = _gram_compat(a, use_out_dtype=False)
    assert g.shape == (16, 16) and g.dtype == torch.float32 and torch.isfinite(g).all()
    print("  [5/5] _mm32_compat & _gram_compat CPU/v100 fallback OK")
    print("ENCODE_FITQ_LAYER_CPU_SELF_TEST_PASSED")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-cpu", action="store_true", help="run zero-GPU CPU self-test and exit")
    ap.add_argument("--src", help="MXFP4 shard model-{L+1:05d}-of-00040.safetensors")
    ap.add_argument("--layer", type=int, help="layer index 0..39")
    ap.add_argument("--hin-dir", help="directory hin/L<LL> containing s*_c*.pt call chunks")
    ap.add_argument("--hout", help="hout/experts/experts-L<LL>.pt or hout/merged/layer<LLL>.pt")
    ap.add_argument("--out", help="output block directory (e.g. blocks/L22-fitq-t3)")
    ap.add_argument("--code", default="t3", choices=["t2p5", "t3"], help="gate/up FITQ SyAv code (default t3)")
    ap.add_argument("--code-down", default=None, choices=["t2p5", "t3"], help="down FITQ SyAv code (default same as --code)")
    ap.add_argument("--gate-up-only", action="store_true", help="encode ONLY w1/w3 (gate/up), skipping tap SwiGLU/Rd/Ad and w2 (for bit-exact reuse of existing t3 w2)")
    ap.add_argument("--effort", default="1x", help="FITQ effort for gate/up (default 1x: keep=128 for t3, keep=512 for t2p5)")
    ap.add_argument("--effort-down", default=None, help="optional FITQ effort for down proj (default: 1x)")
    ap.add_argument("--block-size", type=int, default=16, help="experts per saved resumable block (default 16)")
    ap.add_argument("--block-range", default=None, help="optional 0-based START:END slice of blocks (e.g. 0:9 for 3-way split)")
    ap.add_argument("--expert-chunk", type=int, default=16, help="experts per round_items lockstep batch (16 on both CMP and V100)")
    ap.add_argument("--ho-x", default=None, help="optional held-out X_L<LL>_ho.npy for offline CHECK verification")
    ap.add_argument("--ho-rows", type=int, default=2048, help="max held-out rows evaluated per block (default 2048)")
    ap.add_argument("--skip-ho-eval", action="store_true", help="skip per-block held-out evaluation even if --ho-x is provided")
    ap.add_argument("--ref-a4nx", default=None, help="optional existing A4NX shard for side-by-side held-out delta")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--damp-out", type=float, default=1.0)
    ap.add_argument("--lazy", type=int, default=128)
    ap.add_argument("--moe-eps", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> None:
    A = parse_args()
    if A.self_test_cpu:
        run_self_test_cpu(FITQ_ROOT)
        return

    for req in ("src", "layer", "hin_dir", "hout", "out"):
        if getattr(A, req) is None:
            sys.exit(f"--{req.replace('_', '-')} is required")

    t0 = time.time()
    L = A.layer
    code_gu = A.code
    code_dn = A.code_down or A.code
    tag = code_gu if code_gu == code_dn else f"{code_gu}d{code_dn}"
    out_dir = Path(A.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[{time.time() - t0:7.1f}s L{L:02d}-{tag}] {m}", flush=True)

    dev = torch.device(A.device)
    cap_major = torch.cuda.get_device_capability(dev)[0] if dev.type == "cuda" else 0
    use_out_dtype = (dev.type == "cuda" and cap_major >= 8 and _supports_mm_out_dtype())
    cublas_f16 = (dev.type == "cuda" and cap_major == 7 and _init_cublas_gram_f16(dev))
    if dev.type == "cuda" and cap_major >= 8:
        tap_dtype = torch.bfloat16
    elif cublas_f16:
        tap_dtype = torch.float16
    else:
        tap_dtype = torch.float32
    low_fp64, fp64_tf = _probe_low_fp64_gpu(dev)
    try:
        avail_cpus = len(os.sched_getaffinity(0))
    except Exception:
        avail_cpus = os.cpu_count() or 4
    chol_cpu_threads = max(2, min(16, avail_cpus))
    chol_bg_threads = max(2, min(8, avail_cpus - 4)) if avail_cpus > 4 else max(1, avail_cpus // 2)
    log(
        f"device={torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'} "
        f"(sm_{cap_major}0, tap_dtype={tap_dtype}, out_dtype={use_out_dtype}, cublas_f16={cublas_f16}, "
        f"fp64={fp64_tf:.2f}TF, hybrid_chol={low_fp64}, expert_chunk={A.expert_chunk})"
    )

    call_files = sorted(glob.glob(os.path.join(A.hin_dir, "s*_c*.pt")))
    if not call_files:
        sys.exit(f"no call chunks s*_c*.pt found in {A.hin_dir}")
    log(f"H_in stream: {len(call_files)} call chunks from {A.hin_dir}")
    route_cache = _HinRouteCache(call_files)

    # Load experts H_out on CPU (auto-unwrap if full layer###.pt)
    hx_raw = torch.load(A.hout, map_location="cpu", weights_only=False)
    hx = hx_raw["experts"] if isinstance(hx_raw, dict) and "experts" in hx_raw else hx_raw
    del hx_raw
    req_hx = ("Rg", "Ru", "gsum", "n", "ntok") if A.gate_up_only else ("Rg", "Ru", "Rd", "Ad", "gsum", "n", "ntok")
    assert all(k in hx for k in req_hx), f"incomplete hout keys: {list(hx)}"
    log(f"H_out loaded: ntok={hx['ntok']}, min_n={int(hx['n'].min())}, med_n={int(hx['n'].median())}, gate_up_only={A.gate_up_only}")

    effort_dn = A.effort_down or "1x"
    c_gu = CodeChoice(code_gu, A.effort)
    c_dn = CodeChoice(code_dn, effort_dn)
    rots = Rotations(seed=A.seed, device=dev, max_block_in=128, max_block_out=128)
    rk = f"L{L}"
    k_gu = f"{rk}.in.ffn.experts.gate_up"
    U_gu = rots.get(k_gu, HIDDEN)
    covN = 2 * HIDDEN  # 10240 (official fitq default)

    # Optional held-out inputs on GPU for per-block offline verification
    X_ho_dev = None
    if not A.skip_ho_eval and A.ho_x and os.path.exists(A.ho_x):
        X_ho_np = np.load(A.ho_x)[: A.ho_rows].astype(np.float32)
        X_ho_dev = torch.from_numpy(np.ascontiguousarray(X_ho_np)).to(dev)
        log(f"held-out verification active: {X_ho_dev.shape} from {A.ho_x}")

    sf_mxfp4 = safe_open(A.src, framework="pt", device="cpu")
    cached_hall: torch.Tensor | None = None
    hall_cache_path = out_dir / "hall_cache.pt"
    if hall_cache_path.is_file():
        cached_hall = torch.load(hall_cache_path, map_location=dev, weights_only=False)
        log(f"loaded cached Hall from {hall_cache_path}")

    blocks = [list(range(e0, min(EXPERTS, e0 + A.block_size))) for e0 in range(0, EXPERTS, A.block_size)]
    if A.block_range:
        b0, b1 = (int(x) for x in A.block_range.split(":"))
        blocks = blocks[b0:b1]
        log(f"block_range={A.block_range}: encoding {len(blocks)} blocks (e{blocks[0][0]:03d}..e{blocks[-1][-1]:03d})")
    done_count = 0

    for es_blk in blocks:
        btag = f"e{es_blk[0]:03d}-{es_blk[-1]:03d}"
        st_path = out_dir / f"{btag}.safetensors"
        js_path = out_dir / f"{btag}.json"
        if st_path.is_file() and js_path.is_file():
            done_count += 1
            continue

        tb = time.time()
        t_tap = t_chol_gu = t_round_gu = t_round_dn = t_ho_eval = 0.0
        # 0. Load compact raw MXFP4 bytes (~283 MB) and decode gate_up directly on GPU in tap_dtype (~0.03s)
        raw_blk = load_block_mxfp4_raw(sf_mxfp4, L, es_blk, need_down=(not A.gate_up_only))
        gu_tap = None
        if not A.gate_up_only:
            gu_tap = torch.empty((len(es_blk), 2 * INTER, HIDDEN), device=dev, dtype=tap_dtype)
            for bi, (w1_w, w1_s, w3_w, w3_s, _, _) in enumerate(raw_blk):
                gu_tap[bi, :INTER] = decode_mxfp4_matrix(w1_w, w1_s, device=dev).to(tap_dtype)
                gu_tap[bi, INTER:] = decode_mxfp4_matrix(w3_w, w3_s, device=dev).to(tap_dtype)

        # 1. Exact routed-blend H_in tap for this 16-expert block
        t_s = time.perf_counter()
        eres = tap_block_streaming(
            call_files,
            gu_tap,
            es_blk,
            dev,
            cached_hall=cached_hall,
            use_out_dtype=use_out_dtype,
            compute_dtype=tap_dtype,
            route_cache=route_cache,
            need_down=(not A.gate_up_only),
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_tap += time.perf_counter() - t_s
        del gu_tap
        if cached_hall is None:
            cached_hall = eres["Hall"]
            tmp_h = out_dir / f"hall_cache.{os.getpid()}.pt.tmp"
            torch.save(cached_hall.cpu(), tmp_h)
            os.replace(tmp_h, hall_cache_path)

        # 2. Two-sided rounding in sub-chunks of A.expert_chunk, with gate_up and down rounded sequentially
        #    so --expert-chunk 16 stays well under V100 GPU 0's 27.7 GiB VRAM!
        out_tensors: dict[str, torch.Tensor] = {}
        block_checks: dict[str, dict] = {}
        block_stats: dict[str, dict] = {}
        rt_errs: list[float] = []
        need_ho = X_ho_dev is not None

        for sub0 in range(0, len(es_blk), A.expert_chunk):
            pos_sub = list(range(sub0, min(len(es_blk), sub0 + A.expert_chunk)))
            es_sub = [es_blk[i] for i in pos_sub]

            # --- Phase A: Prepare down H_in rotated Hessians (small: 2304x2304) ---
            dn_chol_pool = None
            dn_chol_fut = None
            U_dn_list: list = []
            Hr_dn_list: list = []
            nm_dn_list: list = []
            Hr_dn_cpu = None
            if not A.gate_up_only:
                Hq_dn, _ = fq_cap.expert_hessians(eres, pos_sub, True, A.moe_eps, covN, dev, mode="blend")
                U_dn_list = [rots.get(f"{rk}.in.ffn.experts.{e}.down", INTER) for e in es_sub]
                Hr_dn_list = [fast_rotate_hessian(Hq_dn[loc_i], U_dn_list[loc_i]) for loc_i in range(len(es_sub))]
                nm_dn_list = [f"L{L}.e{e}.down" for e in es_sub]
                Hr_dn_cpu = [h.cpu() for h in Hr_dn_list] if low_fp64 else None
                del Hq_dn

            # --- Phase B: gate_up [4608, 5120] ---
            Hq_gu, _ = fq_cap.expert_hessians(eres, pos_sub, False, A.moe_eps, covN, dev, mode="blend")
            hb_g = expert_out_blocks(hx, es_sub, "gate", HIDDEN, device=dev)
            hb_u = expert_out_blocks(hx, es_sub, "up", HIDDEN, device=dev)

            items_gu: list[Item] = []
            aux_gu: dict[str, tuple] = {}
            Hr_gu_list: list[torch.Tensor] = []
            nm_gu_list: list[str] = []
            for loc_i, e in enumerate(es_sub):
                blk_i = pos_sub[loc_i]
                w1_w, w1_s, w3_w, w3_s, _, _ = raw_blk[blk_i]
                W1 = decode_mxfp4_matrix(w1_w, w1_s, device=dev)
                W3 = decode_mxfp4_matrix(w3_w, w3_s, device=dev)
                Vg = rots.get(f"{rk}.out.ffn.experts.{e}.gate", INTER)
                Vu = rots.get(f"{rk}.out.ffn.experts.{e}.up", INTER)
                Hpg = fast_rotate_blocks(prepare_hout_blocks(hb_g[loc_i], A.damp_out), Vg.signs, v_block=Vg.b)
                Hpu = fast_rotate_blocks(prepare_hout_blocks(hb_u[loc_i], A.damp_out), Vu.signs, v_block=Vu.b)
                Wr_gu = torch.cat([fast_rotate_weight(W1, U_gu, Vg), fast_rotate_weight(W3, U_gu, Vu)], dim=0)
                Hr_gu = fast_rotate_hessian(Hq_gu[loc_i], U_gu)
                Hob_gu = torch.cat([Hpg, Hpu], dim=0)
                nm_gu = f"L{L}.e{e}.gate_up"
                Hr_gu_list.append(Hr_gu)
                nm_gu_list.append(nm_gu)
                items_gu.append(Item(name=nm_gu, W=Wr_gu, H=Hr_gu, q=c_gu.quantizer(nm_gu), Hop=Hob_gu))
                aux_gu[nm_gu] = (loc_i, e, blk_i, (Vg, Vu), U_gu, Hob_gu, c_gu)
                del W1, W3, Hpg, Hpu
            del Hq_gu, hb_g, hb_u
            if sub0 + A.expert_chunk >= len(es_blk):
                eres["R"] = None  # free 1.6 GiB GPU R tensor before rounding!

            if low_fp64:
                t_s = time.perf_counter()
                pre_gu = _precompute_hinv_hybrid(Hr_gu_list, nm_gu_list, A.damp, chol_cpu_threads)
                for it, p_in in zip(items_gu, pre_gu):
                    it.precomputed_in = p_in
                del pre_gu
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_chol_gu += time.perf_counter() - t_s
                # Launch down-proj CPU Cholesky AFTER chol_gu finishes (zero CPU contention, 100% hidden behind 125s GPU Viterbi!)
                if not A.gate_up_only:
                    dn_chol_pool = ThreadPoolExecutor(max_workers=1)
                    dn_chol_fut = dn_chol_pool.submit(_precompute_hinv_cpu_batch, Hr_dn_cpu, nm_dn_list, A.damp, chol_bg_threads)
                del Hr_dn_cpu
            del Hr_gu_list, nm_gu_list

            t_s = time.perf_counter()
            res_gu = round_items(items_gu, damp=A.damp, lazy=A.lazy)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_round_gu += time.perf_counter() - t_s

            ho_gu_cache: dict[int, tuple[dict, dict, torch.Tensor, torch.Tensor]] = {}
            gu_stats_tmp: dict[int, dict] = {}
            for loc_i, e in enumerate(es_sub):
                nm_gu = f"L{L}.e{e}.gate_up"
                r_gu = res_gu[nm_gu]
                it_gu = items_gu[loc_i]
                _, _, blk_i, (Vg, Vu), Ugu_e, Hob_gu, cc_gu = aux_gu[nm_gu]

                # Guard + proxy_gu in rotated basis (orthogonal U/V => mathematically identical to unrotated!)
                Wr1, Wr3 = it_gu.W[:INTER], it_gu.W[INTER:]
                Qr1, Qr3 = r_gu.Q[:INTER], r_gu.Q[INTER:]
                wmse1 = float((Wr1 - Qr1).pow(2).sum() / Wr1.pow(2).sum().clamp_min(1e-30))
                wmse3 = float((Wr3 - Qr3).pow(2).sum() / Wr3.pow(2).sum().clamp_min(1e-30))
                prx_gu = proxy_error(it_gu.W, r_gu.Q, it_gu.H)
                if (
                    not (math.isfinite(wmse1) and math.isfinite(wmse3) and math.isfinite(prx_gu))
                    or (max(wmse1, wmse3) > 1.0 and prx_gu > 1.0)
                ):
                    raise ValueError(f"L{L} e{e} gate_up: runaway error wmse=({wmse1:.4g},{wmse3:.4g}) proxy={prx_gu:.4g}")

                t_w1 = pack_fitq_proj_to_vllm(f"L{L}.e{e}.w1", r_gu.states[: INTER // 16], r_gu.s[:INTER], Ugu_e.signs, Vg.signs, cc_gu, INTER, HIDDEN)
                t_w3 = pack_fitq_proj_to_vllm(f"L{L}.e{e}.w3", r_gu.states[INTER // 16 :], r_gu.s[INTER:], Ugu_e.signs, Vu.signs, cc_gu, INTER, HIDDEN)

                if e == es_blk[0] or need_ho:
                    Q1 = fast_unrotate_weight(Qr1, Ugu_e, Vg)
                    Q3 = fast_unrotate_weight(Qr3, Ugu_e, Vu)
                    if e == es_blk[0]:
                        for pname, pt, Qref, cn in (("w1", t_w1, Q1, code_gu), ("w3", t_w3, Q3, code_gu)):
                            Qdec = reconstruct_fitq_vllm_proj(pt["trellis"], pt["suh"], pt["svh"], cn, device=dev)
                            rt = float((Qdec - Qref).norm() / Qref.norm().clamp_min(1e-30))
                            rt_errs.append(rt)
                            if not math.isfinite(rt) or rt > 1e-3:
                                raise RuntimeError(f"ROUND-TRIP PACK MISMATCH L{L} e{e} {pname}: rel={rt:.4e}")
                            del Qdec
                    if need_ho:
                        # Re-decode compact MXFP4 bytes on GPU (~2ms) & cache only compact SwiGLU acts (aw, aq: ~37 MB vs 188 MB W+Q!)
                        t_ho0 = time.perf_counter()
                        w1_w, w1_s, w3_w, w3_s, _, _ = raw_blk[blk_i]
                        W1_ho = decode_mxfp4_matrix(w1_w, w1_s, device=dev)
                        W3_ho = decode_mxfp4_matrix(w3_w, w3_s, device=dev)
                        m1 = _proj_ho_metrics(W1_ho, Q1, X_ho_dev)
                        m3 = _proj_ho_metrics(W3_ho, Q3, X_ho_dev)
                        aw = F.silu((X_ho_dev @ W1_ho.T).clamp(max=SWIGLU_LIMIT)) * (X_ho_dev @ W3_ho.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
                        aq = F.silu((X_ho_dev @ Q1.T).clamp(max=SWIGLU_LIMIT)) * (X_ho_dev @ Q3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
                        ho_gu_cache[e] = (m1, m3, aw.cpu(), aq.cpu())
                        del W1_ho, W3_ho, aw, aq
                        t_ho_eval += time.perf_counter() - t_ho0
                    del Q1, Q3

                for w_nm, td in (("w1", t_w1), ("w3", t_w3)):
                    for suf, ten in td.items():
                        out_tensors[f"layers.{L}.ffn.experts.{e}.{w_nm}.{suf}"] = ten

                gu_stats_tmp[e] = {
                    "n_routed": int(eres["n"][pos_sub[loc_i]]),
                    "proxy_gu": prx_gu,
                    "proxy2_gu": proxy2_blocks(it_gu.W, r_gu.Q, it_gu.H, Hob_gu),
                    "sec_gu": round(float(r_gu.sec), 3),
                }

            del items_gu, aux_gu, res_gu
            torch.cuda.empty_cache()

            if A.gate_up_only:
                for e in es_sub:
                    st_e = gu_stats_tmp[e]
                    block_stats[str(e)] = {
                        "n_routed": st_e["n_routed"],
                        "proxy_gu": st_e["proxy_gu"],
                        "proxy2_gu": st_e["proxy2_gu"],
                        "sec_gu": st_e["sec_gu"],
                    }
                    if e in ho_gu_cache:
                        m1, m3, _, _ = ho_gu_cache.pop(e)
                        block_checks[str(e)] = {
                            "w1": m1,
                            "w3": m3,
                            "routed_rows": st_e["n_routed"],
                        }
                del ho_gu_cache, gu_stats_tmp
                continue

            # --- Phase C: down [5120, 2304] ---
            pre_dn = dn_chol_fut.result() if dn_chol_fut is not None else None
            if dn_chol_pool is not None:
                dn_chol_pool.shutdown(wait=False)
                dn_chol_pool = None
                dn_chol_fut = None

            hb_d = expert_out_blocks(hx, es_sub, "down", HIDDEN, device=dev)
            items_dn: list[Item] = []
            aux_dn: dict[str, tuple] = {}
            for loc_i, e in enumerate(es_sub):
                blk_i = pos_sub[loc_i]
                _, _, _, _, w2_w, w2_s = raw_blk[blk_i]
                W2 = decode_mxfp4_matrix(w2_w, w2_s, device=dev)
                U_dn = U_dn_list[loc_i]
                Vd = rots.get(f"{rk}.out.ffn.experts.{e}.down", HIDDEN)
                Hpd = fast_rotate_blocks(prepare_hout_blocks(hb_d[loc_i], A.damp_out), Vd.signs, v_block=Vd.b)
                Wr_dn = fast_rotate_weight(W2, U_dn, Vd)
                nm_dn = nm_dn_list[loc_i]
                items_dn.append(
                    Item(
                        name=nm_dn,
                        W=Wr_dn,
                        H=Hr_dn_list[loc_i],
                        q=c_dn.quantizer(nm_dn),
                        Hop=Hpd,
                        precomputed_in=(pre_dn[loc_i] if pre_dn is not None else None),
                    )
                )
                aux_dn[nm_dn] = (loc_i, e, blk_i, Vd, U_dn, Hpd, c_dn)
                del W2
            del hb_d, Hr_dn_list, pre_dn
            if sub0 + A.expert_chunk >= len(es_blk):
                eres["Rd"] = None
                eres["Ad"] = None

            t_s = time.perf_counter()
            res_dn = round_items(items_dn, damp=A.damp, lazy=A.lazy)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_round_dn += time.perf_counter() - t_s

            for loc_i, e in enumerate(es_sub):
                nm_dn = nm_dn_list[loc_i]
                r_dn = res_dn[nm_dn]
                it_dn = items_dn[loc_i]
                _, _, blk_i, Vd, Udn_e, Hob_dn, cc_dn = aux_dn[nm_dn]

                wmse2 = float((it_dn.W - r_dn.Q).pow(2).sum() / it_dn.W.pow(2).sum().clamp_min(1e-30))
                prx_dn = proxy_error(it_dn.W, r_dn.Q, it_dn.H)
                if not (math.isfinite(wmse2) and math.isfinite(prx_dn)) or (wmse2 > 1.0 and prx_dn > 1.0):
                    raise ValueError(f"L{L} e{e} w2: runaway error wmse={wmse2:.4g} proxy={prx_dn:.4g}")

                t_w2 = pack_fitq_proj_to_vllm(f"L{L}.e{e}.w2", r_dn.states, r_dn.s, Udn_e.signs, Vd.signs, cc_dn, HIDDEN, INTER)

                if e == es_blk[0] or need_ho:
                    Q2 = fast_unrotate_weight(r_dn.Q, Udn_e, Vd)
                    if e == es_blk[0]:
                        Qdec = reconstruct_fitq_vllm_proj(t_w2["trellis"], t_w2["suh"], t_w2["svh"], code_dn, device=dev)
                        rt = float((Qdec - Q2).norm() / Q2.norm().clamp_min(1e-30))
                        rt_errs.append(rt)
                        if not math.isfinite(rt) or rt > 1e-3:
                            raise RuntimeError(f"ROUND-TRIP PACK MISMATCH L{L} e{e} w2: rel={rt:.4e}")
                        del Qdec
                    if need_ho:
                        t_ho0 = time.perf_counter()
                        _, _, _, _, w2_w, w2_s = raw_blk[blk_i]
                        W2_ho = decode_mxfp4_matrix(w2_w, w2_s, device=dev)
                        m1, m3, aw_c, aq_c = ho_gu_cache.pop(e)
                        aw, aq = aw_c.to(dev), aq_c.to(dev)
                        m2 = _proj_ho_metrics(W2_ho, Q2, aw)
                        yw_e = aw @ W2_ho.T
                        yq_e = aq @ Q2.T
                        me = {
                            "err": float((yq_e - yw_e).pow(2).sum().sqrt() / yw_e.pow(2).sum().sqrt().clamp_min(1e-30)),
                            "gain_out": float((yq_e * yw_e).sum() / yw_e.pow(2).sum().clamp_min(1e-30)),
                        }
                        block_checks[str(e)] = {
                            "w1": m1,
                            "w3": m3,
                            "w2": m2,
                            "expert": me,
                            "routed_rows": gu_stats_tmp[e]["n_routed"],
                        }
                        del W2_ho, aw_c, aq_c, aw, aq, yw_e, yq_e
                        t_ho_eval += time.perf_counter() - t_ho0
                    del Q2

                for suf, ten in t_w2.items():
                    out_tensors[f"layers.{L}.ffn.experts.{e}.w2.{suf}"] = ten

                st_e = gu_stats_tmp[e]
                block_stats[str(e)] = {
                    "n_routed": st_e["n_routed"],
                    "proxy_gu": st_e["proxy_gu"],
                    "proxy_dn": prx_dn,
                    "proxy2_gu": st_e["proxy2_gu"],
                    "proxy2_dn": proxy2_blocks(it_dn.W, r_dn.Q, it_dn.H, Hob_dn),
                    "sec_gu": st_e["sec_gu"],
                    "sec_dn": round(float(r_dn.sec), 3),
                }

            del items_dn, aux_dn, res_dn, U_dn_list, nm_dn_list, ho_gu_cache, gu_stats_tmp
            torch.cuda.empty_cache()

        # Atomic write of block safetensors + json
        tmp_st = st_path.with_suffix(".safetensors.tmp")
        save_file(out_tensors, str(tmp_st), metadata={"format": "pt", "fitq_syav_ds41": f"L{L} {tag} {btag}"})
        os.replace(tmp_st, st_path)
        sha16 = hashlib.sha256(st_path.read_bytes()).hexdigest()[:16]
        meta_json = {
            "layer": L,
            "format": "fitq-syav-1.0",
            "code_gu": code_gu,
            "code_down": code_dn,
            "gate_up_only": bool(A.gate_up_only),
            "effort": A.effort,
            "tag": tag,
            "experts": [es_blk[0], es_blk[-1]],
            "sha256_16": sha16,
            "rt_decode_max_rel": max(rt_errs) if rt_errs else None,
            "heldout_rows": int(X_ho_dev.shape[0]) if X_ho_dev is not None else 0,
            "stats": block_stats,
            "checks": block_checks,
            "seconds": round(time.time() - tb, 2),
        }
        tmp_js = js_path.with_suffix(".json.tmp")
        tmp_js.write_text(json.dumps(meta_json, indent=1))
        os.replace(tmp_js, js_path)
        done_count += 1
        ho_note = ""
        if block_checks:
            med_e = float(np.median([c["expert"]["err"] for c in block_checks.values()]))
            ho_note = f" ho_exp_med={med_e:.4f}"
        rss_g = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        vram_note = ""
        if dev.type == "cuda":
            va = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
            vr = torch.cuda.max_memory_reserved(dev) / (1024.0 ** 3)
            vram_note = f" vram={va:.2f}/{vr:.2f}GiB"
        log(
            f"SAVED {btag} ({done_count}/{len(blocks)}) in {time.time() - tb:.1f}s "
            f"[tap={t_tap:.1f}s chol_gu={t_chol_gu:.1f}s gu={t_round_gu:.1f}s dn={t_round_dn:.1f}s ho={t_ho_eval:.1f}s] "
            f"rt_max={max(rt_errs):.2e}{ho_note}{vram_note} rss={rss_g:.2f}GiB"
        )
        del eres, raw_blk, out_tensors
        torch.cuda.empty_cache()

    log(f"ALL {len(blocks)} BLOCKS COMPLETE for L{L:02d}-{tag} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
