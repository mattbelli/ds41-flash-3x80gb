# [a4nx-ds41] A4NX routed experts for DeepSeek V4.1 Flash under TP3 (768 intermediate per rank, top-6, 384 experts).
# Loaded by vllm_exl3/exl3.py (patch_exl3_a4nx.py) for layers whose checkpoint experts carry the "a4nx" marker.
# Kernels: Alex Brandes's tensor-core MoE (moe_prefill.cu, Apache-2.0, (c) 2026 Alex Brandes; NOTICE credits vLLM and
# Morrowmake), instantiated for these shapes in /opt/a4nx-ds41/lib/_a4nx_ds41_C.so (ext/patch_ds41.py), the build the
# 11-24 window benched and checked. Every row count of an A4NX layer goes here: <= 64 rows the decode tensor-core
# kernel, more the prefill kernel. Nothing falls back to the cooperative / stock / mul1 tensor-core paths, which would
# decode these bits with the wrong codebook: any failure raises.
# Switches (container environment):
#   A4NX_ACT=i8 (default; his served GLM setting: INT8 activations) | fp16 (FP16 activations, one MMA plane)
#   A4NX_DECODE_MAX_ROWS (64), A4NX_PREFILL_ROWS (VLLM_EXL3_TC_PREFILL_ROWS or 2048): workspace sizing
import logging
import os
import re

import torch

logger = logging.getLogger("vllm.exl3.a4nx")

LIB = os.environ.get("A4NX_LIB", "/opt/a4nx-ds41/lib/_a4nx_ds41_C.so")
HIDDEN, TOPK, EXPERTS, INTER = 5120, 6, 384, 768
A4NX_MARKER = -2082680531          # 0x83DCD12D as int32 (q4n_codec.marker: the LCG multiplier)
CODEBOOK = 4                        # his A4NX ("Q4N-X") codebook id in packed_meta
DECODE_MAX = int(os.environ.get("A4NX_DECODE_MAX_ROWS", "64"))
PREFILL_MAX = int(os.environ.get("A4NX_PREFILL_ROWS", os.environ.get("VLLM_EXL3_TC_PREFILL_ROWS", "2048")))
ACT = os.environ.get("A4NX_ACT", "i8")
_ENV = {
    "i8": {"VLLM_EXL3_Q4N_PREFILL": "i8", "VLLM_EXL3_Q4N_I8_GEMM": "t2c4", "VLLM_EXL3_Q4N_DECODE": "i8",
           "VLLM_EXL3_Q4N_DECODE_GEMM": "t2c4"},
    "fp16": {"VLLM_EXL3_Q4N_PREFILL": "fp16", "VLLM_EXL3_Q4N_DECODE": "fp16"},
}
_COMMON = {"VLLM_EXL3_MOE_DECODE_TC_MODE": "full", "VLLM_EXL3_MOE_DECODE_TC_MAX_ROWS": str(DECODE_MAX),
           "VLLM_EXL3_MOE_COMBINE_WIDE": "1", "VLLM_EXL3_ROUTE_CHECK": "0"}
if ACT not in _ENV:
    raise RuntimeError(f"A4NX_ACT must be i8 or fp16, not {ACT!r}")
# his kernels read these once per process, at their first launch: set them before any A4NX launch (the window's
# environment may set them too; an explicit value that contradicts A4NX_ACT is an error, not a silent mix)
for _k, _v in {**_COMMON, **_ENV[ACT]}.items():
    if os.environ.get(_k, _v) != _v:
        raise RuntimeError(f"A4NX: {_k}={os.environ[_k]} contradicts A4NX_ACT={ACT} ({_v})")
    os.environ[_k] = _v

_OPS = None
_WS = {}
_BUILT = []


def ops():
    global _OPS
    if _OPS is None:
        torch.ops.load_library(LIB)
        _OPS = torch.ops._a4nx_ds41_C
    return _OPS


def _shared_workspace(device, need: int) -> torch.Tensor:
    """One float32 workspace per device, shared with the mul1 tensor-core hook: MoE layers run one at a time on one
    stream, and an A4NX layer never uses the mul1 kernels nor a mul1 layer the A4NX ones. If the tensor-core hook
    already holds a smaller buffer, it is grown in place (Tensor.set_), so layers built earlier keep a valid buffer;
    this runs at load, before any CUDA graph is captured."""
    key = device.index if device.index is not None else 0
    tc_hook = None
    try:
        from vllm_exl3 import exl3 as _exl3
        tc_hook = _exl3._ds41_tc_hook()   # loads the mul1 tensor-core hook now if its flags are on, so one buffer
    except Exception:
        pass
    pool = tc_hook._SHARED_WORKSPACE if tc_hook is not None and hasattr(tc_hook, "_SHARED_WORKSPACE") else _WS
    ws = pool.get(key)
    if ws is None:
        # the tensor-core hook reuses an existing buffer without checking its size: when an A4NX layer comes first
        # (e.g. layer 0), size the buffer for both (the hook's own formula, exl3_tc_hook.try_build, I = 768)
        if tc_hook is not None:
            need = max(need, _tc_need(tc_hook))
        ws = torch.empty(need, dtype=torch.float32, device=device)
        pool[key] = ws
    elif ws.numel() < need:
        ws.set_(torch.empty(need, dtype=torch.float32, device=device))
    _WS[key] = ws
    return ws


def _tc_need(tc) -> int:
    """float32 elements the mul1 tensor-core hook needs for I = 768 (mirrors exl3_tc_hook.try_build). Raises if its
    libraries are missing: a buffer too small for the mul1 layers would be silent memory corruption."""
    o = tc._ops()
    rows = int(tc._TC_PREFILL_ROWS)
    n_v2 = int(o.moe_workspace_size_v2(64, tc._HIDDEN, 640, tc._TOPK, tc._EXPERTS))
    n_pre = int(o.moe_workspace_size_prefill(rows, tc._HIDDEN, 640, tc._TOPK, tc._EXPERTS))
    torch.ops.load_library("/opt/dsv41-tc-moe/_dsv41_mm_v2try.abi3.so")
    torch.ops.load_library("/opt/dsv41-tc-moe/_dsv41_mm_try.abi3.so")
    n_v2 = max(n_v2, int(torch.ops._dsv41_mm_v2try.moe_workspace_size_v2_try(64, tc._HIDDEN, 768, tc._TOPK, tc._EXPERTS)))
    n_pre = max(n_pre, int(torch.ops._dsv41_mm_try.moe_workspace_size_prefill_try(rows, tc._HIDDEN, 768, tc._TOPK,
                                                                                    tc._EXPERTS)))
    return max(n_v2, n_pre)


def _layer_id(layer):
    """The decoder layer index of a MoE module. Its layer_idx is not set in this engine (the TC hook logs "layer=?"),
    so parse the module's name (layer_name / prefix: "...layers.24.ffn.experts"). The proof window reads it from the log."""
    for a in ("layer_name", "prefix", "_prefix"):
        v = getattr(layer, a, None)
        if isinstance(v, str):
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", v + ".")
            if m:
                return int(m.group(1))
    v = getattr(layer, "layer_idx", None)
    return int(v) if isinstance(v, int) else "?"


def build(layer, inners) -> None:
    """Pointer / meta tables for one A4NX layer on this rank, the shared workspace, a warm-up launch of both kernels.
    Raises on anything unexpected: an A4NX layer must never run through another path."""
    lid = _layer_id(layer)
    if len(inners) != EXPERTS:
        raise RuntimeError(f"A4NX layer {lid}: {len(inners)} local experts, the kernels need {EXPERTS} (TP, not EP)")
    inter = int(getattr(layer, "_exl3_intermediate_local", -1))
    hidden = int(getattr(layer, "_exl3_hidden_size", HIDDEN))
    if inter != INTER or hidden != HIDDEN:
        raise RuntimeError(f"A4NX layer {lid}: hidden {hidden} intermediate {inter}; built for {HIDDEN} / {INTER}")
    device = inners[0]["gate"].trellis.device
    meta_dev = device.type == "meta"
    words = {}   # projection -> words per tile; one rate per projection across the layer's experts
    for e, pack in enumerate(inners):
        for name, (k, n) in (("gate", (HIDDEN, INTER)), ("up", (HIDDEN, INTER)), ("down", (INTER, HIDDEN))):
            lin = pack[name]
            t, suh, svh = lin.trellis, lin.suh, lin.svh
            if t.dtype != torch.int16 or tuple(t.shape[:2]) != (k // 16, n // 16):
                raise RuntimeError(f"A4NX layer {lid} expert {e} {name}: trellis {t.dtype} {tuple(t.shape)}")
            if suh.dtype != torch.float16 or svh.dtype != torch.float16 or suh.numel() != k or svh.numel() != n:
                raise RuntimeError(f"A4NX layer {lid} expert {e} {name}: suh {tuple(suh.shape)} svh {tuple(svh.shape)}")
            w = words.setdefault(name, int(t.shape[-1]))
            if int(t.shape[-1]) != w:
                raise RuntimeError(f"A4NX layer {lid} {name}: experts disagree on the rate ({w} and {int(t.shape[-1])} words)")
            if not meta_dev:
                if not (t.is_contiguous() and suh.is_contiguous() and svh.is_contiguous()):
                    raise RuntimeError(f"A4NX layer {lid} expert {e} {name}: not contiguous")
                if t.data_ptr() % 16 or suh.data_ptr() % 16 or svh.data_ptr() % 16:
                    raise RuntimeError(f"A4NX layer {lid} expert {e} {name}: not 16-byte aligned")
    rates = (words["gate"], words["up"], words["down"])
    # the kernel families that exist: 2.5 / 2.5 / 2.5 (key 133), 3.0 / 3.0 / 3.0 (134), and with the task 7 library
    # (ext-mix, image tp3-a4nx2) gate/up 2.5 + down 3.0 (229). Any other combination has no kernel: refuse at load.
    KEYS = {(40, 40, 40): 133, (48, 48, 48): 134, (40, 40, 48): 229}
    if rates not in KEYS:
        raise RuntimeError(f"A4NX layer {lid}: gate/up/down {rates} words per tile; kernels exist for "
                           f"{sorted(KEYS)} (2.5 = 40, 3.0 = 48)")
    key = KEYS[rates]
    bx = {name: w // 8 for name, w in words.items()}   # bits_x2 per projection (5 = 2.5, 6 = 3.0)
    bits_x2 = bx["gate"]
    o = ops()
    n_dec = int(o.moe_workspace_size_decode_tc(DECODE_MAX, HIDDEN, INTER, TOPK, EXPERTS))
    n_pre = int(o.moe_workspace_size_prefill(PREFILL_MAX, HIDDEN, INTER, TOPK, EXPERTS))
    ptrs = torch.empty((EXPERTS, 3, 3), dtype=torch.int64)
    meta = torch.empty((EXPERTS, 3, 4), dtype=torch.int64)
    for e, pack in enumerate(inners):
        for p, name in enumerate(("gate", "up", "down")):
            lin = pack[name]
            if not meta_dev:
                ptrs[e, p, 0] = lin.trellis.data_ptr()
                ptrs[e, p, 1] = lin.suh.data_ptr()
                ptrs[e, p, 2] = lin.svh.data_ptr()
            meta[e, p] = torch.tensor([HIDDEN, INTER, bx[name], CODEBOOK] if p < 2 else [INTER, HIDDEN, bx[name], CODEBOOK])
    emap = getattr(layer, "expert_map", None)
    if emap is None:
        emap = torch.arange(EXPERTS, dtype=torch.int32)
    st = {"ptrs": ptrs.to(device), "meta": meta.to(device), "emap": emap.to(device=device, dtype=torch.int32),
          "layer": lid, "key": key, "bits_x2": bits_x2, "bits_x2_proj": [bx["gate"], bx["up"], bx["down"]], "workspace": _shared_workspace(device, max(n_dec, n_pre)),
          "decode_max": DECODE_MAX, "prefill_max": PREFILL_MAX, "calls": {"decode": 0, "prefill": 0}}
    layer._a4nx = st
    if not meta_dev:   # warm-up: both kernels once, before CUDA graph capture (also proves the launch configs)
        for rows in (8, 65):
            g = torch.Generator(device=device).manual_seed(rows)
            x = (torch.randn(rows, HIDDEN, device=device, generator=g) * 0.1).to(torch.bfloat16)
            ids = torch.arange(rows * TOPK, device=device).reshape(rows, TOPK) % EXPERTS
            w = torch.full((rows, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            y = _launch(st, x, ids, w)
            if not bool(torch.isfinite(y).all()):
                raise RuntimeError(f"A4NX layer {lid}: warm-up output not finite")
        st["calls"] = {"decode": 0, "prefill": 0}
    _BUILT.append(lid)
    logger.info("A4NX MoE layer=%s I=%d bits_x2=%s key=%d act=%s decode<=%d prefill<=%d ws=%.1fMiB%s",
                lid, INTER, "/".join(str(bx[n]) for n in ("gate", "up", "down")), key, ACT, DECODE_MAX, PREFILL_MAX, st["workspace"].numel() * 4 / 2**20,
                " (meta: no launch)" if meta_dev else "")


def _launch(st, x2d, ids, w):
    rows = int(x2d.shape[0])
    out = torch.empty_like(x2d)
    if rows <= st["decode_max"]:
        fn = ops().moe_out_decode_tc
        st["calls"]["decode"] += 1
    elif rows <= st["prefill_max"]:
        fn = ops().moe_out_prefill
        st["calls"]["prefill"] += 1
    else:
        raise RuntimeError(f"A4NX: {rows} rows exceed the prefill workspace ({st['prefill_max']}); "
                           "raise A4NX_PREFILL_ROWS / VLLM_EXL3_TC_PREFILL_ROWS")
    fn(x2d, ids, w, st["ptrs"], st["meta"], st["emap"], INTER, st["key"], out, st["workspace"])
    return out


def apply(x, topk_ids, topk_weights, layer, limit=None):
    st = getattr(layer, "_a4nx", None)
    if st is None:
        raise RuntimeError("A4NX layer was not built after weight load (refusing every other path)")
    if limit is None or abs(float(limit) - 10.0) > 1e-6:   # the mul1 path clamps at `limit` (none when None)
        raise RuntimeError(f"A4NX kernels clamp SwiGLU at 10 (DeepSeek V4.1); the layer asks for {limit}")
    tokens = x.shape[-2] if x.dim() > 1 else 1
    x2d = x.reshape(tokens, HIDDEN)
    if x2d.dtype != torch.bfloat16:
        raise RuntimeError(f"A4NX: activations {x2d.dtype}, the kernels take bfloat16")
    ids = topk_ids.reshape(tokens, -1)
    if ids.shape[-1] != TOPK:
        raise RuntimeError(f"A4NX: top-{ids.shape[-1]} routing, built for top-{TOPK}")
    if ids.dtype != torch.int64:
        ids = ids.to(torch.int64)
    w = topk_weights.reshape(tokens, -1)
    if w.dtype != torch.float32:
        w = w.float()
    return _launch(st, x2d.contiguous(), ids.contiguous(), w.contiguous()).to(dtype=x.dtype)


def stats() -> dict:
    return {"layers": list(_BUILT), "act": ACT, "decode_max": DECODE_MAX, "prefill_max": PREFILL_MAX}
