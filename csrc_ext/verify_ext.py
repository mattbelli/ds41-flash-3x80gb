#!/usr/bin/env python3
"""CPU-only verification gate run at the end of Dockerfile.ext."""
from pathlib import Path
import re
import torch

LIB_DIR = Path("/opt/vllm-ampere-next/lib")

# 1. Verify _a4nx_ds41_C.so (A4NX cb=4 + FITQ SyAv cb=5) & 0 spills on all FITQ cb=5 kernels.
a4nx_so = LIB_DIR / "_a4nx_ds41_C.so"
assert a4nx_so.is_file(), f"missing {a4nx_so}"
torch.ops.load_library(str(a4nx_so))
a4nx_ops = torch.ops._a4nx_ds41_C
ws_by_inter = {}
for inter in (512, 640, 768):
    ws_dec = int(a4nx_ops.moe_workspace_size_decode_tc(64, 5120, inter, 6, 384))
    ws_pre = int(a4nx_ops.moe_workspace_size_prefill(2048, 5120, inter, 6, 384))
    assert ws_dec > 0 and ws_pre > 0, f"bad workspace for I={inter}: {ws_dec}, {ws_pre}"
    ws_by_inter[inter] = (ws_dec, ws_pre)

ptxas = (LIB_DIR / "a4nx_ptxas.txt").read_text().splitlines()
assert len(ptxas) > 1, "empty a4nx_ptxas.txt"

# Identify active FITQ cb=5 kernels in a4nx_ptxas.txt across TP4 (512, 640) + TP3 (768):
#   - Shape<K, N, N2, M2, TPW, BitsX2, TileRows, Codebook=5> with OnePlane=4
#   - Family<Hidden, Interm, BitsX2, Limit, TileRows, Codebook=5, DownBitsX2>
_SHAPE_RE = re.compile(
    r"Shape<(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>"
)
_FAMILY_RE = re.compile(
    r"Family<(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>"
)
_ONE_PLANE_RE = re.compile(r",\s*(\d+)>\(")
n_kernels = 0
n_fitq_active = 0
n_fitq_i8 = 0
fitq_inters_seen = set()
fitq_spills = []
fitq_i8_max_regs = 0
for line in ptxas[1:]:
    parts = line.split("\t", 3)
    if len(parts) != 4:
        continue
    regs, st, ld, name = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
    n_kernels += 1
    ms = _SHAPE_RE.search(name)
    mf = _FAMILY_RE.search(name)
    if ms and int(ms.group(8)) == 5:
        mp = _ONE_PLANE_RE.search(name)
        one_plane = int(mp.group(1)) if mp else -1
        if one_plane == 4:
            n_fitq_active += 1
            k_dim, n_dim = int(ms.group(1)), int(ms.group(2))
            if k_dim in (512, 640, 768):
                fitq_inters_seen.add(k_dim)
            if n_dim in (512, 640, 768):
                fitq_inters_seen.add(n_dim)
            if "I8Shape" in name:
                n_fitq_i8 += 1
                fitq_i8_max_regs = max(fitq_i8_max_regs, regs)
            if st > 0 or ld > 0:
                fitq_spills.append((regs, st, ld, name))
    elif mf and int(mf.group(6)) == 5:
        n_fitq_active += 1
        fitq_inters_seen.add(int(mf.group(2)))
        if st > 0 or ld > 0:
            fitq_spills.append((regs, st, ld, name))

assert fitq_inters_seen >= {512, 640, 768}, f"missing FITQ cb=5 widths: {sorted(fitq_inters_seen)}"
assert n_fitq_active >= 240, (
    f"expected >=240 active FITQ cb=5 kernels across I=512/640/768, found {n_fitq_active} (total={n_kernels})"
)
assert n_fitq_i8 == 24, f"expected 24 FITQ cb=5 I8Shape gemm kernels (8 x 3 widths), found {n_fitq_i8}"
assert fitq_i8_max_regs <= 128, f"FITQ cb=5 I8Shape exceeded 128 regs: {fitq_i8_max_regs}"
assert not fitq_spills, f"NON-ZERO SPILLS in active FITQ cb=5 kernels: {fitq_spills[:5]}"

# 2. Verify _mxfix_C.so (deterministic data-parallel MXFP4 Marlin MoE GEMM).
mxfix_so = LIB_DIR / "_mxfix_C.so"
assert mxfix_so.is_file(), f"missing {mxfix_so}"
torch.ops.load_library(str(mxfix_so))
assert hasattr(torch.ops._mxfix_C, "moe_wna16_marlin_gemm")

# 3. Verify _dsv41_mxfp4_fast_C.abi3.so (fast deterministic MXFP4 decode) & 0 local mem.
mxfp4_so = LIB_DIR / "_dsv41_mxfp4_fast_C.abi3.so"
assert mxfp4_so.is_file(), f"missing {mxfp4_so}"
torch.ops.load_library(str(mxfp4_so))
abi = int(torch.ops._dsv41_mxfp4_fast_C.abi())
assert abi == 1, f"unexpected _dsv41_mxfp4_fast_C ABI {abi}"
res_text = (LIB_DIR / "mxfp4fast_resources.txt").read_text()
assert "5120ELi1152" in res_text and "576ELi5120" in res_text, "missing TP4 N_LOCAL=576 kernels in mxfp4fast_resources.txt"
lmem_hits = [int(x) for x in re.findall(r"LOCAL:(\d+)", res_text) if int(x) > 0]
assert not lmem_hits, f"NON-ZERO LOCAL/SPILL MEM in _dsv41_mxfp4_fast_C: {lmem_hits}"

print(
    "EXT_VERIFY_OK:",
    f"a4nx_total={n_kernels}",
    f"fitq_cb5_active={n_fitq_active}(widths={sorted(fitq_inters_seen)},i8={n_fitq_i8},spills=0,i8_max_regs={fitq_i8_max_regs})",
    f"ws_by_inter={ws_by_inter}",
    f"mxfix_so={mxfix_so.stat().st_size}",
    f"mxfp4fast_abi={abi}(tp3+tp4,lmem_nonzero=0)",
)
