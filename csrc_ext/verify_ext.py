#!/usr/bin/env python3
"""CPU-only verification gate run at the end of Dockerfile.ext."""
from pathlib import Path
import re
import torch

LIB_DIR = Path("/opt/vllm-ampere-next/lib")

# 0. Confirm no legacy A4NX binary or symlink slipped into the image.
assert not (LIB_DIR / "_a4nx_ds41_C.so").exists(), "legacy _a4nx_ds41_C.so must not exist"
assert not Path("/opt/a4nx-ds41").exists(), "legacy /opt/a4nx-ds41 symlink dir must not exist"

# 1. Verify _fitq_sm80_C.so (FITQ 1.0 t2..t6, rot_in 128..1024) & 0 spills.
fitq_so = LIB_DIR / "_fitq_sm80_C.so"
assert fitq_so.is_file(), f"missing {fitq_so}"
torch.ops.load_library(str(fitq_so))
fitq_ops = torch.ops._fitq_sm80_C
assert int(fitq_ops.abi()) == 2, f"unexpected _fitq_sm80_C ABI {fitq_ops.abi()}"
assert hasattr(fitq_ops, "moe_out")
ws_by_inter = {}
for inter in (512, 640, 768):
    ws = int(fitq_ops.moe_workspace_size(2048, 5120, inter, 6, 384))
    assert 0 < ws < 75_000_000, f"unexpected workspace for I={inter}: {ws} floats"
    ws_by_inter[inter] = ws

ptxas = (LIB_DIR / "fitq_ptxas.txt").read_text().splitlines()
assert len(ptxas) > 1, "empty fitq_ptxas.txt"

_GEMM_RE = re.compile(
    r"GemmShape<(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*([^,>]+),\s*(true|false)>"
)
n_total = 0
n_i8 = 0
n_i8b = 0
n_core = 0
widths_seen = set()
codes_seen = set()
i8_spills = []
core_spills = []
i8b_spills = []
i8_max_regs = 0
for line in ptxas[1:]:
    parts = line.split("\t", 3)
    if len(parts) != 4:
        continue
    regs, st, ld, name = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
    n_total += 1
    mg = _GEMM_RE.search(name)
    if mg:
        k_dim, n_dim = int(mg.group(1)), int(mg.group(2))
        code_tok = mg.group(6).strip()
        is_block = mg.group(7) == "true"
        if k_dim in (512, 640, 768):
            widths_seen.add(k_dim)
        if n_dim in (512, 640, 768):
            widths_seen.add(n_dim)
        codes_seen.add(code_tok)
        if is_block:
            n_i8b += 1
            if st > 0 or ld > 0:
                i8b_spills.append((regs, st, ld, name))
        else:
            n_i8 += 1
            i8_max_regs = max(i8_max_regs, regs)
            if st > 0 or ld > 0:
                i8_spills.append((regs, st, ld, name))
    elif "fitq::" in name:
        n_core += 1
        if st > 0 or ld > 0:
            core_spills.append((regs, st, ld, name))

assert widths_seen == {512, 640, 768}, f"unexpected FITQ widths: {sorted(widths_seen)}"
assert len(codes_seen) == 7, f"expected 7 FITQ code types, found {sorted(codes_seen)}"
assert n_i8 == 126, f"expected 126 FITQ i8 GEMM kernels (7x3x6), found {n_i8}"
assert n_i8b == 63, f"expected 63 FITQ i8b GEMM kernels (7x3x3), found {n_i8b}"
assert n_core == 26, f"expected 26 FITQ core kernels (incl. shared gate_up), found {n_core}"
assert i8_max_regs <= 128, f"FITQ i8 GEMM exceeded 128 regs: {i8_max_regs}"
assert not i8_spills, f"NON-ZERO SPILLS in FITQ i8 GEMM kernels: {i8_spills[:5]}"
assert not core_spills, f"NON-ZERO SPILLS in FITQ core kernels: {core_spills[:5]}"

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
    f"fitq_total={n_total}(codes=7,widths={sorted(widths_seen)},i8={n_i8},i8_spills=0,i8_max_regs={i8_max_regs},"
    f"i8b={n_i8b},i8b_spills={len(i8b_spills)},core={n_core},core_spills=0)",
    f"ws_mib={ {k: round(v * 4 / 2**20, 1) for k, v in ws_by_inter.items()} }",
    f"mxfix_so={mxfix_so.stat().st_size}",
    f"mxfp4fast_abi={abi}(tp3+tp4,lmem_nonzero=0)",
)
