#!/usr/bin/env python3
"""dsv41 TP3: head tile of the sm80 split-K sparse-MLA decode kernels by env (DSV41_DECODE_BLOCK_H, default 16 =
stock). At TP3 a rank has 24 heads (72 padded / 3): the stock 16-wide tile runs 2 tiles with 8 heads masked in the
second, and reads each KV block twice (the latent is shared by all heads). 32 runs one tile (8 masked) and reads the KV
once, at twice the accumulator registers per program. Triton tiles are powers of two, so a 24-wide tile is not
available; tl.dot needs at least 16 rows, so 8 is not either. Apply after patch_attn_splitk.py.
usage: patch_splitk_bh.py <vllm/v1/attention/ops/rocm_aiter_mla_sparse.py> [--check]"""
import sys

p = sys.argv[1]
s = open(p).read()
MARK = "DSV41_DECODE_BLOCK_H"
if MARK in s:
    print("already patched", p)
    sys.exit(0)
old = "    block_h = 16\n    if out is None:\n        out = torch.empty_like(q, dtype=torch.bfloat16)\n"
new = ("    block_h = int(_ds41_os.environ.get(\"DSV41_DECODE_BLOCK_H\", \"16\"))  # dsv41 TP3: 16 (stock) or 32\n"
       "    if block_h not in (16, 32):\n        block_h = 16\n"
       "    if out is None:\n        out = torch.empty_like(q, dtype=torch.bfloat16)\n")
if s.count(old) != 1 or "_ds41_os" not in s:
    print("FAIL anchor", s.count(old), "_ds41_os" in s)
    sys.exit(1)
if "--check" in sys.argv:
    print("splitk block_h patch check OK", p)
    sys.exit(0)
open(p, "w").write(s.replace(old, new))
print("patched", p)
