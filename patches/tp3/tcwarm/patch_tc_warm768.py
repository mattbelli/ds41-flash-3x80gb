#!/usr/bin/env python3
"""dsv41 TP3: the tensor-core hook's build-time warmup at intermediate 768.

Found in window 5 (2026-11-24): with TP3_TC=1 every layer logged
  "EXL3 TC MoE layer=? build failed: EXL3 MoE v2 supports hidden 5120 and intermediate 640 or 512 only"
(120 lines = 40 layers x 3 ranks). try_build() warms the layer with the ORIGINAL moe_out_v2 / moe_out_prefill, which
are built for 640 / 512 only; the exception sets layer._exl3_tc = None, so the 768-capable try kernels (variants
dsv41_moe_v2try / dsv41_moe_try, which need layer._exl3_tc) never ran and every call fell back to the stock path.
Fix: at 768, warm with the try kernels (same arguments; out / workspace / limit order as the variants call them).
usage: patch_tc_warm768.py <exl3_tc_hook.py> [--check]"""
import sys

path = sys.argv[1]
check = "--check" in sys.argv
src = open(path).read()
MARK = "# dsv41 TP3 tc-warm768"
OLD = """    fn = ops.moe_out_v2 if which == "v2" else ops.moe_out_prefill
    fn(
"""
NEW = """    if tc["intermediate"] == 768:  %s: the original kernels are 640 / 512 only; warm the try kernels
        fn = (torch.ops._dsv41_mm_v2try.moe_out_v2_try if which == "v2"
              else torch.ops._dsv41_mm_try.moe_out_prefill_try)
        fn(
            x, ids, weights, tc["ptrs"], tc["meta"], tc["emap"],
            tc["intermediate"], tc["bits_x2"], out, tc["workspace"], 10.0,
        )
        return
    fn = ops.moe_out_v2 if which == "v2" else ops.moe_out_prefill
    fn(
""" % MARK
if MARK in src:
    print("tc-warm768 patch already applied"); sys.exit(0)
if src.count(OLD) != 1:
    print("tc-warm768 patch: anchor found %d times, expected 1" % src.count(OLD)); sys.exit(1)
if 'if intermediate == 768:  # dsv41 TP3: size for 768' not in src:
    print("tc-warm768 patch: the tc768 patch is not applied to this file"); sys.exit(1)
if check:
    print("tc-warm768 patch check OK"); sys.exit(0)
open(path, "w").write(src.replace(OLD, NEW))
print("tc-warm768 patch applied")
