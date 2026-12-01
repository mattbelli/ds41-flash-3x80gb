#!/usr/bin/env python3
"""dsv41 TP3: the tensor-core EXL3 MoE kernels at the three-way expert split (intermediate 2304 / 3 = 768 per rank).

- moe_v2_try.cu (decode, 1-64 rows): LaneTiling<5120, 768> from the same LaneTilingTp family as 640 / 512; the down
  operand gets 2 short slices of 24 k16 steps (768 = 2 x 384), like 640 (2 x 20) and 512 (2 x 16); long slices are
  the whole K. with_shape() and the shape message learn 768.
- moe_prefill_try.cu (prefill, 65+ rows): X(5120, 768, 6) and X(5120, 768, 4). 768 = 512 + 2 x 128 fits the down
  operand's "512 f + 128 t" form; 768 % 256 == 0 keeps two n16 tiles per warp in the gate/up GEMM, as at 512.
- exl3_tc_hook.py: admits a local intermediate of 768 only with DSV41_TC768=1; sizes the shared workspace for 768
  from the try libraries; and never hands a 768 layer to the original CurtisAccelerate kernels (built for 640 / 512
  only), so with a try variant off those rows take the stock EXL3 path instead of failing.
640 / 512 instantiations and the TP4 slice layouts are unchanged.
usage: patch_tc768.py <moe_v2_try.cu> <moe_prefill_try.cu> <exl3_tc_hook.py> [--check]"""
import sys
from pathlib import Path

CHECK = "--check" in sys.argv
V2, PRE, HOOK = (Path(a) for a in sys.argv[1:4])
MARK = "dsv41 TP3"
bad = []


def patch(p, pairs):
    s = p.read_text()
    if MARK in s:
        print("already patched", p)
        return
    for old, new in pairs:
        n = s.count(old)
        if n != 1:
            bad.append(f"{p.name}: anchor found {n}x: {old.strip()[:80]!r}")
            continue
        s = s.replace(old, new)
    if CHECK:
        print("check", p, "ok" if not bad else "FAIL")
        return
    p.write_text(s)
    print("patched", p)


patch(V2, [
    ("  static constexpr int kDownShortSliceTiles = kI == 640 ? 20 : 16;\n",
     "  static constexpr int kDownShortSliceTiles = kI == 640 ? 20 : kI == 768 ? 24 : 16;  // dsv41 TP3: 768 = 2 x 384\n"),
    ("template <>\nstruct LaneTiling<5120, 512> : LaneTilingTp<512> {};\n",
     "template <>\nstruct LaneTiling<5120, 512> : LaneTilingTp<512> {};\n"
     "// dsv41 TP3: the three-way split of 2304\n"
     "template <>\nstruct LaneTiling<5120, 768> : LaneTilingTp<768> {};\n"),
    ("  if (hpad == 5120 && ipad == 512) {\n    f(LaneShape<5120, 512>{});\n    return true;\n  }\n",
     "  if (hpad == 5120 && ipad == 512) {\n    f(LaneShape<5120, 512>{});\n    return true;\n  }\n"
     "  if (hpad == 5120 && ipad == 768) {  // dsv41 TP3\n    f(LaneShape<5120, 768>{});\n    return true;\n  }\n"),
    ("with intermediate 2304, 640 or 512 only\"", "with intermediate 2304, 768, 640 or 512 only\""),
])

patch(PRE, [
    ("#define EXL3_MOE_PREFILL_CONFIGS(X) X(5120, 640, 6) X(5120, 640, 4) X(5120, 512, 6) X(5120, 512, 4)\n",
     "#define EXL3_MOE_PREFILL_CONFIGS(X) X(5120, 640, 6) X(5120, 640, 4) X(5120, 512, 6) X(5120, 512, 4) \\\n"
     "  X(5120, 768, 6) X(5120, 768, 4) /* dsv41 TP3 */\n"),
])

patch(HOOK, [
    ("    if intermediate not in (640, 512):\n",
     "    # dsv41 TP3: 768 (2304 / 3) only with DSV41_TC768=1; only the recipe's try kernels are built for it\n"
     "    if intermediate not in ((640, 512, 768) if os.environ.get(\"DSV41_TC768\", \"0\") == \"1\" else (640, 512)):\n"),
    ("            workspace = torch.empty(max(n_v2, n_pre), dtype=torch.float32, device=device)\n",
     "            if intermediate == 768:  # dsv41 TP3: size for 768 with the try libraries that run it\n"
     "                torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_v2try.abi3.so\")\n"
     "                torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_try.abi3.so\")\n"
     "                n_v2 = max(n_v2, int(torch.ops._dsv41_mm_v2try.moe_workspace_size_v2_try(\n"
     "                    64, _HIDDEN, 768, _TOPK, _EXPERTS)))\n"
     "                n_pre = max(n_pre, int(torch.ops._dsv41_mm_try.moe_workspace_size_prefill_try(\n"
     "                    _TC_PREFILL_ROWS, _HIDDEN, 768, _TOPK, _EXPERTS)))\n"
     "            workspace = torch.empty(max(n_v2, n_pre), dtype=torch.float32, device=device)\n"),
    ("    tc = getattr(layer, \"_exl3_tc\", None)\n    if tc is None or x2d.dim() != 2:\n        return None\n",
     "    tc = getattr(layer, \"_exl3_tc\", None)\n    if tc is None or x2d.dim() != 2:\n        return None\n"
     "    if tc[\"intermediate\"] == 768:  # dsv41 TP3: the original kernels are 640 / 512 only\n        return None\n"),
])

if bad:
    print("\n".join("FAIL " + b for b in bad))
    sys.exit(1)
print("tc768 patch", "check OK" if CHECK else "applied")
