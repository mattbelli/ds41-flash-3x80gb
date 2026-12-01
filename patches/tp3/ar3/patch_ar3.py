#!/usr/bin/env python3
"""dsv41 TP3: the vendored FlashInfer PCIe IPC all-reduce at world size 3, plus two shapes for one slow link.

What it changes (world sizes 2 / 4 / 8 behave exactly as before; every 3-rank path is off unless DSV41_TP3_IPC=1):
- header: world_size 3 dispatch for kUnstaged / kStaged / kStagedRing / kTrueRing (the stock templates are generic
  in WorldSize; the true ring already puts the remainder in the last chunk, so 640 packs per row split 213/213/214),
  and two new variants, world size 3 and 16-bit only: kPair = 5 (two x16 owners, slow rank owns nothing) and
  kStar = 6 (hub rank 0). Kernels: ar3_variants.inc.
- FFI (.cu): admits world size 3; kTrueRing at 3 or 4; kPair / kStar at 3 only.
- policy: IpcVariant.PAIR / STAR; _admits(3) only with DSV41_TP3_IPC=1; a seed for 3; launchability rules;
  DSV41_AR3_VARIANTS=a,b,... limits which variants a 3-rank group may use (names: unstaged, staged, staged_ring,
  true_ring, pair, star), so the window can A/B them. vLLM's startup tune() then picks the fastest allowed per size.
- tuning: the 3-rank cache file name carries the DSV41_AR3_VARIANTS filter, so an A/B run never reuses another
  run's picks.
- pcie_ipc_ar.py and vLLM's flashinfer_pcie_ipc_all_reduce.py: world size 3 supported when DSV41_TP3_IPC=1.
usage: patch_ar3.py <flashinfer package dir> <vllm package dir> [--check]"""
import sys
from pathlib import Path

FI, VL = Path(sys.argv[1]), Path(sys.argv[2])
CHECK = "--check" in sys.argv
HERE = Path(__file__).resolve().parent
MARK = "dsv41 TP3"
bad = []


def patch(p, pairs, mark=MARK):
    s = p.read_text()
    if mark in s:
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


def macro(lines):
    """Lines for the FI_PCIE_IPC_SELECT macro body: pad and end each with a backslash like the stock ones."""
    return "".join(f"{ln:<87}\\\n" for ln in lines)


# ---- header -----------------------------------------------------------------------------------------------------
hdr = FI / "data/include/flashinfer/comm/pcie_ipc_all_reduce.cuh"
w3 = macro([
    "    if (world_size == 3) { /* dsv41 TP3 */",
    "      switch (variant) {",
    "        case Variant::kUnstaged:",
    "          return FI_PCIE_IPC_LAUNCH((push_oneshot_param_kernel<T, 3, PDL, false>), PDL);",
    "        case Variant::kStaged:",
    "          return FI_PCIE_IPC_LAUNCH((ipc_rsag_push_param_kernel<T, 3, PDL>), PDL);",
    "        case Variant::kStagedRing:",
    "          return FI_PCIE_IPC_LAUNCH((ipc_rsag_ring_push_param_kernel<T, 3, PDL>), PDL);",
    "        case Variant::kTrueRing:",
    "        case Variant::kPair:",
    "        case Variant::kStar:",
    "          if constexpr (sizeof(T) == 2) {",
    "            if (variant == Variant::kPair)",
    "              return FI_PCIE_IPC_LAUNCH((ipc_pair3_param_kernel<T, PDL>), PDL);",
    "            if (variant == Variant::kStar)",
    "              return FI_PCIE_IPC_LAUNCH((ipc_star3_param_kernel<T, PDL>), PDL);",
    "            return FI_PCIE_IPC_LAUNCH((ipc_true_ring_param_kernel<T, 3, PDL>), PDL);",
    "          } else {",
    "            return FI_PCIE_IPC_LAUNCH((ipc_rsag_ring_push_param_kernel<T, 3, PDL>), PDL);",
    "          }",
    "        default:",
    "          return cudaErrorInvalidValue;",
    "      }",
    "    }",
])
patch(hdr, [
    ("  kTrueRing = 4,    // dsv41: cut-through neighbour ring without barriers; world_size 4\n",
     "  kTrueRing = 4,    // dsv41: cut-through neighbour ring without barriers; world_size 4 (and 3: dsv41 TP3)\n"
     "  kPair = 5,        // dsv41 TP3: two x16 owners, slow rank world_size - 1 owns nothing; world_size 3\n"
     "  kStar = 6,        // dsv41 TP3: hub rank 0 sums and broadcasts; world_size 3\n"),
    ("constexpr int kVariantCount = 5;", "constexpr int kVariantCount = 7;"),
    ("template <typename Kernel, typename... Args>\ninline cudaError_t launch(",
     (HERE / "ar3_variants.inc").read_text() + "template <typename Kernel, typename... Args>\ninline cudaError_t launch("),
    ("    switch (variant) {                                                                     \\\n"
     "      case Variant::kUnstaged:                                                             \\\n"
     "        return FI_PCIE_IPC_LAUNCH((push_oneshot_param_kernel<T, 4, PDL, false>), PDL);",
     w3 +
     "    switch (variant) {                                                                     \\\n"
     "      case Variant::kUnstaged:                                                             \\\n"
     "        return FI_PCIE_IPC_LAUNCH((push_oneshot_param_kernel<T, 4, PDL, false>), PDL);"),
])

# ---- FFI ----------------------------------------------------------------------------------------------------------
ffi = FI / "data/csrc/pcie_ipc_all_reduce.cu"
patch(ffi, [
    ("  TVM_FFI_ICHECK(world_size == 2 || world_size == 4 || world_size == 8)\n"
     "      << \"pcie ipc all-reduce supports world_size 2, 4 or 8, got \" << world_size;\n"
     "  TVM_FFI_ICHECK_GT(max_numel, 0)",
     "  TVM_FFI_ICHECK(world_size == 2 || world_size == 3 || world_size == 4 || world_size == 8)  // dsv41 TP3: + 3\n"
     "      << \"pcie ipc all-reduce supports world_size 2, 3, 4 or 8, got \" << world_size;\n"
     "  TVM_FFI_ICHECK_GT(max_numel, 0)"),
    ("  TVM_FFI_ICHECK(world_size == 2 || world_size == 4 || world_size == 8)\n"
     "      << \"pcie ipc all-reduce supports world_size 2, 4 or 8, got \" << world_size;\n"
     "  TVM_FFI_ICHECK(rank >= 0",
     "  TVM_FFI_ICHECK(world_size == 2 || world_size == 3 || world_size == 4 || world_size == 8)\n"
     "      << \"pcie ipc all-reduce supports world_size 2, 3, 4 or 8, got \" << world_size;\n"
     "  TVM_FFI_ICHECK(rank >= 0"),
    ("  TVM_FFI_ICHECK(!(algo == fi::Variant::kTrueRing && h->world_size != 4))\n"
     "      << \"kTrueRing (dsv41) is world_size 4 only\";\n",
     "  TVM_FFI_ICHECK(!(algo == fi::Variant::kTrueRing && h->world_size != 4 && h->world_size != 3))\n"
     "      << \"kTrueRing (dsv41) is world_size 3 or 4 only\";\n"
     "  TVM_FFI_ICHECK(!((algo == fi::Variant::kPair || algo == fi::Variant::kStar) && h->world_size != 3))\n"
     "      << \"kPair / kStar (dsv41 TP3) are world_size 3 only\";\n"),
])

# ---- policy -------------------------------------------------------------------------------------------------------
pol = FI / "comm/pcie_ipc_policy.py"
patch(pol, [
    ("from dataclasses import dataclass, replace\n",
     "import os  # dsv41 TP3\nfrom dataclasses import dataclass, replace\n"),
    ("    TRUE_RING = 4\n",
     "    TRUE_RING = 4\n"
     "    # dsv41 TP3 (tp3/ar3/patch_ar3.py): world size 3 only, 16-bit payloads\n"
     "    PAIR = 5\n"
     "    STAR = 6\n"
     "\n"
     "\n"
     "def _tp3_on() -> bool:\n"
     "    return os.environ.get(\"DSV41_TP3_IPC\", \"0\") == \"1\"\n"
     "\n"
     "\n"
     "def _tp3_allowed() -> tuple:\n"
     "    \"\"\"Variants a 3-rank group may use: DSV41_AR3_VARIANTS=staged,true_ring,... (default: all).\"\"\"\n"
     "    raw = os.environ.get(\"DSV41_AR3_VARIANTS\", \"\").strip()\n"
     "    if not raw:\n"
     "        return (IpcVariant.UNSTAGED, IpcVariant.STAGED, IpcVariant.STAGED_RING, IpcVariant.TRUE_RING,\n"
     "                IpcVariant.PAIR, IpcVariant.STAR)\n"
     "    return tuple(IpcVariant[n.strip().upper()] for n in raw.split(\",\") if n.strip())\n"),
    ("    if world_size not in (2, 4, 8):\n        return False\n",
     "    if world_size not in ((2, 3, 4, 8) if _tp3_on() else (2, 4, 8)):  # dsv41 TP3\n        return False\n"),
    ("    if world_size == 2:\n        # Staging moves",
     "    if world_size == 3:\n"
     "        # dsv41 TP3: the stock shapes, as at four ranks, unless the filter leaves only the new ones; tune() then\n"
     "        # measures every allowed variant and keeps the fastest per size.\n"
     "        allowed = _tp3_allowed()\n"
     "        order = ((IpcVariant.STAGED_RING, IpcVariant.TRUE_RING, IpcVariant.PAIR) if payload >= _SEED_STAGE_BYTES\n"
     "                 else (IpcVariant.STAGED, IpcVariant.PAIR, IpcVariant.TRUE_RING))\n"
     "        v = next((x for x in order + tuple(allowed) if x in allowed), IpcVariant.STAGED)\n"
     "        blocks = {IpcVariant.STAGED: 1, IpcVariant.UNSTAGED: 16,\n"
     "                  IpcVariant.STAGED_RING: max(1, min(_SEED_RING_MAX_BLOCKS, payload // _SEED_RING_BYTES_PER_BLOCK)),\n"
     "                  }.get(v, 4)  # 4 blocks for the sentinel kernels (true ring, pair, star)\n"
     "        return IpcLaunchConfig(min(blocks, max_blocks), 256, v)\n"
     "    if world_size == 2:\n        # Staging moves"),
    ("    if config.variant == IpcVariant.TRUE_RING and (world_size != 4 or config.blocks > 16):\n        return False\n",
     "    if config.variant == IpcVariant.TRUE_RING and (world_size not in (3, 4) or config.blocks > 16):\n"
     "        return False\n"
     "    # dsv41 TP3: the sentinel kernels spin on packs from other blocks' peers, so all blocks must be resident.\n"
     "    if config.variant in (IpcVariant.PAIR, IpcVariant.STAR) and (world_size != 3 or config.blocks > 16):\n"
     "        return False\n"
     "    if world_size == 3 and config.variant not in _tp3_allowed():\n"
     "        return False\n"),
])

# ---- tuning cache name ----------------------------------------------------------------------------------------------
tun = FI / "comm/pcie_ipc_tuning.py"
patch(tun, [
    ("    return str(base / f\"pcie_ipc_all_reduce_ws{world_size}.json\")\n",
     "    tag = \"\"\n"
     "    if world_size == 3 and os.environ.get(\"DSV41_AR3_VARIANTS\"):  # dsv41 TP3: one cache per A/B filter\n"
     "        tag = \"_\" + os.environ[\"DSV41_AR3_VARIANTS\"].replace(\",\", \"-\")\n"
     "    return str(base / f\"pcie_ipc_all_reduce_ws{world_size}{tag}.json\")\n"),
])

# ---- world-size gates in Python ---------------------------------------------------------------------------------
ar = FI / "comm/pcie_ipc_ar.py"
patch(ar, [
    ("_SUPPORTED_WORLD_SIZES = (2, 4, 8)\n",
     "import os as _os  # dsv41 TP3\n"
     "_SUPPORTED_WORLD_SIZES = (2, 3, 4, 8) if _os.environ.get(\"DSV41_TP3_IPC\", \"0\") == \"1\" else (2, 4, 8)\n"),
])
vw = VL / "distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
patch(vw, [
    ("_SUPPORTED_WORLD_SIZES = (2, 4, 8)\n",
     "import os as _os  # dsv41 TP3\n"
     "_SUPPORTED_WORLD_SIZES = (2, 3, 4, 8) if _os.environ.get(\"DSV41_TP3_IPC\", \"0\") == \"1\" else (2, 4, 8)\n"),
])

if bad:
    print("\n".join("FAIL " + b for b in bad))
    sys.exit(1)
print("ar3 patch", "check OK" if CHECK else "applied")
