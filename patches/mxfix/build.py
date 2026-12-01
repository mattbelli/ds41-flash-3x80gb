#!/usr/bin/env python3
"""Build _mxfix_C.so (deterministic data-parallel MXFP4 Marlin MoE GEMM, sm_80) with no GPU.

Compiles upstream vLLM (c62590e0) Marlin MoE WNA16 kernel (bf16 x MXFP4 instantiations only)
with -DMXFIX_DP so every output tile is computed by one threadblock over the whole K range
(eliminating stream-K cross-block reduction nondeterminism).

    python3 build.py --out /opt/mxfix --build-dir /tmp/mxfix-build
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "8")

    src = HERE / "src" / "csrc"
    moe_dir = src / "moe" / "marlin_moe_wna16"
    t0 = time.time()

    subprocess.run(
        [sys.executable, str(src / "quantization" / "marlin" / "generate_kernels.py"), "8.0", str(moe_dir)],
        check=True,
    )
    kernels = sorted(glob.glob(str(moe_dir / "sm80_kernel_*.cu")))
    assert kernels, f"no generated sm80 kernels in {moe_dir}"
    print(f"generated {len(kernels)} Marlin MXFP4 kernel files", flush=True)

    a.build_dir.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)

    from torch.utils.cpp_extension import load

    load(
        name="_mxfix_C",
        sources=[str(moe_dir / "ops.cu")] + kernels,
        build_directory=str(a.build_dir),
        verbose=False,
        is_python_module=False,
        extra_include_paths=[str(src), str(moe_dir)],
        extra_cflags=["-O3", "-std=c++17", "-DMXFIX_DP"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-DMXFIX_DP",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-gencode=arch=compute_80,code=sm_80",
            "-DENABLE_FP8",
            "--threads=4",
            "-static-global-template-stub=false",
        ],
    )
    shutil.copy2(a.build_dir / "_mxfix_C.so", a.out / "_mxfix_C.so")
    for f in kernels:
        os.remove(f)
    print(f"built {a.out / '_mxfix_C.so'} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
