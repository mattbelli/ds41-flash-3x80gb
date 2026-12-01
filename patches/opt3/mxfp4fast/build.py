# SPDX-License-Identifier: Apache-2.0
"""Build _dsv41_mxfp4_fast_C (sm_80) inside the serving image, no GPU. Adapted from vllm-sm80
models/deepseek-v4.1-flash/native/dsv4_moe/build.py (Apache-2.0).

    python3 build.py --out DIR [--build-dir DIR]

Writes DIR/_dsv41_mxfp4_fast_C.abi3.so (ATen C++ API: tied to the torch build it is compiled against),
DIR/build.log (full nvcc output incl. ptxas -v) and DIR/resources.txt (registers / spills / smem per kernel).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "_dsv41_mxfp4_fast_C"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-dir", default=None)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), "/usr/local/cuda/bin",
                                          os.environ.get("PATH", "")])
    from torch.utils import cpp_extension

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    build_dir = Path(a.build_dir or out / "build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    flags = ["-O3", "-std=c++20"]
    cuda_flags = [*flags, "--expt-relaxed-constexpr", "-lineinfo", "-Xptxas=-v",
                  "-gencode=arch=compute_80,code=sm_80", "-static-global-template-stub=false",
                  "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                  "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
    t = time.time()
    cpp_extension.load(name=NAME, sources=[str(HERE / "csrc" / "dsv41_mxfp4_fast.cu")],
                       extra_cuda_cflags=cuda_flags, extra_cflags=flags,
                       build_directory=str(build_dir), is_python_module=False, verbose=True)
    so = out / f"{NAME}.abi3.so"
    shutil.copy2(build_dir / f"{NAME}.so", so)
    print(f"built {so} in {time.time() - t:.0f} s", flush=True)
    # per-kernel resources from the cubin (authoritative; ptxas -v lines are in the build log too)
    r = subprocess.run(["cuobjdump", "--dump-resource-usage", str(so)], capture_output=True, text=True)
    (out / "resources.txt").write_text(r.stdout + r.stderr)
    regs = [int(x) for x in re.findall(r"REG:(\d+)", r.stdout)]
    print(f"kernels {len(regs)}  REG min/max {min(regs) if regs else '-'}/{max(regs) if regs else '-'}", flush=True)


if __name__ == "__main__":
    main()
