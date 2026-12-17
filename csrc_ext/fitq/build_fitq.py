#!/usr/bin/env python3
"""build_fitq.py - build _fitq_sm80_C.so for sm_80 without a GPU.

Runs with CUDA_VISIBLE_DEVICES="" and TORCH_CUDA_ARCH_LIST="8.0" (using the
CUDA driver stub library when needed). Compiles the 7 FITQ 1.0 code-type GEMM
translation units in parallel and writes a demangled ptxas register/spill
report to <out>/ptxas.txt.

    python3 build_fitq.py --out /opt/vllm-ampere-next/lib --build-dir /tmp/build-fitq
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "_fitq_sm80_C"
SOURCES = (
    "csrc/fitq_moe_core.cu",
    "csrc/fitq_gemm_t2.cu",
    "csrc/fitq_gemm_t2p5.cu",
    "csrc/fitq_gemm_t3.cu",
    "csrc/fitq_gemm_t3p5.cu",
    "csrc/fitq_gemm_t4.cu",
    "csrc/fitq_gemm_t5.cu",
    "csrc/fitq_gemm_t6.cu",
    "csrc/module.cpp",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "8")

    import torch
    from torch.utils import cpp_extension

    print(
        f"torch {torch.__version__} cuda {torch.version.cuda} "
        f"CUDA_HOME {cpp_extension.CUDA_HOME} MAX_JOBS={os.environ['MAX_JOBS']}",
        flush=True,
    )
    args.build_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    defines = ["-DNDEBUG", "-DUSE_CUDA"]
    cuda_flags = [
        "-O3",
        "-std=c++20",
        *defines,
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-Xptxas=-v",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    log = args.out / "build.log"
    src_paths = [str(HERE / s) for s in SOURCES]
    code = (
        "from torch.utils import cpp_extension as c; "
        f"c.load(name={NAME!r}, sources={src_paths!r}, "
        f"extra_include_paths=[{str(HERE / 'csrc')!r}], "
        f"extra_cuda_cflags={cuda_flags!r}, "
        f"extra_cflags=['-O3', '-std=gnu++20', *{defines!r}], "
        f"build_directory={str(args.build_dir)!r}, "
        "is_python_module=False, verbose=True, with_cuda=True)"
    )
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text()
    if r.returncode != 0:
        print(text[-8000:], flush=True)
        sys.exit(f"build failed ({r.returncode}); full log {log}")

    shutil.copy2(args.build_dir / f"{NAME}.so", args.out / f"{NAME}.so")

    rows: list[tuple[str, int, tuple[int, int]]] = []
    fn: str | None = None
    spill = (0, 0)
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for 'sm_80'", line)
        if m:
            fn, spill = m.group(1), (0, 0)
            continue
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and fn:
            spill = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m and fn:
            rows.append((fn, int(m.group(1)), spill))
            fn = None

    dem = subprocess.run(
        ["c++filt"],
        input="\n".join(r[0] for r in rows),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    dem_lines = dem.splitlines()
    assert len(dem_lines) == len(rows), (len(dem_lines), len(rows))
    with open(args.out / "ptxas.txt", "w") as f:
        f.write("registers\tspill_st\tspill_ld\tkernel\n")
        for (_, regs, sp), d in zip(rows, dem_lines):
            f.write(f"{regs}\t{sp[0]}\t{sp[1]}\t{d}\n")

    spills = sum(1 for r in rows if r[2][0] or r[2][1])
    print(
        f"{args.out / (NAME + '.so')}  kernels={len(rows)}  "
        f"with_spill={spills}  max_regs={max((r[1] for r in rows), default=0)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
