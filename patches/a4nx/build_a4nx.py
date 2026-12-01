#!/usr/bin/env python3
"""build_a4nx.py - build _a4nx_ds41_C for sm_80 without a GPU (CUDA_VISIBLE_DEVICES empty, TORCH_CUDA_ARCH_LIST 8.0).
Flags follow the image's tc_moe/build_standalone.py (same kernel lineage) plus -Xptxas -v, whose register / spill
lines go to <out>/ptxas.txt. TORCH_LIBRARY is not stable ABI: the .so matches the torch it was built with.

    python3 build_a4nx.py --out /opt/a4nx-ds41/lib --build-dir /tmp/a4nx-build
"""
import argparse, os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "_a4nx_ds41_C"
SOURCES = ("csrc/moe_prefill.cu", "csrc/module_a4nx.cpp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "2")
    import torch
    from torch.utils import cpp_extension
    print(f"torch {torch.__version__} cuda {torch.version.cuda} CUDA_HOME {cpp_extension.CUDA_HOME}", flush=True)
    a.build_dir.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    defines = ["-DNDEBUG", "-DUSE_CUDA"]
    cuda_flags = ["-O3", "-std=c++20", *defines, "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
                  "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                  "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
    log = a.out / "build.log"
    # cpp_extension prints ptxas -v on stderr of ninja; capture by running the load in a child with verbose on
    code = (f"import sys; from torch.utils import cpp_extension as c; "
            f"c.load(name={NAME!r}, sources={[str(HERE / s) for s in SOURCES]!r}, "
            f"extra_include_paths=[{str(HERE / 'csrc')!r}], extra_cuda_cflags={cuda_flags!r}, "
            f"extra_cflags=['-O3','-std=gnu++20',*{defines!r}], build_directory={str(a.build_dir)!r}, "
            f"is_python_module=False, verbose=True, with_cuda=True)")
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text()
    if r.returncode != 0:
        print(text[-6000:])
        sys.exit(f"build failed ({r.returncode}); full log {log}")
    shutil.copy2(a.build_dir / f"{NAME}.so", a.out / f"{NAME}.so")
    # ptxas summary: function name, registers, spill stores / loads
    rows, fn, spill = [], None, (0, 0)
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
    dem = subprocess.run(["c++filt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout
    with open(a.out / "ptxas.txt", "w") as f:
        f.write("registers\tspill_st\tspill_ld\tkernel\n")
        for (fn, regs, sp), d in zip(rows, dem.splitlines()):
            f.write(f"{regs}\t{sp[0]}\t{sp[1]}\t{d}\n")
    spills = sum(1 for r in rows if r[2][0] or r[2][1])
    print(f"{a.out / (NAME + '.so')}  kernels {len(rows)}  with spill {spills}  max registers "
          f"{max((r[1] for r in rows), default=0)}")


if __name__ == "__main__":
    main()
