#!/usr/bin/env python3
"""Apply overlay/vllm and overlay/vllm_sm80 onto site-packages and py_compile."""
from pathlib import Path
import py_compile
import shutil
import sys
import sysconfig

src_root = Path(sys.argv[1]).resolve()
platlib = Path(sysconfig.get_path("platlib")).resolve()
applied = []

for pkg in ("vllm", "vllm_sm80"):
    pkg_src = src_root / pkg
    if not pkg_src.is_dir():
        continue
    pkg_dst = platlib / pkg
    if not pkg_dst.is_dir():
        raise SystemExit(f"Target package not installed: {pkg_dst}")
    for src in sorted(pkg_src.rglob("*")):
        if not src.is_file() or "__pycache__" in src.parts or src.suffix == ".pyc":
            continue
        rel = src.relative_to(pkg_src)
        dst = pkg_dst / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if dst.suffix == ".py":
            py_compile.compile(str(dst), doraise=True)
        applied.append(f"{pkg}/{rel}")

print(f"OVERLAY_APPLIED_OK: {len(applied)} files")
for item in applied:
    print(f"  + {item}")
