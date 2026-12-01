#!/usr/bin/env python3
"""patch_loadfast.py SITE_PACKAGES [--check]

dsv41 loadfast (gnmac-v41/loadfast): two hooks in vllm_exl3/exl3.py, both inert unless DSV41_LOADFAST=1 or
DSV41_LOADFAST_CHECKSUM=1 is set (with both unset the code path is the tp3-r5 one: one os.environ lookup per call).
  1. Exl3MoEMethod._load_exl3: before any slicing, ask dsv41_loadfast.try_layer(owner). If the layer's cache file
     matches its manifest, the layer is filled from the cache (background reader, O_DIRECT, pinned, async H2D) and
     every checkpoint tensor of that layer is acknowledged without being read.
  2. Exl3MoEMethod.process_weights_after_loading: first statement waits for the reader (and repairs any layer
     whose read failed by loading it the normal way), then logs the per-layer checksum if asked.
Also installs dsv41_loadfast.py next to exl3.py. Anchors must match exactly once; idempotent; --check only verifies.
"""
import os
import shutil
import sys

MARK = "# dsv41 loadfast (gnmac-v41/loadfast)"
A1 = '''        owner_mod = owner if owner is not None else getattr(param, "_exl3_owner", None)
        tp_rank, tp_size = _resolve_tp_geometry(owner_mod, param)
'''
B1 = f'''        owner_mod = owner if owner is not None else getattr(param, "_exl3_owner", None)
        {MARK}: DSV41_LOADFAST=1 fills the whole layer from the per-rank cache
        if (owner_mod is not None and os.environ.get("DSV41_LOADFAST", "0") == "1"
                and hasattr(owner_mod, "gate_trellis")):
            from . import dsv41_loadfast as _dsv41_lf
            if _dsv41_lf.try_layer(owner_mod):
                return True if return_success else None
        tp_rank, tp_size = _resolve_tp_geometry(owner_mod, param)
'''
A2 = '''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        store = getattr(layer, "_exl3_mixed_store", None)
'''
B2 = f'''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        {MARK}: wait for the cache reader, optional per-layer checksum
        if os.environ.get("DSV41_LOADFAST", "0") == "1" or os.environ.get("DSV41_LOADFAST_CHECKSUM", "0") == "1":
            from . import dsv41_loadfast as _dsv41_lf
            _dsv41_lf.before_post_load(layer)
        store = getattr(layer, "_exl3_mixed_store", None)
'''


def main():
    sp = sys.argv[1]
    check = "--check" in sys.argv
    p = f"{sp}/vllm_exl3/exl3.py"
    mod_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsv41_loadfast.py")
    mod_dst = f"{sp}/vllm_exl3/dsv41_loadfast.py"
    s = open(p).read()
    if MARK in s:
        ok = s.count(MARK) == 2 and os.path.exists(mod_dst)
        print(f"loadfast: already patched ({'module present' if os.path.exists(mod_dst) else 'MODULE MISSING'})")
        return 0 if ok else 1
    for name, a in (("_load_exl3", A1), ("process_weights_after_loading", A2)):
        if s.count(a) != 1:
            print(f"loadfast: anchor {name} matched {s.count(a)} times in {p}")
            return 1
    if check:
        print("loadfast: anchors ok (not applied)")
        return 0
    open(p, "w").write(s.replace(A1, B1).replace(A2, B2))
    shutil.copyfile(mod_src, mod_dst)
    print("loadfast: applied (2 hooks in exl3.py, dsv41_loadfast.py installed)")
    return 0


sys.exit(main())
