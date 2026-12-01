#!/usr/bin/env python3
"""build_cache.py --rank R [--tp 3] [--layers all|0-39|0,5,7] [--threads 8] [--verify]

Offline, CPU-only builder of the dsv41 loadfast cache for one rank (run one process per rank, see build_cache.sh).
Per layer: the image's own _load_exl3 on CPU arenas (lfcpu.normal_load), then dsv41_loadfast.write_layer: the
layer's arenas + scales + markers, 4 KiB aligned, with a manifest keyed exactly as the engine keys it (same code:
dsv41_loadfast.layer_key). A layer whose manifest already matches is skipped (resumable).
--verify re-reads each written file (O_DIRECT) into a fresh owner through dsv41_loadfast.try_layer and compares
sha256 of every tensor with the normal path's bytes.
After each layer the checkpoint file of the layer two behind is dropped from the page cache (posix_fadvise), so
the build never holds more than a few layers of the checkpoint in RAM.
"""
import argparse
import hashlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--tp", type=int, default=3)
ap.add_argument("--layers", default="all")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--verify", action="store_true")
ap.add_argument("--report", default=None)
a = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(a.threads)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lfcpu  # noqa: E402
from vllm_exl3 import dsv41_loadfast as LF  # noqa: E402

wm = lfcpu.weight_map()
all_layers = sorted({int(k.split(".")[1]) for k in wm if ".ffn.experts." in k and k.endswith(".w1.trellis")})
if a.layers == "all":
    layers = all_layers
elif "-" in a.layers:
    lo, hi = map(int, a.layers.split("-"))
    layers = list(range(lo, hi + 1))
else:
    layers = [int(x) for x in a.layers.split(",")]


def sha(t):
    return hashlib.sha256(memoryview(LF._bytes_view(t.detach().contiguous()).numpy())).hexdigest()


def drop(L):
    for fn in lfcpu.layer_files(wm, L):
        try:
            fd = os.open(os.path.join(lfcpu.model_dir(), fn), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass


rep = {"rank": a.rank, "tp": a.tp, "code": LF.code_hash(), "root": LF.cache_root(), "layers": {}}
t_all = time.monotonic()
for i, L in enumerate(layers):
    t0 = time.monotonic()
    o, split = lfcpu.make_owner(L, a.rank, a.tp)
    key = LF.layer_key(o, o._exl3_trellis_shapes_pending)
    binp, manp = LF.layer_paths(key)
    try:
        man = json.load(open(manp))
        if man.get("key") == key and os.path.getsize(binp) == man["file_bytes"]:
            rep["layers"][L] = {"status": "up to date", "file": binp}
            print(f"rank {a.rank} layer {L}: up to date", flush=True)
            continue
    except (OSError, ValueError):
        pass
    n = lfcpu.normal_load(o, L, wm)
    t1 = time.monotonic()
    man = LF.write_layer(o, key, {"alloc_count_before": o._exl3_trellis_alloc_count_before,
                                  "temp_peak_bytes": o._exl3_trellis_temp_peak_bytes})
    t2 = time.monotonic()
    rec = {"status": "built", "tensors_in": n, "file": binp, "file_bytes": man["file_bytes"], "split": split,
           "load_s": round(t1 - t0, 2), "write_s": round(t2 - t1, 2)}
    if a.verify:
        ref = {nme: sha(t) for nme, t in LF.layer_blobs(o)}
        del o
        o2, _ = lfcpu.make_owner(L, a.rank, a.tp)
        ok = LF.try_layer(o2)
        LF.wait_all()
        got = {nme: sha(t) for nme, t in LF.layer_blobs(o2)} if ok else {}
        rec["verify"] = "byte-exact" if ok and got == ref else f"FAILED (served={ok})"
        del o2
    rep["layers"][L] = rec
    print(f"rank {a.rank} layer {L}: {json.dumps(rec)}", flush=True)
    if i >= 2:
        drop(layers[i - 2])
for L in layers[-2:]:
    drop(L)
rep["wall_s"] = round(time.monotonic() - t_all, 1)
bad = [L for L, r in rep["layers"].items() if "FAILED" in str(r.get("verify", ""))]
rep["result"] = "FAIL" if bad else "OK"
print(f"BUILD {rep['result']} rank {a.rank}: {len(layers)} layers in {rep['wall_s']} s -> {LF.cache_root()}", flush=True)
if a.report:
    json.dump(rep, open(a.report, "w"), indent=1)
sys.exit(1 if bad else 0)
