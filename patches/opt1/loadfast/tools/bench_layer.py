#!/usr/bin/env python3
"""bench_layer.py --rank R --layers 0,1,2 --out DIR [--threads N] [--build] [--cacheload] [--phase NAME]

CPU-only, inside the image (CUDA_VISIBLE_DEVICES=''). For each layer, rank R of TP3:
  normal     the image's own Exl3MoEMethod._load_exl3 fed the real checkpoint tensors in the iterator's order, into
             CPU arenas built by the image's prepare_trellis_arena_plan (the GPU path differs only in the H2D copy).
             Timed per step; sha256 + ws16 of every final tensor recorded.
  --build    write the layer's cache file + manifest (dsv41_loadfast.write_layer), as tools/build_cache.py does.
  --cacheload fresh owner, dsv41_loadfast.try_layer (manifest check, O_DIRECT reads), sha256 compared with normal.
Writes DIR/<phase>-r<R>.json.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
import types
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--tp", type=int, default=3)
ap.add_argument("--layers", default="0,1,2")
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--build", action="store_true")
ap.add_argument("--cacheload", action="store_true")
ap.add_argument("--skip-normal", action="store_true")
ap.add_argument("--phase", default="run")
a = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(a.threads)
from safetensors import safe_open  # noqa: E402
from torch.nn import Parameter  # noqa: E402

import vllm_exl3  # noqa: E402
import vllm_exl3.exl3 as X  # noqa: E402

vllm_exl3.register()  # the compat patches the engine installs (prescan TP shapes, TP geometry, ...)

sys.path.insert(0, "/loadfast")
try:
    from vllm_exl3 import dsv41_loadfast as LF  # installed in the image (r6)
except ImportError:
    import importlib.util
    spec = importlib.util.spec_from_file_location("vllm_exl3.dsv41_loadfast", "/loadfast/dsv41_loadfast.py")
    LF = importlib.util.module_from_spec(spec)
    sys.modules["vllm_exl3.dsv41_loadfast"] = LF
    spec.loader.exec_module(LF)

MD = os.environ["VLLM_EXL3_MODEL_DIR"]
WM = json.load(open(os.path.join(MD, "model.safetensors.index.json")))["weight_map"]
E, H, I_FULL = 384, 5120, 2304

# ---- timers around the image's helpers (behaviour unchanged, only timed)
T = defaultdict(float)
C = defaultdict(int)


def timed(name, fn):
    def w(*args, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kw)
        finally:
            T[name] += time.perf_counter() - t0
            C[name] += 1
    return w


X._find_containing_vma = timed("find_vma(/proc/self/maps)", X._find_containing_vma)
X._p1_prefault = timed("p1_prefault(madvise populate)", X._p1_prefault)
X.shard_exl3_col = timed("shard_col(narrow+contiguous)", X.shard_exl3_col)
X.shard_exl3_row = timed("shard_row(narrow+contiguous)", X.shard_exl3_row)
_orig_alloc = X._alloc_trellis_arena


def _alloc_prefaulted(layer, shape, dev):
    t = _orig_alloc(layer, shape, dev)
    t.zero_()  # CPU stand-in for device memory: fault the pages in now, outside the per-tensor timings
    return t


X._alloc_trellis_arena = timed("arena_alloc(excluded)", _alloc_prefaulted)
_orig_fill = X._direct_fill_trellis_slot


def make_owner(L):
    o = types.SimpleNamespace()
    o.layer_name = f"model.layers.{L}.ffn.experts"
    o.prefix = o.layer_name
    o.tp_rank, o.tp_size = a.rank, a.tp
    o.use_ep = False
    o.expert_map = None
    o._exl3_mixed_store = None
    o._map_global_expert_id_to_local_expert_id = lambda e: e
    o._exl3_tp_rotation = X.moe_tp_rotation(o, a.tp)
    chunk = (a.rank + o._exl3_tp_rotation) % a.tp
    off, loc = X.aligned_tp_split(I_FULL, chunk, a.tp, X._moe_tp_align())
    f16, i32 = torch.float16, torch.int32
    o.w13_suh = Parameter(torch.empty(E, 2, H, dtype=f16), requires_grad=False)
    o.w13_svh = Parameter(torch.empty(E, 2, loc, dtype=f16), requires_grad=False)
    o.w13_mcg = Parameter(torch.zeros(E, 2, 1, dtype=i32), requires_grad=False)
    o.w13_mul1 = Parameter(torch.zeros(E, 2, 1, dtype=i32), requires_grad=False)
    o.w2_suh = Parameter(torch.empty(E, loc, dtype=f16), requires_grad=False)
    o.w2_svh = Parameter(torch.empty(E, H, dtype=f16), requires_grad=False)
    o.w2_mcg = Parameter(torch.zeros(E, 1, dtype=i32), requires_grad=False)
    o.w2_mul1 = Parameter(torch.zeros(E, 1, dtype=i32), requires_grad=False)
    o.w13_trellis = Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)
    mk = lambda: torch.nn.ParameterList([Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)
                                         for _ in range(E)])
    o.gate_trellis, o.up_trellis, o.down_trellis = mk(), mk(), mk()
    o._exl3_in_tiles, o._exl3_out_tiles = H // 16, loc // 16
    o._exl3_intermediate_local = loc
    o.starting_expert_offset = 0
    o._exl3_trellis_shapes_pending = X._try_prescan_trellis_shapes(o, E)
    for p in LF.PARAMS + ("w13_trellis",):
        getattr(o, p)._exl3_owner = o
    for pl in (o.gate_trellis, o.up_trellis, o.down_trellis):
        for p in pl:
            p._exl3_owner = o
    return o, (off, loc, chunk)


MAP = {"w1": ("w1", "w13"), "w3": ("w3", "w13"), "w2": ("w2", "w2")}


def routed_names(L):
    f = WM[f"layers.{L}.ffn.experts.0.w1.trellis"]
    return os.path.join(MD, f)


def sha(t):
    return hashlib.sha256(LF._bytes_view(t.detach().contiguous()).numpy().tobytes()).hexdigest()


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


meth = types.SimpleNamespace()
res = {"rank": a.rank, "threads": a.threads, "layers": {}, "maps_lines": None}
for L in [int(x) for x in a.layers.split(",")]:
    path = routed_names(L)
    rec = res["layers"].setdefault(str(L), {})
    owner = None
    if not a.skip_normal:
        T.clear(); C.clear()
        owner, split = make_owner(L)
        rec["split"] = split
        rec["prescan_shape_gate0"] = list(owner._exl3_trellis_shapes_pending["gate"][0])
        w0, c0 = time.perf_counter(), cpu()
        cat = defaultdict(float)
        ncat = defaultdict(int)
        with safe_open(path, framework="pt") as f:
            t_get = 0.0
            for name in f.keys():
                parts = name.split(".")
                if len(parts) != 7 or parts[2] != "ffn" or parts[3] != "experts":
                    continue
                eid, wn, suf = int(parts[4]), parts[5], parts[6]
                t0 = time.perf_counter()
                tens = f.get_tensor(name)
                t1 = time.perf_counter()
                t_get += t1 - t0
                shard, pfx = MAP[wn]
                if suf == "trellis":
                    param = {"w1": owner.gate_trellis, "w3": owner.up_trellis, "w2": owner.down_trellis}[wn][eid]
                else:
                    param = getattr(owner, f"{pfx}_{suf}")
                X.Exl3MoEMethod._load_exl3(meth, param, tens, f"experts.{pfx}_{suf}", shard_id=shard, expert_id=eid,
                                           return_success=True)
                k = f"{wn}.{suf}" if suf == "trellis" else ("scales" if suf in ("suh", "svh") else "markers")
                cat[k] += time.perf_counter() - t1
                ncat[k] += 1
        wall, cpus = time.perf_counter() - w0, cpu() - c0
        rec["normal"] = {"wall_s": round(wall, 3), "cpu_s": round(cpus, 3), "get_tensor_s": round(t_get, 3),
                         "by_kind_s": {k: round(v, 3) for k, v in cat.items()}, "calls": dict(ncat),
                         "helpers_s": {k: round(v, 3) for k, v in T.items()}, "helper_calls": dict(C),
                         "alloc_count_before": owner._exl3_trellis_alloc_count_before,
                         "temp_peak_bytes": owner._exl3_trellis_temp_peak_bytes,
                         "final_bytes": owner._exl3_trellis_arena_stats.get("final_bytes")}
        rec["sha256"] = {n: sha(t) for n, t in LF.layer_blobs(owner)}
        if res["maps_lines"] is None:
            res["maps_lines"] = sum(1 for _ in open("/proc/self/maps"))
        if a.build:
            t0 = time.perf_counter()
            key = LF.layer_key(owner, {p: {e: tuple(s) for e, s in v} for p, v in
                                       LF._plan_shapes_from_owner(owner).items()})
            man = LF.write_layer(owner, key, {"alloc_count_before": owner._exl3_trellis_alloc_count_before,
                                              "temp_peak_bytes": owner._exl3_trellis_temp_peak_bytes})
            rec["build"] = {"wall_s": round(time.perf_counter() - t0, 3), "file_bytes": man["file_bytes"],
                            "path": LF.layer_paths(key)[0]}
            same = all(b["sha256"] == rec["sha256"][b["name"]] for b in man["blobs"])
            rec["build"]["file_equals_normal"] = same
        del owner
    if a.cacheload:
        o2, _ = make_owner(L)
        w0, c0 = time.perf_counter(), cpu()
        ok = LF.try_layer(o2)
        LF.wait_all()
        wall, cpus = time.perf_counter() - w0, cpu() - c0
        rec["cacheload"] = {"served_from_cache": ok, "wall_s": round(wall, 3), "cpu_s": round(cpus, 3),
                            "bytes": LF._STATS["bytes"]}
        if ok:
            s2 = {n: sha(t) for n, t in LF.layer_blobs(o2)}
            man = o2._dsv41_lf_manifest
            if "sha256" in rec:
                rec["cacheload"]["byte_exact_vs_normal"] = s2 == rec["sha256"]
            rec["cacheload"]["sha256_vs_manifest"] = s2 == {b["name"]: b["sha256"] for b in man["blobs"]}
            rec["cacheload"]["tensors_compared"] = len(s2)
            rec["cacheload"]["ws16_vs_manifest"] = all(LF.ws16(t) == {b["name"]: b["ws16"] for b in man["blobs"]}[n]
                                                       for n, t in LF.layer_blobs(o2))
        del o2
    print(json.dumps({L: {k: v for k, v in rec.items() if k != "sha256"}}), flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, f"{a.phase}-r{a.rank}.json"), "w"), indent=1)
