"""dsv41_loadfast: per-rank pre-packed cache of the EXL3 routed-expert payload (gnmac-v41/loadfast).

Installed as ``vllm_exl3.dsv41_loadfast``. Switched by ``DSV41_LOADFAST`` (default off):

  DSV41_LOADFAST=0 / unset  the image behaves exactly like tp3-r5 (the hook returns before doing anything)
  DSV41_LOADFAST=1          serve each layer's routed experts from the cache when its manifest matches; any
                            mismatch, missing file or read error -> one log line, the normal loader for that layer
  DSV41_LOADFAST_DIR        cache root (default /root/.cache/dsv41-loadfast; ``cache/root-cache`` on the host)
  DSV41_LOADFAST_CHECKSUM=1 after each layer's routed experts land on the card (cache OR normal path), log a
                            position-weighted checksum of every tensor and compare it with the manifest

What one layer file holds (``<dir>/<key>/L{layer:02d}.r{rank}.bin`` + ``.json``): every tensor that
``Exl3MoEMethod._load_exl3`` writes for that layer on that rank, exactly as it lands on the card: the trellis
arenas built by ``prepare_trellis_arena_plan`` (gate / up / down, one per shape, expert order of the plan), then
w13_suh, w13_svh, w13_mcg, w13_mul1, w2_suh, w2_svh, w2_mcg, w2_mul1. Each blob starts on a 4 KiB boundary
so the engine reads it with O_DIRECT straight into pinned memory (no page cache, no CPU copy) and copies it to
the card asynchronously.

The cache is produced by ``tools/build_cache.py``: an offline, CPU-only run of the image's own ``_load_exl3``
(same sharding, same arena plan) on CPU arenas. A CPU arena receives exactly the bytes the card arena receives
(both are a plain int16/fp16/int32 copy of the sharded checkpoint view).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import struct
import time
from typing import Any

FORMAT = "dsv41-loadfast-1"
ALIGN = 4096
CHUNK = 64 << 20
PARAMS = ("w13_suh", "w13_svh", "w13_mcg", "w13_mul1", "w2_suh", "w2_svh", "w2_mcg", "w2_mul1")
PROJS = ("gate", "up", "down")
BYTE_ENV = ("VLLM_EXL3_MOE_TP_ALIGN", "VLLM_EXL3_MOE_TP_ROTATE", "VLLM_EXL3_TRELLIS_ARENA",
            "VLLM_EXL3_ARENA_PRESCAN", "VLLM_EXL3_REQUIRE_UVA_EXPERTS")

logger = logging.getLogger("vllm_exl3.dsv41_loadfast")
_STATS = {"layers_cache": 0, "layers_normal": 0, "bytes": 0, "secs": 0.0}
_HDR_CACHE: dict[str, dict] = {}
_CODE_HASH: list[str] = []
_BUFS: list[Any] = []


def enabled() -> bool:
    return os.environ.get("DSV41_LOADFAST", "0") == "1"


def checksum_enabled() -> bool:
    return os.environ.get("DSV41_LOADFAST_CHECKSUM", "0") == "1"


def cache_root() -> str:
    return os.environ.get("DSV41_LOADFAST_DIR", "/root/.cache/dsv41-loadfast")


def _log(msg: str, *args) -> None:
    try:
        from vllm.logger import init_logger
        init_logger("vllm_exl3.dsv41_loadfast").info(msg, *args)
    except Exception:
        logger.warning(msg, *args)


# ----------------------------------------------------------------------------------------------- key
def code_hash() -> str:
    """sha256 over every .py of the installed vllm_exl3 package except this module: the loader, the sharding and
    the compat patches register() installs (prescan TP shapes, TP geometry) all live there."""
    if not _CODE_HASH:
        import vllm_exl3
        pkg = os.path.dirname(os.path.abspath(vllm_exl3.__file__))
        h = hashlib.sha256(FORMAT.encode())
        for fn in sorted(os.listdir(pkg)):
            if fn.endswith(".py") and fn != "dsv41_loadfast.py":
                with open(os.path.join(pkg, fn), "rb") as f:
                    h.update(fn.encode() + b"\0" + hashlib.sha256(f.read()).digest())
        _CODE_HASH.append(h.hexdigest()[:16])
    return _CODE_HASH[0]


def layer_id(owner: Any) -> int | None:
    name = str(getattr(owner, "layer_name", None) or getattr(owner, "prefix", None) or "")
    m = re.search(r"layers\.(\d+)", name)
    return int(m.group(1)) if m else None


def _header_sha(path: str) -> dict:
    rp = os.path.realpath(path)
    st = os.stat(rp)
    k = f"{rp}:{st.st_size}:{st.st_mtime_ns}"
    if k not in _HDR_CACHE:
        with open(rp, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            _HDR_CACHE[k] = {"file": os.path.basename(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                             "header_sha256": hashlib.sha256(f.read(n)).hexdigest()}
    return _HDR_CACHE[k]


def _model_dir() -> str | None:
    return os.environ.get("VLLM_ENGRAM_MODEL_DIR") or os.environ.get("VLLM_EXL3_MODEL_DIR")


def _layer_sources(model_dir: str, lid: int) -> list[dict]:
    with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as fh:
        wm = json.load(fh)["weight_map"]
    pre = f"layers.{lid}.ffn.experts."
    files = sorted({v for k, v in wm.items() if k.startswith(pre)})
    return [_header_sha(os.path.join(model_dir, f)) for f in files]


def _tdesc(t: Any) -> list:
    return [str(t.dtype).replace("torch.", ""), [int(x) for x in t.shape]]


def layer_key(owner: Any, plan_shapes: dict) -> dict:
    """Everything the cached bytes depend on. Equal keys <=> equal bytes (given an unchanged checkpoint)."""
    from . import exl3 as m
    lid = layer_id(owner)
    rank, tp = m._resolve_tp_geometry(owner)
    rot = int(getattr(owner, "_exl3_tp_rotation", 0) or 0)
    chunk = (rank + rot) % tp if tp > 1 and rot else rank
    align = m._moe_tp_align()
    md = _model_dir()
    _STATS["rank"] = int(rank)
    return {
        "format": FORMAT, "code": code_hash(), "layer": lid, "rank": int(rank), "tp": int(tp), "rotation": rot,
        "chunk": int(chunk), "align": int(align),
        "env": {k: os.environ.get(k) for k in BYTE_ENV},
        "in_tiles": int(getattr(owner, "_exl3_in_tiles", 0)), "out_tiles": int(getattr(owner, "_exl3_out_tiles", 0)),
        "n_experts": len(owner.gate_trellis),
        "dest": {p: _tdesc(getattr(owner, p)) for p in PARAMS},
        "plan": {p: sorted([[int(e), [int(x) for x in s]] for e, s in (plan_shapes.get(p) or {}).items()])
                 for p in PROJS},
        "sources": _layer_sources(md, lid) if md else None,
        "uva": bool(getattr(getattr(owner, "w13_trellis", None), "_vllm_is_uva_offloaded", False)),
        "mixed_store": getattr(owner, "_exl3_mixed_store", None) is not None,
    }


def layer_paths(key: dict) -> tuple[str, str]:
    kh = hashlib.sha256(json.dumps({k: v for k, v in key.items() if k not in ("layer", "rank", "plan", "sources",
                                                                                 "rotation", "chunk")},
                                   sort_keys=True).encode()).hexdigest()[:12]
    d = os.path.join(cache_root(), f"tp{key['tp']}-{key['code']}-{kh}")
    stem = os.path.join(d, f"L{key['layer']:02d}.r{key['rank']}")
    return stem + ".bin", stem + ".json"


# ------------------------------------------------------------------------------------------- blobs
def layer_blobs(owner: Any) -> list[tuple[str, Any]]:
    """(name, tensor) in file order: arenas of the plan (proj, shape order of the plan), then PARAMS."""
    plan = owner._exl3_trellis_arena_plan
    out = []
    for p in PROJS:
        for shape, meta in plan[p].items():
            out.append((f"{p}:{'x'.join(str(int(x)) for x in shape)}", meta["arena"]))
    for p in PARAMS:
        out.append((p, getattr(owner, p).data))
    return out


def _bytes_view(t: Any):
    import torch
    if not t.is_contiguous():
        raise RuntimeError("loadfast: destination tensor is not contiguous")
    return t.view(-1).view(torch.uint8) if t.dtype != torch.uint8 else t.view(-1)


def ws16(t: Any) -> str:
    """Exact position-weighted checksum of the tensor's bytes read as int16 x_i:
    (sum x_i, sum x_i * (i mod 251 + 1)) mod 2^64. Integer-only (column sums of [rows, 251] blocks in int32, then
    int64), so CPU and CUDA give the same value bit for bit; a moved, swapped or changed value changes it."""
    import torch
    b = _bytes_view(t.detach())
    if b.numel() % 2:
        b = torch.cat([b, b.new_zeros(1)])
    x = b.view(torch.int16)
    R = 251
    step = R * 32768  # 32768 rows x |x| <= 32768 -> every int32 column sum < 2^31
    w = torch.arange(1, R + 1, dtype=torch.int64, device=x.device)
    n = x.numel()
    full = n - n % R
    s1 = s2 = 0
    for i0 in range(0, full, step):
        c = x[i0:min(i0 + step, full)].view(-1, R).sum(dim=0, dtype=torch.int32).to(torch.int64)
        s1 += int(c.sum())
        s2 += int((c * w).sum())
    if full < n:
        tail = x[full:].to(torch.int64)
        s1 += int(tail.sum())
        s2 += int((tail * w[:tail.numel()]).sum())
    return f"{s1 & 0xFFFFFFFFFFFFFFFF:016x}{s2 & 0xFFFFFFFFFFFFFFFF:016x}"


def write_layer(owner: Any, key: dict, stats: dict) -> dict:
    """Builder side: write the layer's final tensors (CPU) + manifest. Returns the manifest."""
    import torch
    binp, manp = layer_paths(key)
    os.makedirs(os.path.dirname(binp), exist_ok=True)
    blobs, off = [], 0
    tmp = binp + ".tmp"
    with open(tmp, "wb") as f:
        for name, t in layer_blobs(owner):
            t = t.detach().cpu().contiguous()
            mv = memoryview(_bytes_view(t).numpy())  # zero-copy view of the tensor's bytes
            nb = mv.nbytes
            pad = (-nb) % ALIGN
            f.write(mv)
            f.write(b"\0" * pad)
            blobs.append({"name": name, "dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape),
                          "offset": off, "nbytes": nb, "ws16": ws16(t), "sha256": hashlib.sha256(mv).hexdigest()})
            off += nb + pad
        f.flush()
        os.fsync(f.fileno())
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)  # do not leave 1.6 GiB in page cache
        except Exception:
            pass
    os.replace(tmp, binp)
    man = {"format": FORMAT, "key": key, "file_bytes": off, "blobs": blobs, "stats": stats,
           "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(manp + ".tmp", "w") as f:
        json.dump(man, f)
    os.replace(manp + ".tmp", manp)
    return man


# ------------------------------------------------------------------------------------------- engine
def _ensure_plan(owner: Any) -> None:
    """Same as the first trellis call of the normal path: materialize the deferred prescan plan."""
    from . import exl3 as m
    pending = getattr(owner, "_exl3_trellis_shapes_pending", None)
    if pending is not None and getattr(owner, "_exl3_trellis_arena_plan", None) is None:
        m.prepare_trellis_arena_plan(owner, pending)
        owner._exl3_trellis_shapes_pending = None
        m.logger.info("EXL3 trellis arenas allocated on %s: arenas=%s final_bytes=%s", owner.w13_suh.device,
                      owner._exl3_trellis_arena_stats.get("allocations_after"),
                      owner._exl3_trellis_arena_stats.get("final_bytes"))


def _pinned(n: int, device_is_cuda: bool):
    import torch
    while len(_BUFS) < 2:
        raw = torch.empty(n + ALIGN, dtype=torch.uint8, pin_memory=device_is_cuda)
        a = (-raw.data_ptr()) % ALIGN
        ev = torch.cuda.Event() if device_is_cuda else None
        _BUFS.append((raw, raw[a:a + n], ev))
    return _BUFS


def _read_into(fd: int, buf: Any, n: int, off: int) -> None:
    import ctypes
    want = n + ((-n) % ALIGN)
    mv = memoryview((ctypes.c_char * want).from_address(buf.data_ptr())).cast("B")
    got = 0
    while got < want:
        r = os.preadv(fd, [mv[got:]], off + got)
        if r <= 0:
            break
        got += r
    if got < n:
        raise IOError(f"short read {got} < {n} at {off}")


def fill_layer(owner: Any, man: dict, binp: str) -> int:
    """Read every blob into its destination. Two pinned 64 MiB buffers, O_DIRECT reads, async H2D."""
    import torch
    dests = dict(layer_blobs(owner))
    if [b["name"] for b in man["blobs"]] != list(dests):
        raise RuntimeError("blob list differs from the arena plan")
    cuda = owner.w13_suh.device.type == "cuda"
    bufs = _pinned(CHUNK, cuda)
    try:
        fd = os.open(binp, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        direct = True
    except OSError:
        fd = os.open(binp, os.O_RDONLY)
        direct = False
    total, i = 0, 0
    try:
        for b in man["blobs"]:
            dst = _bytes_view(dests[b["name"]])
            if dst.numel() != b["nbytes"] or str(dests[b["name"]].dtype).replace("torch.", "") != b["dtype"]:
                raise RuntimeError(f"{b['name']}: destination {dst.numel()} B != cache {b['nbytes']} B")
            for o in range(0, b["nbytes"], CHUNK):
                n = min(CHUNK, b["nbytes"] - o)
                raw, buf, ev = bufs[i]
                if ev is not None:
                    ev.synchronize()  # previous H2D from this buffer retired
                try:
                    _read_into(fd, buf, n, b["offset"] + o)
                except OSError:
                    if not direct:
                        raise
                    os.close(fd)
                    fd, direct = os.open(binp, os.O_RDONLY), False
                    _read_into(fd, buf, n, b["offset"] + o)
                dst[o:o + n].copy_(buf[:n], non_blocking=cuda)
                if ev is not None:
                    ev.record()
                i ^= 1
                total += n
        for _, _, ev in bufs:
            if ev is not None:
                ev.synchronize()
        if not direct:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
    finally:
        os.close(fd)
    return total


class _Job:
    def __init__(self, owner, man, binp):
        import threading
        self.owner, self.man, self.binp = owner, man, binp
        self.done = threading.Event()
        self.error = None
        self.secs = 0.0
        self.nbytes = 0


_JOBS: list[_Job] = []
_QUEUE: list[Any] = []
_MISSES: list[str] = []


def _reader_main(q, device) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.set_device(device)
    while True:
        job = q.get()
        if job is None:
            return
        t0 = time.monotonic()
        try:
            job.nbytes = fill_layer(job.owner, job.man, job.binp)
        except BaseException as e:  # noqa: BLE001 -- reported and repaired in wait_all()
            job.error = e
        job.secs = time.monotonic() - t0
        job.done.set()


def _submit(job: _Job) -> None:
    """CUDA: a background reader thread (O_DIRECT reads release the GIL) fills layers in order while the main
    thread walks the rest of the checkpoint. CPU (tests): synchronous."""
    dev = job.owner.w13_suh.device
    _JOBS.append(job)
    if dev.type != "cuda" or os.environ.get("DSV41_LOADFAST_SYNC", "0") == "1":
        _pinned(CHUNK, dev.type == "cuda")
        t0 = time.monotonic()
        try:
            job.nbytes = fill_layer(job.owner, job.man, job.binp)
        except BaseException as e:  # noqa: BLE001
            job.error = e
        job.secs = time.monotonic() - t0
        job.done.set()
        return
    if not _QUEUE:
        import queue
        import threading
        _pinned(CHUNK, True)  # allocate the pinned buffers on this (the worker's) device context
        q = queue.Queue()
        threading.Thread(target=_reader_main, args=(q, dev), name="dsv41-loadfast", daemon=True).start()
        _QUEUE.append(q)
    _QUEUE[0].put(job)


def _miss(lid, why: str) -> None:
    _STATS["layers_normal"] += 1
    _MISSES.append(f"L{lid}: {why}")
    if len(_MISSES) == 1:
        _log("dsv41 loadfast: layer %s: normal load (%s); later misses are counted in the summary", lid, why)


def try_layer(owner: Any) -> bool:
    """Engine hook, first routed-expert tensor of a layer (main thread). True: the layer is (being) filled from
    the cache and the caller ignores every checkpoint tensor of this layer. False: normal load for the layer."""
    st = getattr(owner, "_dsv41_lf", None)
    if st is not None:
        return st == "cache"
    owner._dsv41_lf = "normal"
    lid = layer_id(owner)
    try:
        if getattr(owner, "_exl3_mixed_store", None) is not None:
            raise LookupError("tensor-mixed-K store layer, not cached")
        if getattr(getattr(owner, "w13_trellis", None), "_vllm_is_uva_offloaded", False):
            raise LookupError("UVA expert placement, not cached")
        pending = getattr(owner, "_exl3_trellis_shapes_pending", None)
        if pending is None:
            raise LookupError("no prescan plan")
        key = layer_key(owner, pending)
        binp, manp = layer_paths(key)
        if not os.path.exists(manp) or not os.path.exists(binp):
            raise LookupError(f"no cache file {os.path.relpath(binp, cache_root())}")
        with open(manp, encoding="utf-8") as f:
            man = json.load(f)
        if man.get("key") != key:
            raise LookupError("manifest differs in " + ",".join(sorted(k for k in key
                                                                       if man.get("key", {}).get(k) != key[k])))
        if os.path.getsize(binp) != man["file_bytes"]:
            raise LookupError("cache file size differs from its manifest")
        _ensure_plan(owner)
        if [b["name"] for b in man["blobs"]] != [n for n, _ in layer_blobs(owner)]:
            raise LookupError("blob list differs from the arena plan")
    except Exception as e:  # noqa: BLE001 -- any doubt: normal load
        _miss(lid, str(e))
        return False
    st = man.get("stats") or {}
    owner._exl3_trellis_alloc_count_before = int(st.get("alloc_count_before", 0))
    owner._exl3_trellis_temp_peak_bytes = int(st.get("temp_peak_bytes", 0))
    owner._dsv41_lf = "cache"
    owner._dsv41_lf_manifest = man
    _submit(_Job(owner, man, binp))
    return True


def _normal_reload(owner: Any) -> None:
    """A validated cache file failed to read: load this layer the normal way, from the checkpoint, through the
    layer's own weight loader (the hook is off for it now), exactly as the model's expert loop would."""
    from safetensors import safe_open
    owner._dsv41_lf = "normal"
    owner._dsv41_lf_manifest = None
    lid = layer_id(owner)
    md = _model_dir()
    with open(os.path.join(md, "model.safetensors.index.json"), encoding="utf-8") as fh:
        wm = json.load(fh)["weight_map"]
    pre = f"layers.{lid}.ffn.experts."
    for fn in sorted({v for k, v in wm.items() if k.startswith(pre)}):
        with safe_open(os.path.join(md, fn), framework="pt") as sf:
            for name in sf.keys():
                if not name.startswith(pre):
                    continue
                eid, wn, suf = name[len(pre):].split(".")
                pfx = "w2" if wn == "w2" else "w13"
                param = getattr(owner, f"{pfx}_{suf}")
                param.weight_loader(param=param, loaded_weight=sf.get_tensor(name), weight_name=f"experts.{pfx}_{suf}",
                                    shard_id=wn, expert_id=int(eid), return_success=True)


def wait_all() -> None:
    """Before the first EXL3 MoE post-processing: every queued layer must be on the card. A layer whose read
    failed is reloaded the normal way (one log line each)."""
    if not _JOBS and (not _MISSES or _STATS.get("reported")):
        return
    t0 = time.monotonic()
    for job in _JOBS:
        job.done.wait()
        if job.error is not None:
            lid = layer_id(job.owner)
            _log("dsv41 loadfast: layer %s: cache read failed (%r); reloading it from the checkpoint", lid, job.error)
            _STATS["layers_normal"] += 1
            _normal_reload(job.owner)
        else:
            _STATS["layers_cache"] += 1
            _STATS["bytes"] += job.nbytes
            _STATS["secs"] += job.secs
    waited = time.monotonic() - t0
    _JOBS.clear()
    _log("%s; waited %.1f s for the reader after the checkpoint walk%s", summary(), waited,
         f"; misses: {'; '.join(_MISSES[:3])}{' ...' if len(_MISSES) > 3 else ''}" if _MISSES else "")
    _STATS["reported"] = True
    rep = os.environ.get("DSV41_LOADFAST_REPORT")
    if rep:
        try:
            with open(f"{rep}.r{_STATS.get('rank', 'x')}.json", "w") as f:
                json.dump({"summary": summary(), "stats": _STATS, "misses": _MISSES, "waited_s": waited}, f, indent=1)
        except OSError:
            pass


def before_post_load(layer: Any) -> None:
    """Patched into Exl3MoEMethod.process_weights_after_loading (first statement)."""
    if not hasattr(layer, "gate_trellis"):
        return
    wait_all()
    checksum_layer(layer)


def checksum_layer(owner: Any) -> None:
    """DSV41_LOADFAST_CHECKSUM=1: log one line per layer: match / MISMATCH against the manifest (if any)."""
    if not checksum_enabled() or getattr(owner, "_exl3_trellis_arena_plan", None) is None:
        return
    lid = layer_id(owner)
    sums = {n: ws16(t) for n, t in layer_blobs(owner)}
    man = getattr(owner, "_dsv41_lf_manifest", None)
    if man is None:
        try:
            key = layer_key(owner, {p: {e: tuple(s) for e, s in v} for p, v in
                                    _plan_shapes_from_owner(owner).items()})
            with open(layer_paths(key)[1], encoding="utf-8") as f:
                man = json.load(f)
        except Exception:
            man = None
    agg = hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest()[:16]
    if man is None:
        _log("dsv41 loadfast checksum: layer %s via %s: %s (no manifest to compare)", lid,
             getattr(owner, "_dsv41_lf", "normal"), agg)
        return
    want = {b["name"]: b["ws16"] for b in man["blobs"]}
    bad = [n for n in sums if sums[n] != want.get(n)]
    _log("dsv41 loadfast checksum: layer %s via %s: %s %s", lid, getattr(owner, "_dsv41_lf", "normal"), agg,
         "match (all %d tensors)" % len(sums) if not bad else "MISMATCH in %s" % bad)


def _plan_shapes_from_owner(owner: Any) -> dict:
    out = {}
    for p, d in owner._exl3_trellis_eid_index.items():
        out[p] = sorted([[int(e), [int(x) for x in s]] for e, (s, _i) in d.items()])
    return out


def summary() -> str:
    return (f"dsv41 loadfast: {_STATS['layers_cache']} layers from cache ({_STATS['bytes'] / 2**30:.1f} GiB, "
            f"reader busy {_STATS['secs']:.1f} s), {_STATS['layers_normal']} layers loaded the normal way")
