#!/usr/bin/env python3
"""fetch_mxfp4_layer_hf.py - Pull a single DeepSeek-V4.1-Flash MXFP4 expert layer directly from HF via HTTP ranges.

Writes a single safetensors file containing all 384 routed experts for layer L
(either w1+w3+w2 ~6.72 GiB, or w1+w3 only ~4.48 GiB with --gate-up-only).
Uses 12-thread HTTP range requests directly from deepseek-ai/DeepSeek-V4.1-Flash-1017.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import struct
import time
import urllib.request
from pathlib import Path

REV_DEFAULT = "1bae0e1088993b9b82de08f59de5be5a34e42170"
REPO_DEFAULT = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def _get(url: str, rng: str | None = None, tries: int = 8) -> bytes:
    for a in range(tries):
        try:
            hdrs = {"Range": f"bytes={rng}"} if rng else {}
            tok = os.environ.get("HF_TOKEN")
            if tok:
                hdrs["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, headers=hdrs)
            data = urllib.request.urlopen(req, timeout=120).read()
            if rng:
                lo, hi = (int(x) for x in rng.split("-"))
                if len(data) != hi - lo + 1:
                    raise IOError(f"short read {len(data)} != {hi - lo + 1}")
            return data
        except Exception as e:
            if a == tries - 1:
                raise
            print(f"retry {a + 1} {url.rsplit('/', 1)[-1]} {rng}: {e}", flush=True)
            time.sleep(3 * (a + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-up-only", action="store_true", help="fetch ONLY w1/w3 tensors (~4.48 GiB instead of 6.72 GiB)")
    ap.add_argument("--cache-dir", default="/content/hf-index-cache")
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--rev", default=REV_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    A = ap.parse_args()

    out_path = Path(A.out)
    done_flag = Path(str(out_path) + ".done")
    if out_path.is_file() and done_flag.is_file():
        print(f"skip {out_path} (already complete)", flush=True)
        return

    t0 = time.time()
    base_url = f"https://huggingface.co/{A.repo}/resolve/{A.rev}/"
    cache_dir = Path(A.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_cache = cache_dir / f"index-{A.rev[:12]}.json"
    if idx_cache.is_file():
        src_idx = json.loads(idx_cache.read_text())["weight_map"]
    else:
        raw_idx = _get(base_url + "model.safetensors.index.json")
        idx_cache.write_bytes(raw_idx)
        src_idx = json.loads(raw_idx)["weight_map"]

    projs = ("w1", "w3") if A.gate_up_only else ("w1", "w3", "w2")
    pat = re.compile(rf"^layers\.{A.layer}\.ffn\.experts\.(\d+)\.({'|'.join(projs)})\.(weight|scale)$")
    shards_needed: dict[str, list[str]] = {}
    for k, sh in src_idx.items():
        if pat.match(k):
            shards_needed.setdefault(sh, []).append(k)
    expected = 384 * len(projs) * 2
    found = sum(len(v) for v in shards_needed.values())
    assert found == expected, f"L{A.layer}: expected {expected} tensors, found {found}"

    # Read safetensors headers of needed source shards (cached!)
    tasks: list[tuple[str, int, int, int, list[tuple[str, dict]]]] = []
    for sh in sorted(shards_needed):
        want_set = set(shards_needed[sh])
        hdr_cache = cache_dir / f"hdr-{A.rev[:12]}-{sh}.json"
        if hdr_cache.is_file():
            info = json.loads(hdr_cache.read_text())
            base_off, hdr = info["base"], info["hdr"]
        else:
            n = struct.unpack("<Q", _get(base_url + sh, "0-7"))[0]
            hdr = json.loads(_get(base_url + sh, f"8-{7 + n}"))
            base_off = 8 + n
            hdr_cache.write_text(json.dumps({"base": base_off, "hdr": hdr}))
        keep = sorted(((k, hdr[k]) for k in want_set), key=lambda kv: kv[1]["data_offsets"][0])
        # Coalesce contiguous tensors into <= 128 MiB range chunks
        ranges: list[list] = []
        for k, v in keep:
            lo, hi = v["data_offsets"]
            if ranges and ranges[-1][1] == lo and (hi - ranges[-1][0]) <= (128 << 20):
                ranges[-1][1] = hi
                ranges[-1][2].append((k, v))
            else:
                ranges.append([lo, hi, [(k, v)]])
        for lo, hi, items in ranges:
            tasks.append((sh, base_off, lo, hi, items))

    total_bytes = sum(hi - lo for _, _, lo, hi, _ in tasks)
    print(
        f"[L{A.layer:02d}] fetching {found} tensors ({total_bytes / 2**30:.2f} GiB across {len(tasks)} HTTP ranges from {len(shards_needed)} shards)...",
        flush=True,
    )

    # Compute exact output layout first so we can stream directly to disk with bounded RAM
    new_hdr: dict = {}
    off = 0
    task_out_offs: list[int] = []
    for _sh, _base, lo, hi, items in tasks:
        task_out_offs.append(off)
        for k, v in items:
            a, b = v["data_offsets"]
            sz = b - a
            new_hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off + (a - lo), off + (b - lo)]}
        off += hi - lo

    hj = json.dumps(new_hdr, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    data_start = 8 + len(hj)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_path) + ".part")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(hj)) + hj)
        fh.truncate(data_start + off)

    def _fetch_one(idx: int) -> int:
        sh, base_off, lo, hi, _ = tasks[idx]
        blob = _get(base_url + sh, f"{base_off + lo}-{base_off + hi - 1}")
        with open(tmp, "r+b") as wf:
            wf.seek(data_start + task_out_offs[idx])
            wf.write(blob)
        return len(blob)

    done_b = 0
    with cf.ThreadPoolExecutor(max_workers=A.workers) as ex:
        for nb in ex.map(_fetch_one, range(len(tasks))):
            done_b += nb

    os.replace(tmp, out_path)
    done_flag.write_text(f"{done_b}\n")
    dt = time.time() - t0
    print(f"[L{A.layer:02d}] READY {out_path} ({done_b / 2**30:.2f} GiB in {dt:.1f}s, {done_b / max(dt, 1e-3) / 1e6:.0f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
