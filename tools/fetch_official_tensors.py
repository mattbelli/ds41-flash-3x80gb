#!/usr/bin/env python3
"""Fetch only the official DeepSeek-V4.1-Flash-1017 tensors needed by the 3x80GB R1 hybrid pack:
  - all non-expert tensors (FP8 attention/MLA/indexer/shared experts/LM head, BF16 vision tower,
    MXFP4 DSpark MTP drafter): ~17.5 GiB
  - native MXFP4 routed experts for the 7 highest-sensitivity layers [9, 24, 25, 26, 28, 29, 35]: ~47.1 GiB
  - tokenizer, encoding/, chat_template.jinja, config.json, LICENSE

Total fetched here: ~64.6 GiB (out of ~510 GiB) using resumable HTTP range requests; the Engram
tables (shards 47-48) are downloaded separately by tools/download.sh.

Usage: fetch_official_tensors.py OUT_DIR [REVISION]
"""
import concurrent.futures as cf
import json
import os
import re
import struct
import sys
import time
import urllib.request

MXFP4_LAYERS = {9, 24, 25, 26, 28, 29, 35}
REV = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("OFFICIAL_REV", "1bae0e1088993b9b82de08f59de5be5a34e42170")
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/{REV}/"
API_TREE = f"https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/{REV}?recursive=true"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def get(url: str, rng: str | None = None, tries: int = 8) -> bytes:
    for a in range(tries):
        try:
            hdrs = {"Range": f"bytes={rng}"} if rng else {}
            if os.environ.get("HF_TOKEN"):
                hdrs["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
            req = urllib.request.Request(url, headers=hdrs)
            data = urllib.request.urlopen(req, timeout=90).read()
            if rng:
                lo, hi = (int(x) for x in rng.split("-"))
                if len(data) != hi - lo + 1:
                    raise IOError(f"short read {len(data)} != {hi - lo + 1}")
            return data
        except Exception as e:
            if a == tries - 1:
                raise
            print(f"retry {a + 1} {url.rsplit('/', 1)[-1]} {rng}: {e}", flush=True)
            time.sleep(5 * (a + 1))
    raise RuntimeError("unreachable")


def wanted(name: str) -> bool:
    if ".engram.embed." in name:
        return False
    m = re.match(r"^layers\.(\d+)\.ffn\.experts\.", name)
    return m is None or int(m.group(1)) in MXFP4_LAYERS


# 1. Fetch tokenizer, chat template, encoding/, LICENSE, config & index
tree = json.loads(get(API_TREE))
for entry in tree:
    if entry.get("type") != "file":
        continue
    p = entry["path"]
    if p.endswith(".safetensors") or p.startswith(("inference/", ".")):
        continue
    if p in ("config.json", "model.safetensors.index.json", "README.md"):
        continue
    dst = os.path.join(OUT, p)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".part", "wb") as fh:
        fh.write(get(BASE + p))
    os.replace(dst + ".part", dst)
    print(f"ok   official/{p}", flush=True)

src_idx = json.loads(get(BASE + "model.safetensors.index.json"))["weight_map"]
for f in ("config.json", "model.safetensors.index.json"):
    with open(os.path.join(OUT, "official-" + f), "wb") as fh:
        fh.write(get(BASE + f))

# 2. Fetch non-expert + 7 native MXFP4 expert layers by HTTP range
weight_map: dict[str, str] = {}
total = 0
for sh in sorted(set(src_idx.values())):
    out_name = "official-" + sh
    out_path = os.path.join(OUT, out_name)
    n = struct.unpack("<Q", get(BASE + sh, "0-7"))[0]
    hdr = json.loads(get(BASE + sh, f"8-{7 + n}"))
    base = 8 + n
    keep = sorted(
        ((k, v) for k, v in hdr.items() if k != "__metadata__" and wanted(k)),
        key=lambda kv: kv[1]["data_offsets"][0],
    )
    if not keep:
        continue
    for k, _ in keep:
        weight_map[k] = out_name
    size = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in keep)
    total += size
    if os.path.exists(out_path + ".done"):
        print(f"skip {out_name} (done)", flush=True)
        continue
    ranges: list[list] = []
    for k, v in keep:
        lo, hi = v["data_offsets"]
        if ranges and ranges[-1][1] == lo and hi - ranges[-1][0] <= 256 << 20:
            ranges[-1][1] = hi
            ranges[-1][2].append(k)
        else:
            ranges.append([lo, hi, [k]])
    with cf.ThreadPoolExecutor(8) as ex:
        blobs = list(ex.map(lambda r: get(BASE + sh, f"{base + r[0]}-{base + r[1] - 1}"), ranges))
    new_hdr, chunks, off = {}, [], 0
    for (lo, hi, names), blob in zip(ranges, blobs):
        for k in names:
            a, b = hdr[k]["data_offsets"]
            data = blob[a - lo : b - lo]
            new_hdr[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + len(data)]}
            chunks.append(data)
            off += len(data)
    hj = json.dumps(new_hdr, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    with open(out_path + ".part", "wb") as fh:
        fh.write(struct.pack("<Q", len(hj)) + hj)
        for c in chunks:
            fh.write(c)
    os.replace(out_path + ".part", out_path)
    with open(out_path + ".done", "w") as fh:
        fh.write(str(off))
    print(f"wrote {out_name}: {len(keep)} tensors, {off / 2**30:.2f} GiB, {len(ranges)} ranges", flush=True)

with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as fh:
    json.dump({"metadata": {"total_size": total, "mxfp4_layers": sorted(MXFP4_LAYERS)}, "weight_map": weight_map}, fh, indent=1)
print(f"ALL DONE: {len(weight_map)} tensors, {total / 2**30:.2f} GiB", flush=True)
