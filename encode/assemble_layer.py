#!/usr/bin/env python3
"""assemble_layer.py - one safetensors shard per A4NX layer, from the encoder's blocks (a4nx_encode_real.py).

  assemble_layer.py --layer 24 --bpw 3.0 --blocks <dir with eNNN-MMM.safetensors + .json> --out L24-3.0.safetensors
  assemble_layer.py --layer 24 --bpw 3.0 --fixture --out L24-3.0.fixture.safetensors

Pure Python (no torch): byte copies between safetensors files. Keys and layout are the stock pack's with the marker
renamed: layers.{L}.ffn.experts.{e}.w{1,3,2}.{trellis I16 [k/16, n/16, 16*bpw], suh F16 [k], svh F16 [n], a4nx I32 []}
(w1 / w3: k 5120, n 2304; w2: k 2304, n 5120), 384 experts.
The blocks must cover experts 0-383 exactly once, with the right shapes, dtypes and marker value, and every block's
.json must exist (written last by the encoder, so a block with a .json is complete). Writes <out>.part, then renames;
also <out>.json (blocks, their projection hashes, sizes).
--fixture writes the same header with a sparse data region (only the 1,152 markers are real bytes): the construction
tests read headers and tensors of <= 16 elements only, so a fixture shard tests the loader, the TP split and the
dispatch build on the exact layout without an encode. Fixture shards are never served (the window refuses them)."""
import argparse
import glob
import json
import os
import struct
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--bpw", type=float, required=True, choices=[2.5, 3.0])
ap.add_argument("--bpw-down", type=float, default=None, choices=[2.5, 3.0], help="task 7: the down projection's rate")
ap.add_argument("--blocks")
ap.add_argument("--fixture", action="store_true")
ap.add_argument("--out", required=True)
A = ap.parse_args()
L = A.layer
BPW_D = A.bpw if A.bpw_down is None else A.bpw_down
WORDS = {"w1": int(round(16 * A.bpw)), "w3": int(round(16 * A.bpw)), "w2": int(round(16 * BPW_D))}
TAG = f"{A.bpw}" if BPW_D == A.bpw else f"{A.bpw}d{BPW_D}"
EXPERTS, HIDDEN, INTER = 384, 5120, 2304
MARKER = (0x83DCD12D - (1 << 32)).to_bytes(4, "little", signed=True)
SHAPES = {"w1": (HIDDEN, INTER), "w3": (HIDDEN, INTER), "w2": (INTER, HIDDEN)}
DT_SIZE = {"I16": 2, "F16": 2, "I32": 4}


def spec(e, w, suf):
    k, n = SHAPES[w]
    return {"trellis": ("I16", [k // 16, n // 16, WORDS[w]]), "suh": ("F16", [k]), "svh": ("F16", [n]),
            "a4nx": ("I32", [])}[suf]


def nbytes(dt, shape):
    n = DT_SIZE[dt]
    for s in shape:
        n *= s
    return n


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


keys = [(e, w, suf) for e in range(EXPERTS) for w in ("w1", "w3", "w2") for suf in ("trellis", "suh", "svh", "a4nx")]
name = lambda e, w, suf: f"layers.{L}.ffn.experts.{e}.{w}.{suf}"
src = {}
manifest = {"layer": L, "bpw": A.bpw, "bpw_down": BPW_D, "fixture": A.fixture, "blocks": [],
            "blocks_dir": os.path.abspath(A.blocks) if A.blocks else None}
if not A.fixture:
    files = sorted(glob.glob(os.path.join(A.blocks, "e*-*.safetensors")))
    for p in files:
        j = p[: -len(".safetensors")] + ".json"
        if not os.path.exists(j):
            sys.exit(f"block {p} has no .json (incomplete)")
        base, h = header(p)
        meta = json.load(open(j))
        manifest["blocks"].append({"file": os.path.basename(p), "sha256_16": meta.get("sha256_16"),
                                   "experts": [int(x) for x in os.path.basename(p)[1:-12].split("-")]})
        for k, v in h.items():
            if k == "__metadata__":
                continue
            parts = k.split(".")
            if len(parts) != 7 or parts[0] != "layers" or int(parts[1]) != L:
                sys.exit(f"{p}: unexpected tensor {k}")
            key = (int(parts[4]), parts[5], parts[6])
            if key in src:
                sys.exit(f"{k} in {src[key][0]} and {p}")
            dt, shape = spec(*key)
            if v["dtype"] != dt or v["shape"] != shape:
                sys.exit(f"{p}: {k} {v['dtype']} {v['shape']}, expected {dt} {shape}")
            src[key] = (p, base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
    missing = [k for k in keys if k not in src]
    if missing or len(src) != len(keys):
        sys.exit(f"layer {L}: {len(missing)} tensors missing (first {missing[:3]}), {len(src)} found")
hdr, off = {"__metadata__": {"format": "pt", "a4nx_ds41": f"L{L} bpw {TAG}" + (" FIXTURE" if A.fixture else "")}}, 0
for key in keys:
    dt, shape = spec(*key)
    n = nbytes(dt, shape)
    hdr[name(*key)] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
    off += n
hb = json.dumps(hdr, separators=(",", ":")).encode()
hb += b" " * (-len(hb) % 8)
tmp = A.out + ".part"
with open(tmp, "wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    base = f.tell()
    handles = {}
    for key in keys:
        o0, o1 = hdr[name(*key)]["data_offsets"]
        if A.fixture:
            if key[2] == "a4nx":
                f.seek(base + o0)
                f.write(MARKER)
            continue
        p, so, n = src[key]
        fh = handles.get(p) or handles.setdefault(p, open(p, "rb"))
        fh.seek(so)
        data = fh.read(n)
        if key[2] == "a4nx" and data != MARKER:
            sys.exit(f"{name(*key)}: marker {data.hex()} != {MARKER.hex()}")
        f.seek(base + o0)
        f.write(data)
    f.truncate(base + off)
    for fh in handles.values():
        fh.close()
os.replace(tmp, A.out)
manifest["bytes"] = os.path.getsize(A.out)
json.dump(manifest, open(A.out + ".json", "w"), indent=1)
src_note = " FIXTURE (sparse)" if A.fixture else f" from {len(manifest['blocks'])} blocks"
print(f"{A.out}: layer {L} bpw {TAG} {len(keys)} tensors {manifest['bytes'] / 2**30:.2f} GiB{src_note}")
