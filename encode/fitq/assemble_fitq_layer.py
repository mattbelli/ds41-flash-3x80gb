#!/usr/bin/env python3
"""assemble_fitq_layer.py - assemble one FITQ 1.0 SyAv safetensors shard from 16-expert block files.

  assemble_fitq_layer.py --layer 22 --code t3 --blocks <dir> --out shards/L22-fitq-t3.safetensors
  assemble_fitq_layer.py --layer 22 --code t3 --fixture --out fixtures/L22-fitq-t3.fixture.safetensors

Pure Python (zero torch/GPU): byte-copies verified block tensors into the exact vLLM EXL3/A4NX
layout with the FITQ SyAv marker (`0x46495451` = 1179210833) on the `.a4nx` scalar tensor:
  layers.{L}.ffn.experts.{e}.w{1,3,2}.{trellis I16 [K/16, N/16, 16*bpw], suh F16 [K], svh F16 [N], a4nx I32 []}
where:
  - `trellis` holds the FITQ MSB-first uint32 streams transposed to [K/16, N/16, 2*W_u32] int16
  - `suh` holds the input rotation signs (+1/-1 fp16)
  - `svh` holds `copysign(fp16(s_row), out_signs)` (0 extra VRAM; pre-H128 reads |svh|, post-H128 reads sign(svh))
  - `a4nx` holds I32 scalar 1179210833 (0x46495451) so vLLM routes the layer to Codebook=5 (SyAv)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys

EXPERTS, HIDDEN, INTER = 384, 5120, 2304
FITQ_MARKER_I32 = 1179210833  # 0x46495451 ("FITQ")
FITQ_MARKER_BYTES = FITQ_MARKER_I32.to_bytes(4, "little", signed=True)
SHAPES = {"w1": (HIDDEN, INTER), "w3": (HIDDEN, INTER), "w2": (INTER, HIDDEN)}
DT_SIZE = {"I16": 2, "F16": 2, "I32": 4}
CODE_WORDS = {"t2p5": 40, "t3": 48}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--code", default="t3", choices=["t2p5", "t3"], help="gate/up (w1/w3) FITQ SyAv code")
    ap.add_argument("--code-down", default=None, choices=["t2p5", "t3"], help="down (w2) code (default: same as --code)")
    ap.add_argument("--blocks", default=None, help="directory containing eNNN-MMM.safetensors + .json")
    ap.add_argument("--reuse-down", default=None, help="optional existing FITQ shard (e.g. Lxx-fitq-t2p5dt3.safetensors) supplying verified w2.* tensors for --gate-up-only blocks")
    ap.add_argument("--fixture", action="store_true", help="write sparse CPU ctest fixture (markers only)")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def nbytes(dt: str, shape: list[int]) -> int:
    n = DT_SIZE[dt]
    for s in shape:
        n *= s
    return n


def read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def main() -> None:
    A = parse_args()
    L = A.layer
    code_gu = A.code
    code_dn = A.code_down or A.code
    words = {"w1": CODE_WORDS[code_gu], "w3": CODE_WORDS[code_gu], "w2": CODE_WORDS[code_dn]}
    tag = code_gu if code_gu == code_dn else f"{code_gu}d{code_dn}"

    def spec(w: str, suf: str) -> tuple[str, list[int]]:
        k, n = SHAPES[w]
        return {
            "trellis": ("I16", [k // 16, n // 16, words[w]]),
            "suh": ("F16", [k]),
            "svh": ("F16", [n]),
            "a4nx": ("I32", []),
        }[suf]

    keys = [(e, w, suf) for e in range(EXPERTS) for w in ("w1", "w3", "w2") for suf in ("trellis", "suh", "svh", "a4nx")]
    tname = lambda e, w, suf: f"layers.{L}.ffn.experts.{e}.{w}.{suf}"

    src: dict[tuple[int, str, str], tuple[str, int, int]] = {}
    manifest = {
        "layer": L,
        "format": "fitq-syav-1.0",
        "code_gu": code_gu,
        "code_down": code_dn,
        "tag": tag,
        "marker": FITQ_MARKER_I32,
        "fixture": bool(A.fixture),
        "blocks": [],
        "blocks_dir": os.path.abspath(A.blocks) if A.blocks else None,
        "reuse_down": os.path.abspath(A.reuse_down) if A.reuse_down else None,
    }

    if not A.fixture:
        if not A.blocks:
            sys.exit("--blocks is required unless --fixture is set")
        files = sorted(glob.glob(os.path.join(A.blocks, "e*-*.safetensors")))
        if not files:
            sys.exit(f"no block files e*-*.safetensors found in {A.blocks}")
        for p in files:
            j = p[: -len(".safetensors")] + ".json"
            if not os.path.exists(j):
                sys.exit(f"block {p} has no .json (incomplete)")
            base, h = read_header(p)
            meta = json.load(open(j))
            manifest["blocks"].append({
                "file": os.path.basename(p),
                "sha256_16": meta.get("sha256_16"),
                "experts": meta.get("experts"),
            })
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                parts = k.split(".")
                if len(parts) != 7 or parts[0] != "layers" or int(parts[1]) != L:
                    sys.exit(f"{p}: unexpected tensor {k}")
                key = (int(parts[4]), parts[5], parts[6])
                if key in src:
                    sys.exit(f"duplicate tensor {k} in {src[key][0]} and {p}")
                dt, shape = spec(key[1], key[2])
                if v["dtype"] != dt or v["shape"] != shape:
                    sys.exit(f"{p}: {k} {v['dtype']} {v['shape']} != expected {dt} {shape}")
                src[key] = (p, base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
        if A.reuse_down:
            if not os.path.isfile(A.reuse_down):
                sys.exit(f"--reuse-down file not found: {A.reuse_down}")
            rbase, rh = read_header(A.reuse_down)
            reused_w2 = 0
            with open(A.reuse_down, "rb") as rf:
                for k, v in rh.items():
                    if k == "__metadata__":
                        continue
                    parts = k.split(".")
                    if len(parts) != 7 or parts[0] != "layers" or int(parts[1]) != L:
                        continue
                    key = (int(parts[4]), parts[5], parts[6])
                    if key[1] != "w2":
                        continue
                    if key in src:
                        sys.exit(f"duplicate w2 tensor {k} in both --blocks and --reuse-down")
                    dt, shape = spec(key[1], key[2])
                    if v["dtype"] != dt or v["shape"] != shape:
                        sys.exit(f"--reuse-down {A.reuse_down}: {k} {v['dtype']} {v['shape']} != expected {dt} {shape}")
                    off0 = rbase + v["data_offsets"][0]
                    sz = v["data_offsets"][1] - v["data_offsets"][0]
                    if key[2] == "a4nx":
                        rf.seek(off0)
                        if rf.read(sz) != FITQ_MARKER_BYTES:
                            sys.exit(f"--reuse-down {A.reuse_down}: {k} does not carry FITQ marker")
                    src[key] = (A.reuse_down, off0, sz)
                    reused_w2 += 1
            if reused_w2 != EXPERTS * 4:
                sys.exit(f"--reuse-down {A.reuse_down}: expected {EXPERTS * 4} w2 tensors for L{L}, found {reused_w2}")
        missing = [k for k in keys if k not in src]
        if missing or len(src) != len(keys):
            sys.exit(f"layer {L}: {len(missing)} tensors missing (first {missing[:3]}), {len(src)} found")

    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    hdr: dict = {
        "__metadata__": {
            "format": "pt",
            "fitq_syav_ds41": f"L{L} {tag}" + (" FIXTURE" if A.fixture else ""),
        }
    }
    off = 0
    for key in keys:
        dt, shape = spec(key[1], key[2])
        n = nbytes(dt, shape)
        hdr[tname(*key)] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n

    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = A.out + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        base = f.tell()
        handles: dict[str, object] = {}
        try:
            for key in keys:
                o0, _o1 = hdr[tname(*key)]["data_offsets"]
                if A.fixture:
                    if key[2] == "a4nx":
                        f.seek(base + o0)
                        f.write(FITQ_MARKER_BYTES)
                    continue
                p, so, n = src[key]
                fh = handles.get(p)
                if fh is None:
                    fh = open(p, "rb")
                    handles[p] = fh
                fh.seek(so)
                data = fh.read(n)
                if len(data) != n:
                    sys.exit(f"{p}: short read for {tname(*key)} ({len(data)} != {n})")
                if key[2] == "a4nx" and data != FITQ_MARKER_BYTES:
                    sys.exit(f"{tname(*key)}: marker {data.hex()} != FITQ {FITQ_MARKER_BYTES.hex()}")
                f.seek(base + o0)
                f.write(data)
            f.truncate(base + off)
        finally:
            for fh in handles.values():
                fh.close()
    os.replace(tmp, A.out)
    manifest["bytes"] = os.path.getsize(A.out)
    with open(A.out + ".json", "w") as jf:
        json.dump(manifest, jf, indent=1)
    note = " FIXTURE (sparse)" if A.fixture else f" from {len(manifest['blocks'])} blocks"
    print(f"{A.out}: layer {L} fitq-{tag} {len(keys)} tensors {manifest['bytes'] / 2**30:.2f} GiB{note}")


if __name__ == "__main__":
    main()
