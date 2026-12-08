#!/usr/bin/env python3
"""make_fitq_custom.py - Zero-copy custom 40-layer FITQ+MXFP4 layout builder on top of r1-fitq33.

Builds ANY valid 40-layer mix of native MXFP4, FITQ t3 (3.0), and FITQ t2p5dt3 (2.5d3.0) with
full header/marker/width verification, updated config.json + quantization_config.json + index.json,
and exact byte/VRAM delta vs r1-fitq33 (live baseline).

Examples:
  # All-40 FITQ t3 (0 MXFP4 + 40 t3)
  make_fitq_custom.py --tag all40-t3 --mxfp4 "" --t3 "0-39"

  # Knapsack Hybrid A (5 MXFP4 [24,25,26,28,29] + 13 t3 + 22 t2p5dt3)
  make_fitq_custom.py --tag hyb5mx-13t3 --mxfp4 24,25,26,28,29 --t3 21,22,23,27,30-34,36-39
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct

FITQ_MARKER_I32 = 1179210833  # 0x46495451 ("FITQ")
CODE_WORDS = {"t2p5": 40, "t3": 48}


def parse_layers(spec: str) -> list[int]:
    out: set[int] = set()
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    assert all(0 <= x < 40 for x in out), f"layer out of range: {sorted(out)}"
    return sorted(out)


def read_hdr(p: str) -> tuple[int, dict]:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def check_fitq_marker(p: str, base: int, entry: dict) -> int:
    o0, o1 = entry["data_offsets"]
    assert o1 - o0 == 4 and entry["dtype"] == "I32" and entry["shape"] == [], (p, entry)
    with open(p, "rb") as f:
        f.seek(base + o0)
        return struct.unpack("<i", f.read(4))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/mbelli/cmp-llm-lab/fitq-pilot/models/r1-fitq33", help="reference baseline model dir")
    ap.add_argument("--shards", default="/home/mbelli/cmp-llm-lab/fitq-pilot/shards")
    ap.add_argument("--mxfp4-dir", default="/home/mbelli/cmp-llm-lab/fitq-pilot/ds41-official", help="dir containing mxfp4-layer-LL.safetensors")
    ap.add_argument("--root", default="/home/mbelli/cmp-llm-lab/fitq-pilot/models")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mxfp4", default="", help="comma/range list of native MXFP4 layers (e.g. 24,25,26,28,29 or '')")
    ap.add_argument("--t3", default="", help="comma/range list of FITQ t3 layers (remaining layers default to t2p5dt3 unless --t2p5dt3 given)")
    ap.add_argument("--t2p5dt3", default=None, help="optional explicit list of FITQ t2p5dt3 layers")
    A = ap.parse_args()

    mx_set = set(parse_layers(A.mxfp4))
    t3_set = set(parse_layers(A.t3))
    if A.t2p5dt3 is not None:
        t25_set = set(parse_layers(A.t2p5dt3))
    else:
        t25_set = set(range(40)) - mx_set - t3_set

    assert not (mx_set & t3_set) and not (mx_set & t25_set) and not (t3_set & t25_set), "overlapping layer sets!"
    assert (mx_set | t3_set | t25_set) == set(range(40)), f"missing layers: {sorted(set(range(40)) - (mx_set | t3_set | t25_set))}"

    hy_name, en_name = "DeepSeek-V4.1-Flash-1017-hybrid", "DeepSeek-V4.1-Flash-1017-engram"
    src_hy = os.path.join(A.base, hy_name)
    out_root = os.path.join(A.root, A.tag)
    out_hy = os.path.join(out_root, hy_name)
    if os.path.isdir(out_hy):
        shutil.rmtree(out_hy)
    os.makedirs(out_hy, exist_ok=True)

    en_out = os.path.join(out_root, en_name)
    if os.path.lexists(en_out):
        os.unlink(en_out)
    os.symlink(os.path.realpath(os.path.join(A.base, en_name)), en_out)

    wm_base = json.load(open(os.path.join(src_hy, "model.safetensors.index.json")))["weight_map"]
    expert_re = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
    lay_of = lambda k: int(expert_re.match(k).group(1)) if expert_re.match(k) else None

    # Measure exact baseline routed-expert bytes & keep all non-expert tensors verbatim
    base_routed_files: set[str] = set()
    new_wm: dict[str, str] = {}
    for k, f in wm_base.items():
        if lay_of(k) is None:
            new_wm[k] = f
        else:
            base_routed_files.add(f)

    base_routed_bytes = sum(os.path.getsize(os.path.realpath(os.path.join(src_hy, f))) for f in base_routed_files)

    # Link all non-expert files/dirs from base (except config.json, quantization_config.json, model.safetensors.index.json)
    skip_files = {"config.json", "quantization_config.json", "model.safetensors.index.json"} | base_routed_files
    for entry in sorted(os.listdir(src_hy)):
        if entry in skip_files:
            continue
        os.symlink(os.path.realpath(os.path.join(src_hy, entry)), os.path.join(out_hy, entry))

    new_routed_bytes = 0
    for L in range(40):
        if L in mx_set:
            p1 = os.path.join(src_hy, f"mxfp4-L{L}.safetensors")
            p2 = os.path.join(A.mxfp4_dir, f"mxfp4-layer-{L:02d}.safetensors")
            p = os.path.realpath(p1 if os.path.exists(p1) else p2)
            assert os.path.exists(p), f"missing MXFP4 shard for L{L}: tried {p1}, {p2}"
            _, hdr = read_hdr(p)
            hdr.pop("__metadata__", None)
            names = [k for k in hdr if lay_of(k) == L]
            assert len(names) == 384 * 3 * 2, (p, len(names))
            link = f"mxfp4-L{L}.safetensors"
            os.symlink(p, os.path.join(out_hy, link))
            for k in names:
                new_wm[k] = link
            new_routed_bytes += os.path.getsize(p)
        else:
            tag = "t3" if L in t3_set else "t2p5dt3"
            p = os.path.realpath(os.path.join(A.shards, f"L{L:02d}-fitq-{tag}.safetensors"))
            assert os.path.exists(p), f"missing FITQ shard {p}"
            base_off, hdr = read_hdr(p)
            meta = hdr.pop("__metadata__", {}) or {}
            assert "FIXTURE" not in str(meta), f"refusing fixture shard {p}"
            names = list(hdr)
            assert len(names) == 384 * 3 * 4 and all(lay_of(k) == L for k in names), (p, len(names))
            marker_keys = [k for k in names if k.endswith(".a4nx")]
            assert len(marker_keys) == 1152, (p, len(marker_keys))
            for mk in (marker_keys[0], marker_keys[len(marker_keys) // 2], marker_keys[-1]):
                mv = check_fitq_marker(p, base_off, hdr[mk])
                assert mv == FITQ_MARKER_I32, f"{p} {mk}: marker {mv} != {FITQ_MARKER_I32}"
            c_gu, c_dn = ("t3", "t3") if tag == "t3" else ("t2p5", "t3")
            assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." not in k} == {CODE_WORDS[c_gu]}
            assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." in k} == {CODE_WORDS[c_dn]}
            link = f"fitq-L{L}.safetensors"
            os.symlink(p, os.path.join(out_hy, link))
            for k in names:
                new_wm[k] = link
            new_routed_bytes += os.path.getsize(p)

    # Write updated config.json, quantization_config.json, model.safetensors.index.json
    qcfg = json.load(open(os.path.join(src_hy, "quantization_config.json")))
    qcfg["source_expert_layers"] = sorted(mx_set)
    cfg = json.load(open(os.path.join(src_hy, "config.json")))
    cfg["quantization_config"] = qcfg

    json.dump(cfg, open(os.path.join(out_hy, "config.json"), "w"), indent=2)
    json.dump(qcfg, open(os.path.join(out_hy, "quantization_config.json"), "w"), indent=2)

    desc = f"{A.tag}: {len(mx_set)} MXFP4 {sorted(mx_set)} + {len(t3_set)} FITQ-t3 + {len(t25_set)} FITQ-t2p5dt3"
    json.dump(
        {
            "metadata": {
                "dsv41_custom": desc,
                "mxfp4_layers": sorted(mx_set),
                "fitq_t3_layers": sorted(t3_set),
                "fitq_t2p5dt3_layers": sorted(t25_set),
            },
            "weight_map": new_wm,
        },
        open(os.path.join(out_hy, "model.safetensors.index.json"), "w"),
        indent=1,
    )
    missing = sorted({f for f in new_wm.values() if not os.path.exists(os.path.join(out_hy, f))})
    assert not missing, f"broken links: {missing}"

    delta_mib = (new_routed_bytes - base_routed_bytes) / (1024 * 1024)
    print(
        f"BUILT {out_root}\n"
        f"  layout : {len(mx_set)} MXFP4 {sorted(mx_set)} | {len(t3_set)} t3 | {len(t25_set)} t2p5dt3\n"
        f"  routed : {new_routed_bytes / 2**30:.3f} GiB (delta vs r1-fitq33: {delta_mib:+.1f} MiB total, {delta_mib / 3:+.1f} MiB/card TP3)\n"
        f"  tensors: {len(new_wm)} OK"
    )


if __name__ == "__main__":
    main()
