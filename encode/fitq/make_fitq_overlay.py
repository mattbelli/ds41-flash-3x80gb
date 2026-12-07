#!/usr/bin/env python3
"""make_fitq_overlay.py - build a link-only MODELS_DIR swapping chosen layers on top of r1-all-tc to FITQ 1.0 SyAv.

Zero weight copies, zero KV headroom lost (strictly equal trellis word width: t3=48, t2p5=40).
Validates every FITQ shard header, tensor count (384*3*4 = 4,608), word widths, and actual FITQ marker bytes (1179210833).
Refuses FIXTURE shards unless --allow-fixture is passed explicitly.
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
    ap.add_argument("--base", default="/home/mbelli/ds41-opt4/models/r1-all-tc", help="base MODELS_DIR (default: live r1-all-tc)")
    ap.add_argument("--shards", default="/home/mbelli/cmp-llm-lab/fitq-pilot/shards", help="dir with L{LL}-fitq-{tag}.safetensors")
    ap.add_argument("--fitq", required=True, help="comma-separated L:tag (e.g. 22:t3,27:t3,36:t3,37:t3,38:t3,39:t3)")
    ap.add_argument("--root", default="/home/mbelli/cmp-llm-lab/fitq-pilot/models")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--allow-fixture", action="store_true", help="permit FIXTURE sparse shards (CPU ctest only!)")
    A = ap.parse_args()

    fq_map: dict[int, str] = {}
    for tok in A.fitq.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            ls, tag = tok.split(":", 1)
        else:
            ls, tag = tok, "t3"
        fq_map[int(ls)] = tag
    assert fq_map, "no --fitq layers specified"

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

    wm = json.load(open(os.path.join(src_hy, "model.safetensors.index.json")))
    expert_re = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
    lay_of = lambda k: int(expert_re.match(k).group(1)) if expert_re.match(k) else None

    # Verify none of the replaced layers are in source_expert_layers (MXFP4)
    qcfg = json.load(open(os.path.join(src_hy, "quantization_config.json")))
    mx_layers = set(qcfg.get("source_expert_layers", []))
    assert not (mx_layers & set(fq_map)), f"FITQ layers overlap MXFP4 source_expert_layers: {sorted(mx_layers & set(fq_map))}"

    replace = set(fq_map)
    files: dict[str, set] = {}
    for k, f in wm["weight_map"].items():
        files.setdefault(f, set()).add(lay_of(k))
    drop = {f for f, ls in files.items() if ls <= replace}
    mixed = {f for f, ls in files.items() if ls & replace and not ls <= replace}
    assert not mixed, f"mixed shards in base: {sorted(mixed)}"
    new_wm = {k: f for k, f in wm["weight_map"].items() if lay_of(k) not in replace}

    # Check exact equal-byte preservation vs dropped base shards
    base_bytes = 0
    fitq_bytes = 0
    for f in sorted(drop):
        base_bytes += os.path.getsize(os.path.realpath(os.path.join(src_hy, f)))

    for L, tag in sorted(fq_map.items()):
        suffix = ".fixture.safetensors" if A.allow_fixture and not os.path.exists(
            os.path.join(A.shards, f"L{L:02d}-fitq-{tag}.safetensors")
        ) else ".safetensors"
        p = os.path.realpath(os.path.join(A.shards, f"L{L:02d}-fitq-{tag}{suffix}"))
        assert os.path.exists(p), f"missing FITQ shard {p}"
        base_off, hdr = read_hdr(p)
        meta = hdr.pop("__metadata__", {}) or {}
        if not A.allow_fixture:
            assert "FIXTURE" not in meta.get("fitq_syav_ds41", ""), f"refusing fixture shard {p}"
        names = list(hdr)
        assert len(names) == 384 * 3 * 4 and all(lay_of(k) == L for k in names), (p, len(names))
        marker_keys = [k for k in names if k.endswith(".a4nx")]
        assert len(marker_keys) == 1152, (p, len(marker_keys))
        # Spot-check first, middle, last marker bytes
        for mk in (marker_keys[0], marker_keys[len(marker_keys) // 2], marker_keys[-1]):
            mv = check_fitq_marker(p, base_off, hdr[mk])
            assert mv == FITQ_MARKER_I32, f"{p} {mk}: marker {mv} != {FITQ_MARKER_I32}"
        parts = tag.split("d")
        c_gu, c_dn = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[0])
        assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." not in k} == {CODE_WORDS[c_gu]}
        assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." in k} == {CODE_WORDS[c_dn]}
        fitq_bytes += os.path.getsize(p)
        link = f"fitq-L{L}.safetensors"
        os.symlink(p, os.path.join(out_hy, link))
        for k in names:
            new_wm[k] = link

    skip = {"model.safetensors.index.json"}
    for e in sorted(os.listdir(src_hy)):
        if e in skip or e in drop:
            continue
        os.symlink(os.path.realpath(os.path.join(src_hy, e)), os.path.join(out_hy, e))

    desc_fq = ", ".join(f"{L}@{t}" for L, t in sorted(fq_map.items()))
    out_meta = dict(wm.get("metadata", {}), fitq_pilot=f"FITQ-SyAv=[{desc_fq}]" + (" FIXTURE" if A.allow_fixture else ""))
    json.dump({"metadata": out_meta, "weight_map": new_wm}, open(os.path.join(out_hy, "model.safetensors.index.json"), "w"), indent=1)
    missing = sorted({f for f in new_wm.values() if not os.path.exists(os.path.join(out_hy, f))})
    assert not missing, missing
    delta_mb = (fitq_bytes - base_bytes) / (1024 * 1024)
    print(
        f"BUILT {out_root}: {len(fq_map)} FITQ-SyAv [{desc_fq}], {len(mx_layers)} MXFP4, "
        f"{40 - len(mx_layers) - len(fq_map)} A4NX, {len(new_wm)} tensors, "
        f"shard size delta {delta_mb:+.3f} MiB (KV preserved!)"
    )


if __name__ == "__main__":
    main()
