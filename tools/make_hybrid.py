#!/usr/bin/env python3
"""Assemble the zero-copy 3x80GB R1 hybrid checkpoint directory using relative symlinks:
  - 33 A4NX routed-expert shards (27x 2.5d3.0 + 6x 3.0) from $MODELS_DIR/DeepSeek-V4.1-Flash-1017-A4NX-shards/
  - official FP8 dense/MTP/vision + 7 native MXFP4 layers [9,24,25,26,28,29,35] + tokenizer from
    $MODELS_DIR/DeepSeek-V4.1-Flash-1017-official/

Validates every shard header, A4NX marker count (1152/layer), projection trellis widths, and
MXFP4 tensor counts before writing config.json, quantization_config.json, and model.safetensors.index.json.

Usage: make_hybrid.py MODELS_DIR QUANTIZATION_CONFIG_JSON
"""
import json
import os
import re
import shutil
import struct
import sys

MXFP4_LAYERS = [9, 24, 25, 26, 28, 29, 35]
A4NX_30_LAYERS = {22, 27, 36, 37, 38, 39}
A4NX_PLAN = {L: ("3.0" if L in A4NX_30_LAYERS else "2.5d3.0") for L in range(40) if L not in MXFP4_LAYERS}

M = os.path.abspath(sys.argv[1])
QCFG_PATH = os.path.abspath(sys.argv[2])
A4NX_DIR = "DeepSeek-V4.1-Flash-1017-A4NX-shards"
OFF_DIR = "DeepSeek-V4.1-Flash-1017-official"
OUT = os.path.join(M, "DeepSeek-V4.1-Flash-1017-hybrid")


def read_hdr(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def link_rel(rel_dir: str, src_name: str, dst_name: str | None = None) -> None:
    dst = os.path.join(OUT, dst_name or src_name)
    if os.path.lexists(dst):
        os.unlink(dst)
    os.symlink(os.path.join("..", rel_dir, src_name), dst)


if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)

expert_re = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
lay_of = lambda k: int(expert_re.match(k).group(1)) if expert_re.match(k) else None

off_abs = os.path.join(M, OFF_DIR)
off_idx = json.load(open(os.path.join(off_abs, "model.safetensors.index.json")))["weight_map"]

wm: dict[str, str] = {}
# 1. Link official non-expert + 7 native MXFP4 shards
mx_counts: dict[int, int] = {L: 0 for L in MXFP4_LAYERS}
for k, f in off_idx.items():
    L = lay_of(k)
    if L is not None:
        assert L in mx_counts, f"unexpected routed expert layer {L} in official index ({k})"
        mx_counts[L] += 1
    wm[k] = f

for L, cnt in sorted(mx_counts.items()):
    assert cnt == 384 * 3 * 2, f"MXFP4 layer {L}: expected 2304 tensors, got {cnt}"

for f in sorted(set(off_idx.values())):
    assert os.path.exists(os.path.join(off_abs, f)), f"missing {f}"
    link_rel(OFF_DIR, f)

# Link tokenizer / encoding / chat template / LICENSE files from official dir
skip_off = {"official-config.json", "official-model.safetensors.index.json", "model.safetensors.index.json"}
for entry in sorted(os.listdir(off_abs)):
    if entry.endswith((".safetensors", ".done", ".part")) or entry in skip_off or entry.startswith("."):
        continue
    link_rel(OFF_DIR, entry)

# 2. Validate and link all 33 A4NX shards
a4_abs = os.path.join(M, A4NX_DIR)
for L, tag in sorted(A4NX_PLAN.items()):
    fname = f"L{L:02d}-{tag}.safetensors"
    fpath = os.path.join(a4_abs, fname)
    assert os.path.exists(fpath), f"missing A4NX shard {fpath}"
    hdr = read_hdr(fpath)
    meta = hdr.pop("__metadata__", {}) or {}
    assert "FIXTURE" not in str(meta.get("a4nx_ds41", "")), f"refusing fixture shard {fpath}"
    names = list(hdr)
    assert len(names) == 384 * 3 * 4 and all(lay_of(k) == L for k in names), (fpath, len(names))
    assert sum(k.endswith(".a4nx") for k in names) == 1152, f"missing .a4nx markers in {fpath}"
    parts = [float(v) for v in tag.split("d")]
    gu, dn = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[0])
    assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." not in k} == {int(16 * gu)}
    assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." in k} == {int(16 * dn)}
    link_name = f"a4nx-L{L}.safetensors"
    link_rel(A4NX_DIR, fname, link_name)
    for k in names:
        assert k not in wm, f"duplicate key {k}"
        wm[k] = link_name

# 3. Write config.json, quantization_config.json, and model.safetensors.index.json
qcfg = json.load(open(QCFG_PATH))
qcfg["source_expert_layers"] = MXFP4_LAYERS
cfg = json.load(open(os.path.join(off_abs, "official-config.json")))
cfg["quantization_config"] = qcfg

with open(os.path.join(OUT, "config.json"), "w") as fh:
    json.dump(cfg, fh, indent=2)
with open(os.path.join(OUT, "quantization_config.json"), "w") as fh:
    json.dump(qcfg, fh, indent=2)
with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as fh:
    json.dump(
        {
            "metadata": {
                "dsv41_hybrid": "r1-all-tc: 7 native MXFP4 + 6 A4NX 3.0 + 27 A4NX 2.5d3.0 + official FP8/MTP",
                "mxfp4_layers": MXFP4_LAYERS,
            },
            "weight_map": wm,
        },
        fh,
        indent=1,
    )

missing = sorted({f for f in wm.values() if not os.path.exists(os.path.join(OUT, f))})
assert not missing, f"broken links: {missing}"
print(f"ASSEMBLED {OUT}: 7 MXFP4 + 6 A4NX-3.0 + 27 A4NX-2.5d3.0 (0 mul1), {len(wm)} tensors, {len(set(wm.values()))} shard links OK")
