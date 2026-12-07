#!/usr/bin/env python3
"""Assemble the zero-copy 3x80GB hybrid checkpoint directory using relative symlinks:
  - 33 custom routed-expert shards (27x 2.5d3.0 + 6x 3.0):
      * format='fitq' (default): FITQ 1.0 SyAv (marker 0x46495451 = 1179210833) from
        $MODELS_DIR/DeepSeek-V4.1-Flash-1017-FITQ-shards/
      * format='a4nx' (legacy v1): A4NX (marker 0x83DCD12D = -2082680531) from
        $MODELS_DIR/DeepSeek-V4.1-Flash-1017-A4NX-shards/
  - official FP8 dense/MTP/vision + 7 native MXFP4 layers [9,24,25,26,28,29,35] + tokenizer from
    $MODELS_DIR/DeepSeek-V4.1-Flash-1017-official/

Validates every shard header, marker count (1152/layer) and marker int32 value, projection trellis widths,
and MXFP4 tensor counts before writing config.json, quantization_config.json, and model.safetensors.index.json.

Usage: make_hybrid.py MODELS_DIR QUANTIZATION_CONFIG_JSON [fitq|a4nx]
"""
import json
import os
import re
import shutil
import struct
import sys

MXFP4_LAYERS = [9, 24, 25, 26, 28, 29, 35]
UNIFORM_30_LAYERS = {22, 27, 36, 37, 38, 39}
MARKER_BY_FMT = {"fitq": 1179210833, "a4nx": -2082680531}

M = os.path.abspath(sys.argv[1])
QCFG_PATH = os.path.abspath(sys.argv[2])
FMT = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("WEIGHT_FORMAT", "fitq")
if FMT not in MARKER_BY_FMT:
    sys.exit(f"ERROR: format must be 'fitq' or 'a4nx', got {FMT!r}")

SHARD_DIR = "DeepSeek-V4.1-Flash-1017-FITQ-shards" if FMT == "fitq" else "DeepSeek-V4.1-Flash-1017-A4NX-shards"
OFF_DIR = "DeepSeek-V4.1-Flash-1017-official"
OUT = os.path.join(M, "DeepSeek-V4.1-Flash-1017-hybrid")


def read_hdr_and_marker(path: str) -> tuple[dict, int | None]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data_start = 8 + n
        first_marker = None
        for k, meta in hdr.items():
            if k.endswith(".a4nx"):
                off0, off1 = meta["data_offsets"]
                assert off1 - off0 == 4, (path, k, meta)
                f.seek(data_start + off0)
                first_marker = struct.unpack("<i", f.read(4))[0]
                break
        return hdr, first_marker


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

# 2. Validate and link all 33 FITQ or A4NX shards
sh_abs = os.path.join(M, SHARD_DIR)
exp_marker = MARKER_BY_FMT[FMT]
for L in range(40):
    if L in MXFP4_LAYERS:
        continue
    is_30 = L in UNIFORM_30_LAYERS
    if FMT == "fitq":
        fname = f"L{L:02d}-fitq-{'t3' if is_30 else 't2p5dt3'}.safetensors"
    else:
        fname = f"L{L:02d}-{'3.0' if is_30 else '2.5d3.0'}.safetensors"
    fpath = os.path.join(sh_abs, fname)
    assert os.path.exists(fpath), f"missing {FMT.upper()} shard {fpath}"
    hdr, marker_val = read_hdr_and_marker(fpath)
    meta = hdr.pop("__metadata__", {}) or {}
    assert "FIXTURE" not in str(meta), f"refusing fixture shard {fpath}"
    assert marker_val == exp_marker, f"{fpath}: marker {marker_val} != expected {exp_marker} ({FMT})"
    names = list(hdr)
    assert len(names) == 384 * 3 * 4 and all(lay_of(k) == L for k in names), (fpath, len(names))
    assert sum(k.endswith(".a4nx") for k in names) == 1152, f"missing .a4nx markers in {fpath}"
    gu, dn = (3.0, 3.0) if is_30 else (2.5, 3.0)
    assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." not in k} == {int(16 * gu)}
    assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." in k} == {int(16 * dn)}
    link_name = f"{FMT}-L{L}.safetensors"
    link_rel(SHARD_DIR, fname, link_name)
    for k in names:
        assert k not in wm, f"duplicate key {k}"
        wm[k] = link_name

# 3. Write config.json, quantization_config.json, and model.safetensors.index.json
qcfg = json.load(open(QCFG_PATH))
qcfg["source_expert_layers"] = MXFP4_LAYERS
cfg = json.load(open(os.path.join(off_abs, "official-config.json")))
cfg["quantization_config"] = qcfg

desc = (
    "r1-fitq33: 7 native MXFP4 + 6 FITQ-SyAv t3 (3.0) + 27 FITQ-SyAv t2p5dt3 (2.5d3.0) + official FP8/MTP"
    if FMT == "fitq"
    else "r1-all-tc: 7 native MXFP4 + 6 A4NX 3.0 + 27 A4NX 2.5d3.0 + official FP8/MTP"
)
with open(os.path.join(OUT, "config.json"), "w") as fh:
    json.dump(cfg, fh, indent=2)
with open(os.path.join(OUT, "quantization_config.json"), "w") as fh:
    json.dump(qcfg, fh, indent=2)
with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as fh:
    json.dump(
        {
            "metadata": {
                "dsv41_hybrid": desc,
                "mxfp4_layers": MXFP4_LAYERS,
                "trellis_format": FMT,
            },
            "weight_map": wm,
        },
        fh,
        indent=1,
    )

missing = sorted({f for f in wm.values() if not os.path.exists(os.path.join(OUT, f))})
assert not missing, f"broken links: {missing}"
print(f"ASSEMBLED {OUT} ({FMT}): 7 MXFP4 + 6 {FMT.upper()}-3.0 + 27 {FMT.upper()}-2.5d3.0 (0 mul1), {len(wm)} tensors, {len(set(wm.values()))} shard links OK")
