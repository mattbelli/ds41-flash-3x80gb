#!/usr/bin/env python3
"""Assemble the zero-copy 3x80GB hybrid checkpoint directory using relative symlinks.

Presets (--preset, or legacy positional arg):
  hyb6mx-14t3    (v3 default): 6 MXFP4 [9,24,25,26,28,29] + 14 FITQ t3 [21,22,23,27,30-39] + 20 FITQ 2.5d3.0
  hyb6mx-dropL35 (max KV)    : 6 MXFP4 [9,24,25,26,28,29] + 10 FITQ t3 [22,27,30,31,32,35-39] + 24 FITQ 2.5d3.0
  r1-fitq33      (v2 classic): 7 MXFP4 [9,24,25,26,28,29,35] + 6 FITQ t3 [22,27,36-39] + 27 FITQ 2.5d3.0
  all40-t3       (pure 3.0)  : 0 MXFP4 + 40 FITQ t3 [0-39]
  r1-all-tc      (legacy v1) : 7 MXFP4 [9,24,25,26,28,29,35] + 6 A4NX 3.0 [22,27,36-39] + 27 A4NX 2.5d3.0

Also accepts custom mixes via --mxfp4 and --t3 (remaining trunk layers use FITQ t2p5dt3).
Validates every shard header, marker count (1152/layer) and marker int32 value, projection
trellis widths, and MXFP4 tensor counts before writing config.json, quantization_config.json,
and model.safetensors.index.json.

Usage:
  make_hybrid.py MODELS_DIR QUANTIZATION_CONFIG_JSON [--preset hyb6mx-14t3]
  make_hybrid.py MODELS_DIR QUANTIZATION_CONFIG_JSON [hyb6mx-14t3|hyb6mx-dropL35|r1-fitq33|all40-t3|r1-all-tc|fitq|a4nx]
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys

PRESETS = {
    "hyb6mx-14t3": {
        "fmt": "fitq",
        "mxfp4": [9, 24, 25, 26, 28, 29],
        "t3": [21, 22, 23, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
    },
    "hyb6mx-dropL35": {
        "fmt": "fitq",
        "mxfp4": [9, 24, 25, 26, 28, 29],
        "t3": [22, 27, 30, 31, 32, 35, 36, 37, 38, 39],
    },
    "r1-fitq33": {
        "fmt": "fitq",
        "mxfp4": [9, 24, 25, 26, 28, 29, 35],
        "t3": [22, 27, 36, 37, 38, 39],
    },
    "all40-t3": {
        "fmt": "fitq",
        "mxfp4": [],
        "t3": list(range(40)),
    },
    "r1-all-tc": {
        "fmt": "a4nx",
        "mxfp4": [9, 24, 25, 26, 28, 29, 35],
        "t3": [22, 27, 36, 37, 38, 39],
    },
}
ALIASES = {"fitq": "r1-fitq33", "a4nx": "r1-all-tc"}
MARKER_BY_FMT = {"fitq": 1179210833, "a4nx": -2082680531}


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models_dir")
    ap.add_argument("qcfg_path")
    ap.add_argument("mode_pos", nargs="?", default=None, help="optional preset or legacy format (fitq|a4nx)")
    ap.add_argument("--preset", default=None, help="preset name: " + ", ".join(PRESETS))
    ap.add_argument("--mxfp4", default=None, help="custom override: comma/range list of native MXFP4 layers")
    ap.add_argument("--t3", default=None, help="custom override: comma/range list of uniform 3.0 layers")
    args = ap.parse_args()

    preset_name = args.preset or args.mode_pos or os.environ.get("WEIGHT_PRESET")
    if not preset_name:
        wf = os.environ.get("WEIGHT_FORMAT", "")
        preset_name = "r1-all-tc" if wf == "a4nx" else "hyb6mx-14t3"
    preset_name = ALIASES.get(preset_name, preset_name)
    if preset_name not in PRESETS:
        sys.exit(f"ERROR: unknown preset {preset_name!r}; expected one of {', '.join(PRESETS)} (or fitq|a4nx)")

    p = PRESETS[preset_name]
    fmt = p["fmt"]
    mxfp4_layers = parse_layers(args.mxfp4) if args.mxfp4 is not None else list(p["mxfp4"])
    t3_layers = set(parse_layers(args.t3)) if args.t3 is not None else set(p["t3"])
    mx_set = set(mxfp4_layers)
    assert not (mx_set & t3_layers), f"overlapping MXFP4 and t3 layers: {sorted(mx_set & t3_layers)}"
    t25_layers = sorted(set(range(40)) - mx_set - t3_layers)

    m_dir = os.path.abspath(args.models_dir)
    qcfg_path = os.path.abspath(args.qcfg_path)
    shard_dir = "DeepSeek-V4.1-Flash-1017-FITQ-shards" if fmt == "fitq" else "DeepSeek-V4.1-Flash-1017-A4NX-shards"
    off_dir = "DeepSeek-V4.1-Flash-1017-official"
    out = os.path.join(m_dir, "DeepSeek-V4.1-Flash-1017-hybrid")

    def link_rel(rel_dir: str, src_name: str, dst_name: str | None = None) -> None:
        dst = os.path.join(out, dst_name or src_name)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(os.path.join("..", rel_dir, src_name), dst)

    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    expert_re = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
    lay_of = lambda k: int(expert_re.match(k).group(1)) if expert_re.match(k) else None

    off_abs = os.path.join(m_dir, off_dir)
    off_idx = json.load(open(os.path.join(off_abs, "model.safetensors.index.json")))["weight_map"]

    wm: dict[str, str] = {}
    used_off_files: set[str] = set()
    mx_counts: dict[int, int] = {L: 0 for L in mxfp4_layers}
    for k, f in off_idx.items():
        L = lay_of(k)
        if L is not None:
            if L not in mx_counts:
                # Official dir may hold a superset of MXFP4 layers from another preset; ignore unused ones.
                continue
            mx_counts[L] += 1
        wm[k] = f
        used_off_files.add(f)

    for L, cnt in sorted(mx_counts.items()):
        assert cnt == 384 * 3 * 2, f"MXFP4 layer {L}: expected 2304 tensors in {off_abs}, got {cnt}"

    for f in sorted(used_off_files):
        assert os.path.exists(os.path.join(off_abs, f)), f"missing {f}"
        link_rel(off_dir, f)

    # Link tokenizer / encoding / chat template / LICENSE files from official dir
    skip_off = {"official-config.json", "official-model.safetensors.index.json", "model.safetensors.index.json"}
    for entry in sorted(os.listdir(off_abs)):
        if entry.endswith((".safetensors", ".done", ".part")) or entry in skip_off or entry.startswith("."):
            continue
        link_rel(off_dir, entry)

    # Validate and link all quantized routed-expert shards
    sh_abs = os.path.join(m_dir, shard_dir)
    exp_marker = MARKER_BY_FMT[fmt]
    for L in range(40):
        if L in mx_set:
            continue
        is_30 = L in t3_layers
        if fmt == "fitq":
            fname = f"L{L:02d}-fitq-{'t3' if is_30 else 't2p5dt3'}.safetensors"
        else:
            fname = f"L{L:02d}-{'3.0' if is_30 else '2.5d3.0'}.safetensors"
        fpath = os.path.join(sh_abs, fname)
        assert os.path.exists(fpath), f"missing {fmt.upper()} shard {fpath}"
        hdr, marker_val = read_hdr_and_marker(fpath)
        meta = hdr.pop("__metadata__", {}) or {}
        assert "FIXTURE" not in str(meta), f"refusing fixture shard {fpath}"
        assert marker_val == exp_marker, f"{fpath}: marker {marker_val} != expected {exp_marker} ({fmt})"
        names = list(hdr)
        assert len(names) == 384 * 3 * 4 and all(lay_of(k) == L for k in names), (fpath, len(names))
        assert sum(k.endswith(".a4nx") for k in names) == 1152, f"missing .a4nx markers in {fpath}"
        gu, dn = (3.0, 3.0) if is_30 else (2.5, 3.0)
        assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." not in k} == {int(16 * gu)}
        assert {tuple(hdr[k]["shape"])[2] for k in names if k.endswith(".trellis") and ".w2." in k} == {int(16 * dn)}
        link_name = f"{fmt}-L{L}.safetensors"
        link_rel(shard_dir, fname, link_name)
        for k in names:
            assert k not in wm, f"duplicate key {k}"
            wm[k] = link_name

    # Write config.json, quantization_config.json, and model.safetensors.index.json
    qcfg = json.load(open(qcfg_path))
    qcfg["source_expert_layers"] = sorted(mxfp4_layers)
    cfg = json.load(open(os.path.join(off_abs, "official-config.json")))
    cfg["quantization_config"] = qcfg

    tag = preset_name if (args.mxfp4 is None and args.t3 is None) else "custom"
    desc = (
        f"{tag}: {len(mxfp4_layers)} native MXFP4 + {len(t3_layers)} {fmt.upper()} 3.0 + "
        f"{len(t25_layers)} {fmt.upper()} 2.5d3.0 + official FP8/MTP"
    )
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out, "quantization_config.json"), "w") as fh:
        json.dump(qcfg, fh, indent=2)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
        json.dump(
            {
                "metadata": {
                    "dsv41_hybrid": desc,
                    "preset": tag,
                    "mxfp4_layers": sorted(mxfp4_layers),
                    "t3_layers": sorted(t3_layers),
                    "t2p5dt3_layers": t25_layers,
                    "trellis_format": fmt,
                },
                "weight_map": wm,
            },
            fh,
            indent=1,
        )

    missing = sorted({f for f in wm.values() if not os.path.exists(os.path.join(out, f))})
    assert not missing, f"broken links: {missing}"
    print(
        f"ASSEMBLED {out} ({tag}, {fmt}): "
        f"{len(mxfp4_layers)} MXFP4 + {len(t3_layers)} {fmt.upper()}-3.0 + {len(t25_layers)} {fmt.upper()}-2.5d3.0 "
        f"(0 mul1), {len(wm)} tensors, {len(set(wm.values()))} shard links OK"
    )


if __name__ == "__main__":
    main()
