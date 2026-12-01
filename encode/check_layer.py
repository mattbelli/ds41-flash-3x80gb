#!/usr/bin/env python3
"""check_layer.py - lesson 9: the offline gate of every encoded A4NX layer (plumbing only; never used to choose).

  check_layer.py --blocks <out/LNN-B dir> [--write]      one layer: summary + PASS / FAIL (+ <dir>/CHECK.json)
  check_layer.py --pack <models/tag> --require-pass       every A4NX layer of an overlay must have a PASS CHECK.json

Reads the encoder's per-block JSON (a4nx_encode_real.py): per expert and per projection (gate w1, up w3, down w2 -
each a projection) the held-out reference decode against the original weights: err = ||(Q - W) x|| / ||W x|| on the
held-out rows, gain_out = sum(h Q W) / sum(h W^2) (shrinkage, h = the held-out input energy per channel), the same for
today's mul1 tensors of that expert, and the whole expert (SwiGLU + down) both ways.
An expert is BAD (and stops the layer) when any projection or the whole expert has:
  - a non-finite number, or no check record (all 384 experts must be checked);
  - err(A4NX) > 1.5 x err(mul1) + 0.02  at equal or higher bits (3.0 vs mul1 3; 2.5 vs mul1 2), or
    err(A4NX) > 2.0 x err(mul1) + 0.02 at lower bits (2.5 vs mul1 3)  - a broken encode, not a quality ranking;
  - gain_out outside [0.80, 1.05].
Outliers (listed, do not stop the layer): projections whose err ratio A4NX / mul1 is above the layer median + 6 MAD.
The numbers are plumbing: they show an encode is not broken. Which layers, rates or settings win is the window's KL."""
import argparse
import glob
import json
import math
import os
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--blocks")
ap.add_argument("--write", action="store_true")
ap.add_argument("--pack")
ap.add_argument("--require-pass", action="store_true")
A = ap.parse_args()
PROJ = {"w1": "gate", "w3": "up", "w2": "down"}


def check_dir(d):
    recs, meta = {}, {}
    for j in sorted(glob.glob(os.path.join(d, "e*-*.json"))):
        b = json.load(open(j))
        meta.setdefault("bpw", b.get("bpw"))
        meta.setdefault("bpw_proj", b.get("bpw_proj"))   # task 7: per-projection rates
        meta.setdefault("layer", b.get("layer"))
        meta["heldout_rows"] = b.get("heldout_rows")
        for e, c in (b.get("checks") or {}).items():
            recs[int(e)] = c
    bpw = float(meta.get("bpw") or 0)
    bad, rows = [], []
    for e in range(384):
        c = recs.get(e)
        if c is None:
            bad.append((e, "no check record"))
            continue
        mk = c.get("mul1_K") or [3.0, 3.0, 3.0]
        for p in ("w1", "w3", "w2", "expert"):
            a, m = c["a4nx"][p], c["mul1"][p]
            vals = [a["err"], a["gain_out"], m["err"], m["gain_out"]]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
                bad.append((e, f"{p}: non-finite"))
                continue
            k_m = max(mk) if p == "expert" else mk[("w1", "w3", "w2").index(p)]
            bp = meta.get("bpw_proj") or [bpw] * 3
            b_p = min(bp) if p == "expert" else bp[("w1", "w3", "w2").index(p)]
            f = 1.5 if b_p >= k_m else 2.0
            if a["err"] > f * m["err"] + 0.02:
                bad.append((e, f"{p}: err {a['err']:.4f} > {f} x mul1 {m['err']:.4f} + 0.02"))
            if not 0.80 <= a["gain_out"] <= 1.05:
                bad.append((e, f"{p}: gain {a['gain_out']:.4f} outside [0.80, 1.05]"))
            rows.append((e, p, a["err"], m["err"], a["gain_out"], m["gain_out"], c.get("routed_rows")))
    summ = {}
    for p in ("w1", "w3", "w2", "expert"):
        r = [x for x in rows if x[1] == p]
        if not r:
            continue
        summ[PROJ.get(p, p)] = {
            "err_a4nx_median": statistics.median(x[2] for x in r), "err_mul1_median": statistics.median(x[3] for x in r),
            "gain_a4nx_median": statistics.median(x[4] for x in r), "gain_mul1_median": statistics.median(x[5] for x in r),
            "gain_a4nx_min": min(x[4] for x in r)}
    ratios = [(x[0], x[1], x[2] / x[3]) for x in rows if x[3] > 0 and x[1] != "expert"]
    out = []
    if ratios:
        med = statistics.median(r[2] for r in ratios)
        mad = statistics.median(abs(r[2] - med) for r in ratios) or 1e-9
        out = [(e, PROJ[p], round(q, 3)) for e, p, q in ratios if q > med + 6 * mad]
    rr = sorted(c.get("routed_rows", 0) for c in recs.values())
    res = {"layer": meta.get("layer"), "bpw": bpw, "bpw_proj": meta.get("bpw_proj"), "experts_checked": len(recs), "heldout_rows": meta.get("heldout_rows"),
           "per_projection": summ, "bad_experts": bad[:50], "n_bad": len(bad), "outliers": sorted(out, key=lambda r: -r[2])[:50], "n_outliers": len(out),
           "outlier_rule": "err ratio A4NX / mul1 > median + 6 MAD" + (f" = {med + 6 * mad:.4f} (median {med:.4f})" if ratios else ""),
           "routed_rows": {"min": rr[0] if rr else None, "median": rr[len(rr) // 2] if rr else None,
                           "under_64": sum(1 for x in rr if x < 64)},
           "verdict": "PASS" if not bad and len(recs) == 384 else "FAIL"}
    return res


if A.blocks:
    r = check_dir(A.blocks)
    print(json.dumps(r, indent=1)[:4000])
    if A.write:
        json.dump(r, open(os.path.join(A.blocks, "CHECK.json"), "w"), indent=1)
    sys.exit(0 if r["verdict"] == "PASS" else 1)
if A.pack:
    hy = os.path.join(A.pack, "DeepSeek-V4.1-Flash-1017-hybrid")
    ok = True
    for f in sorted(glob.glob(os.path.join(hy, "a4nx-L*.safetensors"))):
        shard = os.path.realpath(f)
        man = json.load(open(shard + ".json"))
        # addendum 2: his released layers carry "check_json" (encode/check_external.py: sampled experts, his-only rules)
        chk = man.get("check_json") or os.path.join(man.get("blocks_dir", ""), "CHECK.json")
        cj = json.load(open(chk)) if os.path.exists(chk) else {}
        v = cj.get("verdict") or (cj.get("summary") or {}).get("verdict") or "missing"
        print(f"{os.path.basename(f)}: {os.path.basename(shard)} check {v}")
        ok &= v == "PASS" and not man.get("fixture")
    sys.exit(0 if ok or not A.require_pass else 1)
