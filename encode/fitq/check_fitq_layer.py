#!/usr/bin/env python3
"""check_fitq_layer.py - Offline plumbing gate for encoded FITQ 1.0 SyAv layer blocks.

Reads blocks/L<LL>-fitq-<tag>/e*-*.json and checks:
  - all 384 experts present with finite proxy / held-out metrics
  - round-trip pack->unpack decode max relative error < 1e-3 on every block
  - held-out gain_out in [0.80, 1.05] for every projection and whole expert (when held-out X was provided)
  - optional side-by-side comparison vs Matt's published A4NX CHECK.json for that layer!

Writes CHECK.json with verdict PASS / FAIL.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--ref-a4nx-check", default=None, help="optional A4NX CHECK.json for side-by-side comparison")
    ap.add_argument("--write", action="store_true")
    A = ap.parse_args()

    files = sorted(glob.glob(os.path.join(A.blocks, "e*-*.json")))
    if not files:
        sys.exit(f"no block JSONs found in {A.blocks}")

    stats_all: dict[int, dict] = {}
    checks_all: dict[int, dict] = {}
    rt_max = 0.0
    meta: dict = {}
    bad: list[tuple] = []

    for jf in files:
        b = json.load(open(jf))
        meta.setdefault("layer", b.get("layer"))
        meta.setdefault("code_gu", b.get("code_gu"))
        meta.setdefault("code_down", b.get("code_down"))
        meta.setdefault("effort", b.get("effort"))
        meta.setdefault("tag", b.get("tag"))
        meta["heldout_rows"] = b.get("heldout_rows", 0)
        rt = b.get("rt_decode_max_rel")
        if rt is None or not math.isfinite(rt) or rt > 1e-3:
            bad.append((os.path.basename(jf), f"bad rt_decode_max_rel={rt}"))
        else:
            rt_max = max(rt_max, float(rt))
        for e_str, st in (b.get("stats") or {}).items():
            stats_all[int(e_str)] = st
        for e_str, ch in (b.get("checks") or {}).items():
            checks_all[int(e_str)] = ch

    for e in range(384):
        st = stats_all.get(e)
        if st is None:
            bad.append((e, "missing stats"))
            continue
        for k in ("proxy_gu", "proxy_dn", "proxy2_gu", "proxy2_dn"):
            v = st.get(k)
            if v is None or not math.isfinite(v) or v < 0:
                bad.append((e, f"non-finite {k}={v}"))
        ch = checks_all.get(e)
        if meta.get("heldout_rows", 0) > 0:
            if ch is None:
                bad.append((e, "missing heldout check"))
                continue
            for p in ("w1", "w3", "w2", "expert"):
                err, gain = ch[p]["err"], ch[p]["gain_out"]
                if not (math.isfinite(err) and math.isfinite(gain)):
                    bad.append((e, f"{p} non-finite"))
                elif not (0.80 <= gain <= 1.05):
                    bad.append((e, f"{p} gain_out={gain:.4f} outside [0.80, 1.05]"))
                elif err > 0.60:
                    bad.append((e, f"{p} err={err:.4f} > 0.60 (broken encode)"))

    summary: dict = {}
    if checks_all:
        for p, label in (("w1", "gate"), ("w3", "up"), ("w2", "down"), ("expert", "expert")):
            errs = [c[p]["err"] for c in checks_all.values()]
            gains = [c[p]["gain_out"] for c in checks_all.values()]
            summary[label] = {
                "err_fitq_median": round(statistics.median(errs), 5),
                "gain_fitq_median": round(statistics.median(gains), 5),
                "gain_fitq_min": round(min(gains), 5),
            }
        if A.ref_a4nx_check and os.path.exists(A.ref_a4nx_check):
            ref = json.load(open(A.ref_a4nx_check)).get("per_projection") or {}
            for label in ("gate", "up", "down", "expert"):
                if label in ref and label in summary:
                    a4 = ref[label].get("err_a4nx_median")
                    if a4:
                        summary[label]["err_a4nx_median"] = round(float(a4), 5)
                        summary[label]["delta_vs_a4nx_pct"] = round(
                            100.0 * (summary[label]["err_fitq_median"] - a4) / a4, 2
                        )

    res = {
        **meta,
        "experts_checked": len(stats_all),
        "rt_decode_max_rel": rt_max,
        "per_projection": summary,
        "n_bad": len(bad),
        "bad_samples": bad[:30],
        "verdict": "PASS" if (not bad and len(stats_all) == 384) else "FAIL",
    }
    print(json.dumps(res, indent=1))
    if A.write:
        with open(os.path.join(A.blocks, "CHECK.json"), "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
