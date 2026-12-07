#!/usr/bin/env python3
"""capture_hin_pilot.py - Fast forward-only routed-expert call capture on DeepSeek-V4.1-Flash.

Runs one forward pass over `calib-v2` (default 256 rows = 524,288 tokens, sharded --shard K/N
across 3 CMP 170HX GPUs in ~7 minutes total), using official `DeepSeekV41Arch` + `ple_cache`
(Engram stays on host) + `experts_grouped_forward` (F.grouped_mm BF16 Tensor Cores).

Saves per-layer streaming call chunks of `--chunk-rows` (default 8 rows = 16,384 tokens, ~170 MB)
containing `(x_bf16 [T, 5120], idx_i16 [T, 6], w_bf16 [T, 6])` to:
  <out>/L<LL>/s<shard>_c<chunk:04d>.pt
so both serv CMP workers and v100 32GB/31GB-RAM workers stream them with < 0.5 GiB host RAM!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.environ.get("FITQ_ROOT", "/fitq"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="full-precision symlink DS4.1 checkpoint dir")
    ap.add_argument("--text", required=True, help="sampletext calib dir (tokens.pt + manifest.json)")
    ap.add_argument("--out", required=True, help="output root dir (writes L<LL>/s<K>_c<####>.pt)")
    ap.add_argument("--layers", default="22,27,36,37,38,39", help="comma-separated target MoE layers to capture")
    ap.add_argument("--rows", type=int, default=256, help="total calibration rows across all shards (default 256 = 524K tok)")
    ap.add_argument("--shard", default="0/1", help="0-based K/N shard (e.g. 0/3, 1/3, 2/3)")
    ap.add_argument("--chunk-rows", type=int, default=8, help="rows packed per saved call chunk (default 8 = 16384 tok)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only validation of model/calib/shard math (zero GPU)")
    return ap.parse_args()


@torch.no_grad()
def main() -> None:
    A = parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    target_layers = sorted({int(x) for x in A.layers.split(",") if x.strip()})
    assert target_layers, "no --layers specified"
    max_layer = max(target_layers)
    k_sh, n_sh = (int(x) for x in A.shard.split("/"))
    assert 0 <= k_sh < n_sh, f"invalid --shard {A.shard}"

    from fitq.convert import hout
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch

    ids_all, text_meta = hout.text_rows(A.text, None, A.model, A.rows, None, None)
    r0 = k_sh * A.rows // n_sh
    r1 = (k_sh + 1) * A.rows // n_sh
    ids = ids_all[r0:r1].contiguous()
    n_rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
    log(f"shard {k_sh}/{n_sh}: rows [{r0}, {r1}) ({n_rows}x{seq_len} = {n_rows * seq_len} tok), targets={target_layers}, max_layer={max_layer}")

    if A.dry_run:
        from fitq.convert.ckpt import Checkpoint
        from fitq.convert.settings import for_model
        st = for_model(A.model)
        ck = Checkpoint(A.model)
        assert max_layer < 40 and all(ck.has(f"layers.{L}.ffn.gate.weight") for L in target_layers)
        est_gb_layer = (A.rows * seq_len * (5120 * 2 + 6 * 2 + 6 * 2)) / (1024 ** 3)
        log(f"DRY_RUN_OK: settings={st.name}, text={text_meta['text_id']}, est={est_gb_layer:.2f} GiB/layer ({est_gb_layer * len(target_layers):.1f} GiB total)")
        return

    out_root = Path(A.out)
    for L in target_layers:
        (out_root / f"L{L:02d}").mkdir(parents=True, exist_ok=True)

    # Check if this shard is already completely done
    done_path = out_root / f"shard_{k_sh}_of_{n_sh}.done.json"
    if done_path.is_file():
        meta = json.loads(done_path.read_text())
        if meta.get("rows") == A.rows and meta.get("layers") == target_layers:
            log(f"shard {k_sh}/{n_sh} already complete ({done_path}); skipping.")
            return

    arch = DeepSeekV41Arch(A.model, device=A.device, dtype=torch.bfloat16)
    # Keep per-row carry streams on host RAM (~90.7 MB/row -> ~7.7 GiB for 85 rows; 0 disk I/O!)
    log(f"embedding {n_rows} rows (carry width W={arch.W}, host RAM ~{n_rows * seq_len * arch.W * 2 / 2**30:.2f} GiB)...")
    states: list[torch.Tensor] = []
    for i in range(n_rows):
        x0 = arch.embed(ids[i : i + 1])
        states.append(x0.cpu())
    del x0
    torch.cuda.empty_cache()

    layer_stats: dict[str, dict] = {}
    with arch.ple_cache(range(max_layer + 1), ids):
        log("Engram host ple_cache populated for layers <= max_layer")
        for l in range(max_layer + 1):
            tl = time.time()
            layer = arch.build_layer(l)
            # Use fast F.grouped_mm BF16 TC for routed experts (identical math to hout --experts grouped_seq)
            hout._set_experts(arch, layer, "grouped_seq")

            capture_on = l in target_layers
            buf_x: list[torch.Tensor] = []
            buf_idx: list[torch.Tensor] = []
            buf_w: list[torch.Tensor] = []
            chunk_idx = 0
            tok_total = 0
            counts = torch.zeros(384, dtype=torch.long)

            def flush_chunk() -> None:
                nonlocal chunk_idx
                if not buf_x:
                    return
                xc = torch.cat(buf_x, dim=0).contiguous()
                ic = torch.cat(buf_idx, dim=0).contiguous()
                wc = torch.cat(buf_w, dim=0).contiguous()
                assert torch.isfinite(xc).all() and torch.isfinite(wc).all(), f"L{l} non-finite activation/weight!"
                assert int(ic.min()) >= 0 and int(ic.max()) < 384, f"L{l} bad expert index range"
                p = out_root / f"L{l:02d}" / f"s{k_sh}_c{chunk_idx:04d}.pt"
                tmp = p.with_suffix(".pt.tmp")
                torch.save((xc, ic, wc), tmp)
                os.replace(tmp, p)
                buf_x.clear()
                buf_idx.clear()
                buf_w.clear()
                chunk_idx += 1

            orig_fwd = None
            if capture_on:
                ex = layer.ffn.experts
                orig_fwd = ex.forward

                def rec_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw):
                    nonlocal tok_total
                    xc = hidden_states.detach().to(torch.bfloat16).cpu()
                    ic = top_k_index.detach().to(torch.int16).cpu()
                    wc = top_k_weights.detach().to(torch.bfloat16).cpu()
                    buf_x.append(xc)
                    buf_idx.append(ic)
                    buf_w.append(wc)
                    tok_total += int(xc.shape[0])
                    counts.add_(torch.bincount(ic.reshape(-1).long(), minlength=384)[:384])
                    return orig_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)

                ex.forward = rec_fwd

            for i in range(n_rows):
                xi = states[i].to(A.device, non_blocking=True)
                yi = arch.run_layer(layer, l, xi, ids=ids[i : i + 1])
                states[i] = yi.cpu()
                if capture_on and len(buf_x) >= A.chunk_rows:
                    flush_chunk()

            if capture_on:
                flush_chunk()
                layer.ffn.experts.forward = orig_fwd
                layer_stats[f"L{l:02d}"] = {
                    "chunks": chunk_idx,
                    "tokens": tok_total,
                    "min_expert_tok": int(counts.min()),
                    "median_expert_tok": int(counts.median()),
                    "max_expert_tok": int(counts.max()),
                }
                log(
                    f"layer {l:02d} [CAPTURED]: {chunk_idx} chunks, {tok_total} tok, "
                    f"per-expert min/med/max={int(counts.min())}/{int(counts.median())}/{int(counts.max())} "
                    f"({time.time() - tl:.1f}s)"
                )
            else:
                log(f"layer {l:02d} forwarded ({time.time() - tl:.1f}s)")

            if hasattr(layer, "ffn") and hasattr(layer.ffn, "experts"):
                layer.ffn.experts.forward = None
                layer.ffn.gate.forward = None
            del layer
            gc.collect()
            torch.cuda.empty_cache()

    done_tmp = done_path.with_suffix(".json.tmp")
    done_tmp.write_text(json.dumps({
        "shard": A.shard,
        "rows": A.rows,
        "row_range": [r0, r1],
        "seq_len": seq_len,
        "layers": target_layers,
        "chunk_rows": A.chunk_rows,
        "stats": layer_stats,
        "seconds": round(time.time() - t0, 1),
    }, indent=1))
    os.replace(done_tmp, done_path)
    log(f"SHARD {A.shard} DONE in {time.time() - t0:.1f}s -> {done_path}")


if __name__ == "__main__":
    main()
