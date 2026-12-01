#!/usr/bin/env python3
"""a4nx_encode_real.py - encode one DeepSeek V4.1 Flash layer's routed experts to A4NX with REAL Hessians, resumable,
with the offline checks of addendum 1 (lessons 2, 4, 9) next to today's mul1 tensors of the same layer.

  source    layer L's original MXFP4 experts (dequantized exactly to bf16), never an already-quantized copy
  Hessians  from the CMP capture (A4NX-CAPTURE-WINDOW.sh): gate/up share H_L (sum x^T x of the MoE input over all
            calibration tokens: every expert sees every token, as the stock pack's converter did); down per expert:
            a^T a over the captured rows (every 8th token), a = swiglu_limit10(x W1, x W3) with the ORIGINAL weights
  encoder   his quantize_exl3_batch as his convert.py calls it: one shared H object per layer for all gate/up (groups of
            at most 32,768 columns), downs stacked 16 at a time with their own H; seed = the layer for every tensor
            (convert.py: seed = module index); q4n with L = 32 - KV; output scales always (as the stock pack);
            EXL3_Q4N_BEAM 128 / EXL3_Q4N_SCALE_BEAM 16; Q4N_DETERMINISTIC=1 (repeatable beam, v100/patches/q4n_det.py)
  resume    one file pair per block of 16 experts (.safetensors, then .json last); a rerun skips finished blocks; seeds
            and the shared su do not depend on which block a run starts with, so a resumed layer is bit-identical
  checks    on HELD-OUT rows (X_L??_ho.npy, rows the encoder never saw), per expert and projection, for A4NX and for
            today's mul1 tensors of the layer (--stock): relative output error, output gain <XQ, XW> / |XW|^2,
            source-aligned gain sum(h Q W) / sum(h W^2) (h = diag of the projection's Hessian), and the same for the
            whole expert output y = swiglu(x W1, x W3) W2. Plumbing and outlier detection only: matrix numbers do not
            predict KL (lesson 1) and are not reported as a gain or a loss.

    python3 a4nx_encode_real.py --src shard --layer 24 --cap capdir --bpw 3.0 --out outdir [--stock stockshard...]
        [--first 0 --last 384] [--deadline-s N]
"""
import argparse, hashlib, json, math, os, struct, sys, time
import numpy as np

HIDDEN, INTER, EXPERTS, LIMIT, BLOCK, GROUP_COLS = 5120, 2304, 384, 10.0, 16, 32768
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def log(*a):
    print(f"[{time.strftime('%T')}]", *a, flush=True)


class RawST:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n)); self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, key):
        h = self.hdr[key]; a, b = h["data_offsets"]
        return np.asarray(self.mm[self.base + a:self.base + b]), h


def mxfp4(st, L, e, w):
    """[out, in] float32 of layers.L.ffn.experts.e.w? from I8 nibbles + E8M0 block-32 scales."""
    q, hq = st.raw(f"layers.{L}.ffn.experts.{e}.{w}.weight")
    s, hs = st.raw(f"layers.{L}.ffn.experts.{e}.{w}.scale")
    rows = hq["shape"][0]
    q = q.reshape(rows, -1)
    codes = np.empty((rows, q.shape[1] * 2), np.uint8)
    codes[:, 0::2] = q & 15; codes[:, 1::2] = q >> 4
    sc = np.ldexp(1.0, s.reshape(rows, -1).astype(np.int32) - 127).astype(np.float32)
    return E2M1[codes] * np.repeat(sc, 32, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--cap", required=True); ap.add_argument("--bpw", type=float, required=True)
    ap.add_argument("--bpw-down", type=float, default=None, help="task 7: down projection rate (default: --bpw)")
    ap.add_argument("--out", required=True); ap.add_argument("--stock", nargs="*", default=[])
    ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=EXPERTS)
    ap.add_argument("--deadline-s", type=float, default=1e9)
    ap.add_argument("--exl3-root", default="/w/src/exllamav3-a4nx")
    ap.add_argument("--check-rows", type=int, default=0, help="limit held-out rows (0 = all)")
    a = ap.parse_args()
    t_start = time.time()
    os.environ.setdefault("EXL3_Q4N_BEAM", "128"); os.environ.setdefault("EXL3_Q4N_SCALE_BEAM", "16")
    os.environ.setdefault("Q4N_DETERMINISTIC", "1")
    import torch
    import exllamav3_ext as ext
    if not hasattr(ext, "silu_mul"):   # the sm_70 encoder subset: names his package reads at import only
        ext.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else \
            (lambda *x, **k: (_ for _ in ()).throw(NotImplementedError(f"exllamav3_ext.{n} not in the sm_70 subset")))
    import exllamav3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch, preapply_had_l_, preapply_had_r_, had_k, had_n
    from exllamav3.modules.quant.exl3_lib import q4n_codec
    assert os.path.dirname(exllamav3.__file__).startswith(a.exl3_root) and ext.__file__.startswith(a.exl3_root)
    dev = torch.device("cuda", 0); torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    L = a.layer; Lq = q4n_codec.x_state_bits(a.bpw)
    bpw_d = a.bpw if a.bpw_down is None else a.bpw_down; Lq_d = q4n_codec.x_state_bits(bpw_d)   # task 7
    tag = f"{a.bpw}" if bpw_d == a.bpw else f"{a.bpw}d{bpw_d}"
    od = os.path.join(a.out, f"L{L:02d}-{tag}"); os.makedirs(od, exist_ok=True)
    st = RawST(a.src)
    assert f"layers.{L}.ffn.experts.0.w1.weight" in st.hdr, f"{a.src} does not hold layer {L}"
    # ---- capture
    Hc = torch.load(os.path.join(a.cap, f"H_L{L:02d}.pt"))
    X = torch.from_numpy(np.load(os.path.join(a.cap, f"X_L{L:02d}.npy"))).to(dev)                 # fp16 rows
    Xh = torch.from_numpy(np.load(os.path.join(a.cap, f"X_L{L:02d}_ho.npy"))).to(dev).float()    # held-out
    if a.check_rows:
        Xh = Xh[:a.check_rows]
    Hgu = Hc["H"].to(dev).float(); count = int(Hc["count"])
    h_gu = (Hgu.diagonal() / count).clone()           # importance of each input channel (gate / up)
    rr = Hc.get("routed_rows")
    H_shared = {"H": Hgu, "count": count, "finalized": False, "num_total": count,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev, "first_key": f"L{L}.gate_up"}
    stock = {}
    for f in a.stock:
        s2 = RawST(f)
        for k in s2.hdr:
            if k.startswith(f"layers.{L}.ffn.experts."):
                stock[k] = s2
    log(f"layer {L} bpw {a.bpw}: capture {count} tokens, {X.shape[0]} rows, {Xh.shape[0]} held-out rows; stock tensors "
        f"{len(stock)}; experts {a.first}-{a.last - 1}")

    def qa(down=False):
        return {"seed": L, "K": bpw_d if down else a.bpw, "devices": [0], "device_ratios": None,
                "apply_out_scales": True, "q4n": True, "q4n_L": Lq_d if down else Lq}

    def swiglu(g, u):
        return torch.nn.functional.silu(g.clamp(max=LIMIT)) * u.clamp(-LIMIT, LIMIT)

    def stock_w(e, w):   # today's tensor of expert e, projection w (w1 / w3 / w2) -> [in, out] float
        k = f"layers.{L}.ffn.experts.{e}.{w}."
        if k + "trellis" not in stock:
            return None
        s2 = stock[k + "trellis"]
        t = {}
        for n in ("trellis", "suh", "svh"):
            r, h = s2.raw(k + n)
            dt = {"I16": np.int16, "F16": np.float16, "BF16": np.uint16, "F32": np.float32}[h["dtype"]]
            t[n] = torch.from_numpy(r.view(dt).reshape(h["shape"]).copy())
        K = t["trellis"].shape[-1] / 16
        mul1 = (k + "mul1") in s2.hdr
        mcg = (k + "mcg") in s2.hdr
        w_ = torch.empty((t["trellis"].shape[0] * 16, t["trellis"].shape[1] * 16), dtype=torch.half, device=dev)
        ext.reconstruct(w_, t["trellis"].to(dev), K, mcg, mul1)
        w_ = w_.float()
        w_ = preapply_had_l_(w_, had_k); w_ *= t["suh"].to(dev).float().view(-1, 1)
        w_ = preapply_had_r_(w_, had_n); w_ *= t["svh"].to(dev).float().view(1, -1)
        return w_, K

    def metrics(Xp, Q, W, h):
        yw = Xp @ W; yq = Xp @ Q
        return {"err": float((yq - yw).norm() / yw.norm()), "gain_out": float((yq * yw).sum() / (yw * yw).sum()),
                "gain_src": float((h.view(-1, 1) * Q * W).sum() / (h.view(-1, 1) * W * W).sum())}

    done_blocks = 0
    for b0 in range(a.first - a.first % BLOCK, a.last, BLOCK):
        es = [e for e in range(b0, min(b0 + BLOCK, a.last)) if e >= a.first]
        base = os.path.join(od, f"e{es[0]:03d}-{es[-1]:03d}")
        if os.path.exists(base + ".json"):
            log(f"skip experts {es[0]}-{es[-1]} (done)"); continue
        if done_blocks and time.time() + last_s > t_start + a.deadline_s:
            log("deadline: stopping before experts", es[0]); break
        t0 = time.time()
        W = {e: {w: torch.from_numpy(mxfp4(st, L, e, w).T.copy()) for w in ("w1", "w3", "w2")} for e in es}  # [in,out]
        t1 = time.time()
        outs, proxy = {}, {}
        # gate / up: one shared Hessian object for the layer, groups of <= 32,768 columns (convert.py's grouping)
        gu = [(e, w) for e in es for w in ("w1", "w3")]
        per = max(1, GROUP_COLS // INTER)
        for i in range(0, len(gu), per):
            grp = gu[i:i + per]
            r = quantize_exl3_batch([W[e][w].to(torch.bfloat16) for e, w in grp], [H_shared] * len(grp), [qa() for _ in grp])
            for (e, w), (p, o) in zip(grp, r):
                outs[(e, w)], proxy[(e, w)] = o, float(p)
        torch.cuda.synchronize(); t2 = time.time()
        # down: per-expert Hessian from the captured rows through the ORIGINAL gate / up
        Hd, hd = {}, {}
        for e in es:
            w1, w3 = W[e]["w1"].to(dev), W[e]["w3"].to(dev)
            Hm = torch.zeros(INTER, INTER, device=dev)
            for c in range(0, X.shape[0], 8192):
                xc = X[c:c + 8192].float()
                act = swiglu(xc @ w1, xc @ w3)
                Hm.addmm_(act.T, act)
            Hd[e] = {"H": Hm, "count": X.shape[0], "finalized": False, "num_total": X.shape[0],
                     "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev, "first_key": f"L{L}.e{e}.w2"}
            hd[e] = (Hm.diagonal() / X.shape[0]).clone()
            del w1, w3
        r = quantize_exl3_batch([W[e]["w2"].to(torch.bfloat16) for e in es], [Hd[e] for e in es], [qa(down=True) for _ in es])
        for e, (p, o) in zip(es, r):
            outs[(e, "w2")], proxy[(e, "w2")] = o, float(p)
        del Hd
        torch.cuda.synchronize(); t3 = time.time()
        # write the block: the stock pack's key names, A4NX marker in place of mul1
        tensors, digests = {}, {}
        for (e, w), o in sorted(outs.items()):
            hh = hashlib.sha256()
            for n, t in o.items():
                if n.startswith("_") or not isinstance(t, torch.Tensor):
                    continue
                tensors[f"layers.{L}.ffn.experts.{e}.{w}.{n}"] = t.detach().cpu().contiguous()
                if n in ("trellis", "suh", "svh"):
                    hh.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            digests[f"{e}.{w}"] = hh.hexdigest()[:16]
        from safetensors.torch import save_file
        save_file(tensors, base + ".safetensors.tmp", metadata={"format": "pt", "a4nx_ds41": f"L{L} bpw {tag}"})
        os.replace(base + ".safetensors.tmp", base + ".safetensors")
        # held-out checks, A4NX and today's tensors
        chk = {}
        for e in es:
            c = {}
            Wo = {w: W[e][w].to(dev) for w in ("w1", "w3", "w2")}
            Q = {w: q4n_codec.reconstruct(outs[(e, w)]["trellis"].to(dev), outs[(e, w)]["suh"].to(dev),
                                          outs[(e, w)]["svh"].to(dev), extended=True) for w in ("w1", "w3", "w2")}
            S = {w: stock_w(e, w) for w in ("w1", "w3", "w2")}
            A = swiglu(Xh @ Wo["w1"], Xh @ Wo["w3"])
            y = A @ Wo["w2"]
            for tag, M in (("a4nx", Q), ("mul1", {w: (S[w][0] if S[w] else None) for w in S})):
                if any(v is None for v in M.values()):
                    continue
                c[tag] = {"w1": metrics(Xh, M["w1"], Wo["w1"], h_gu), "w3": metrics(Xh, M["w3"], Wo["w3"], h_gu),
                          "w2": metrics(A, M["w2"], Wo["w2"], hd[e])}
                yq = swiglu(Xh @ M["w1"], Xh @ M["w3"]) @ M["w2"]
                c[tag]["expert"] = {"err": float((yq - y).norm() / y.norm()), "gain_out": float((yq * y).sum() / (y * y).sum())}
            if S["w1"]:
                c["mul1_K"] = [S[w][1] for w in ("w1", "w3", "w2")]
            c["proxy_err"] = [proxy[(e, w)] for w in ("w1", "w3", "w2")]
            c["routed_rows"] = int(rr[e]) if rr is not None else None
            chk[str(e)] = c
            del Wo, Q, S, A, y
        t4 = time.time()
        last_s = t4 - t0
        meta = {"layer": L, "bpw": a.bpw, "bpw_proj": [a.bpw, a.bpw, bpw_d], "experts": [es[0], es[-1]], "device": torch.cuda.get_device_name(dev),
                "times_s": {"load": t1 - t0, "gate_up": t2 - t1, "down": t3 - t2, "checks": t4 - t3},
                "s_per_expert": (t3 - t1) / len(es), "sha256_16": digests, "checks": chk,
                "env": {k: os.environ.get(k) for k in ("EXL3_Q4N_BEAM", "EXL3_Q4N_SCALE_BEAM", "Q4N_DETERMINISTIC", "Q4N_ARCH")},
                "heldout_rows": int(Xh.shape[0]), "capture_tokens": count}
        with open(base + ".json.tmp", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(base + ".json.tmp", base + ".json")
        e0c = chk[str(es[0])]
        log(f"experts {es[0]}-{es[-1]}: {meta['s_per_expert']:.2f} s/expert (gate/up {t2 - t1:.0f} s, down {t3 - t2:.0f} s, "
            f"checks {t4 - t3:.0f} s); expert {es[0]} held-out err a4nx {e0c['a4nx']['expert']['err']:.4f} gain "
            f"{e0c['a4nx']['expert']['gain_out']:.4f}" + (f" | mul1 err {e0c['mul1']['expert']['err']:.4f} gain "
                                                         f"{e0c['mul1']['expert']['gain_out']:.4f}" if "mul1" in e0c else ""))
        del W, outs, tensors
        torch.cuda.empty_cache()
        done_blocks += 1
    log(f"done: {done_blocks} blocks in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
