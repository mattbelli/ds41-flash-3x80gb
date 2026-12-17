#!/usr/bin/env python3
"""CPU-only bit-exact verification of FITQ 1.0 sm_80 kernel math against
Morrowmake's normative FORMAT.md / fitq-upstream reference decoder.

Verifies:
  1. All 7 FITQ 1.0 code types (t2, t2p5, t3, t3p5, t4, t5, t6):
     - All-zero invariant (every decoded byte == 0)
     - Normative FORMAT.md §6.8 xorshift32 test vector streams (exact `sum` & `check`)
     - 100 random 16x16 tiles against fitq_codec.decode_rings
     - Both Python lane simulation AND direct g++ compilation of the exact
       TileDecoder logic from csrc/fitq_codec.cuh (when g++ is installed).
  2. Sylvester Hadamard rot_in in {128, 256, 512, 1024} lane/warp/smem mapping
     of gate_up_operand against dense Sylvester H_b (and H_1024 = H_128 x H_8).
  3. Full INT8 u8 x s8 GEMM (both per-row i8 and per-128-block i8b) with
     copysign(fp16(s_row), out_signs), custom per-record fp32 `unit`, and H128
     inverse output rotation against dense FP32 reference across all 7 codes.
  4. WorkspacePlan overlap-safety & 16-byte alignment across all served shapes.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_FITQ_READER_ENV = os.environ.get("FITQ_READER", "").strip()
FITQ_READER = Path(_FITQ_READER_ENV) if _FITQ_READER_ENV else None
FORMAT_MD = (FITQ_READER.parent / "FORMAT.md") if FITQ_READER is not None else None
if FITQ_READER is not None and FITQ_READER.is_dir():
    sys.path.insert(0, str(FITQ_READER))
    from fitq_codec import CODE_TYPES, decode_rings  # type: ignore  # noqa: E402
else:
    CODE_TYPES = None
    decode_rings = None

K_SYAV = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Embedded FORMAT.md §6.1 / §6.7 constants so the test also works standalone.
SPECS = {
    "t2": dict(
        split=False, L=32, kS=8, W=16, bits_x2=4, centre=32347.0 / 256.0,
        unit=0.01878814958035946,
    ),
    "t2p5": dict(
        split=False, L=32, kS=10, W=20, bits_x2=5, centre=32347.0 / 256.0,
        unit=0.020539404824376106,
    ),
    "t3": dict(
        split=False, L=32, kS=12, W=24, bits_x2=6, centre=32347.0 / 256.0,
        unit=0.02089974470436573,
    ),
    "t3p5": dict(
        split=True, q2=True, L=24, kSC=6, WC=12, f=2, sc=1, delta=4, W=28,
        bits_x2=7, centre=21.0, unit=0.14546477794647217,
    ),
    "t4": dict(
        split=True, q2=False, L=32, kSC=8, WC=16, f=2, sc=1, delta=4, W=32,
        bits_x2=8, centre=28.5, unit=0.12019883841276169,
    ),
    "t5": dict(
        split=True, q2=False, L=32, kSC=8, WC=16, f=3, sc=4, delta=7, W=40,
        bits_x2=10, centre=114.5, unit=0.033017490059137344,
    ),
    "t6": dict(
        split=True, q2=False, L=32, kSC=8, WC=16, f=4, sc=4, delta=3, W=48,
        bits_x2=12, centre=112.5, unit=0.036778420209884644,
    ),
}

MASK32 = 0xFFFFFFFF


def funnelshift_l(lo: int, hi: int, shift: int) -> int:
    shift &= 31
    if shift == 0:
        return hi & MASK32
    return ((((hi & MASK32) << 32) | (lo & MASK32)) << shift >> 32) & MASK32


def xorshift32_words(count: int) -> np.ndarray:
    x = 0x12345678
    out = np.empty(count, dtype=np.uint32)
    for i in range(count):
        x ^= (x << 13) & MASK32
        x ^= (x >> 17) & MASK32
        x ^= (x << 5) & MASK32
        out[i] = x
    return out


def decode_tile_ref_py(name: str, w: np.ndarray) -> np.ndarray:
    """Direct normative FORMAT.md §6.6 reference decoder."""
    sp = SPECS[name]
    w_list = [int(v) for v in w]

    def bit(B: int, pos: int) -> int:
        pos %= B
        return (w_list[pos >> 5] >> (31 - (pos & 31))) & 1

    def window(B: int, end: int, L: int) -> int:
        s = 0
        for i in range(L):
            s = (s << 1) | bit(B, end - L + i)
        return s

    q = np.empty(256, dtype=np.uint8)
    for t in range(64):
        if not sp["split"]:
            x = window(64 * sp["kS"], (t + 1) * sp["kS"], 32)
            r1 = (x * K_SYAV[t & 3]) & MASK32
            r = (((r1 & 0x87878787) * 0x11) + r1) & MASK32
        else:
            x = window(64 * sp["kSC"], (t + 1) * sp["kSC"], sp["L"])
            a = (x * FITQ_K0[t & 3]) & MASK32
            if sp["q2"]:
                cv = ((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)) & MASK32
            else:
                b = (x * FITQ_K1[t & 3]) & MASK32
                cv = (
                    (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)
                ) & MASK32
            wf = w_list[sp["WC"] :]
            f = sp["f"]
            if f == 2:
                fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303
            elif f == 3:
                g, s = t >> 3, t & 7
                if s < 6:
                    fv = (wf[3 * g + (s >> 1)] >> (3 * (s & 1))) & 0x07070707
                elif s == 6:
                    fv = ((wf[3 * g] >> 6) & 0x03030303) | (
                        (wf[3 * g + 1] >> 4) & 0x04040404
                    )
                else:
                    fv = ((wf[3 * g + 1] >> 7) & 0x01010101) | (
                        (wf[3 * g + 2] >> 5) & 0x06060606
                    )
            else:
                fv = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F
            r = (sp["sc"] * cv + sp["delta"] * fv) & MASK32
        for v in range(4):
            q[4 * t + v] = (r >> (8 * v)) & 0xFF
    return q.reshape(16, 16)


def decode_tile_lane_sim(name: str, w: np.ndarray) -> np.ndarray:
    """Exact lane-by-lane simulation of csrc/fitq_codec.cuh TileDecoder."""
    sp = SPECS[name]
    assert len(w) == sp["W"]
    out = np.zeros((16, 16), dtype=np.uint8)
    for lane in range(32):
        g = lane >> 2
        ph = lane & 3
        if not sp["split"]:
            kS, kW = sp["kS"], sp["W"]
            kB, kHalf = 64 * kS, kW >> 1
            b0_raw = (lane + 1) * kS - 32
            b0 = b0_raw + kB if b0_raw < 0 else b0_raw
            w0 = b0 >> 5
            w1 = w0 + 1 if w0 + 1 < kW else 0
            w0_hi = w0 + kHalf if w0 + kHalf < kW else w0 - kHalf
            w1_hi = w1 + kHalf if w1 + kHalf < kW else w1 - kHalf
            fsh = b0 & 31
            s0 = funnelshift_l(int(w[w1]), int(w[w0]), fsh)
            s1 = funnelshift_l(int(w[w1_hi]), int(w[w0_hi]), fsh)
            k = K_SYAV[ph]
            r0 = (s0 * k) & MASK32
            a0 = (((r0 & 0x87878787) * 0x11) + r0) & MASK32
            r1 = (s1 * k) & MASK32
            a1 = (((r1 & 0x87878787) * 0x11) + r1) & MASK32
        else:
            kSC, kWC, L = sp["kSC"], sp["WC"], sp["L"]
            kBC, kHalf = 64 * kSC, kWC >> 1
            b0_raw = (lane + 1) * kSC - L
            b0 = b0_raw + kBC if b0_raw < 0 else b0_raw
            w0 = b0 >> 5
            w1 = w0 + 1 if w0 + 1 < kWC else 0
            w0_hi = w0 + kHalf if w0 + kHalf < kWC else w0 - kHalf
            w1_hi = w1 + kHalf if w1 + kHalf < kWC else w1 - kHalf
            fsh = b0 & 31
            rshift = 32 - L
            x0 = funnelshift_l(int(w[w1]), int(w[w0]), fsh) >> rshift
            x1 = funnelshift_l(int(w[w1_hi]), int(w[w0_hi]), fsh) >> rshift
            k0 = FITQ_K0[ph]
            if sp["q2"]:
                c0 = (((x0 * k0) & 0x0F0F0F0F) + (((x0 * k0) >> 4) & 0x0F0F0F0F)) & MASK32
                c1 = (((x1 * k0) & 0x0F0F0F0F) + (((x1 * k0) >> 4) & 0x0F0F0F0F)) & MASK32
            else:
                k1 = FITQ_K1[ph]
                c0 = (
                    ((x0 * k0) & 0x0F0F0F0F)
                    + (((x0 * k0) >> 4) & 0x0F0F0F0F)
                    + ((x0 * k1) & 0x0F0F0F0F)
                ) & MASK32
                c1 = (
                    ((x1 * k0) & 0x0F0F0F0F)
                    + (((x1 * k0) >> 4) & 0x0F0F0F0F)
                    + ((x1 * k1) & 0x0F0F0F0F)
                ) & MASK32
            f = sp["f"]
            if f == 2:
                fa = kWC + (lane >> 2)
                sh_a, m_a, delta_w = 2 * ph, 0x03030303, 8
                f0 = (int(w[fa]) >> sh_a) & m_a
                f1 = (int(w[fa + delta_w]) >> sh_a) & m_a
            elif f == 3:
                g0, s = lane >> 3, lane & 7
                idx_a = (s >> 1) if s < 6 else (s - 6)
                idx_b = idx_a if s < 6 else (s - 5)
                fa, fb = kWC + 3 * g0 + idx_a, kWC + 3 * g0 + idx_b
                sh_a = (3 if (s & 1) else 0) if s < 6 else s
                sh_b = 4 if s == 6 else (5 if s == 7 else 0)
                m_a = 0x07070707 if s < 6 else (0x03030303 if s == 6 else 0x01010101)
                m_b = 0x04040404 if s == 6 else (0x06060606 if s == 7 else 0)
                f0 = (int(w[fa]) >> sh_a) & m_a
                f1 = (int(w[fa + 12]) >> sh_a) & m_a
                if m_b:
                    f0 |= (int(w[fb]) >> sh_b) & m_b
                    f1 |= (int(w[fb + 12]) >> sh_b) & m_b
            else:
                fa = kWC + (lane >> 1)
                sh_a, m_a, delta_w = 4 * (lane & 1), 0x0F0F0F0F, 16
                f0 = (int(w[fa]) >> sh_a) & m_a
                f1 = (int(w[fa + delta_w]) >> sh_a) & m_a
            a0 = (sp["sc"] * c0 + sp["delta"] * f0) & MASK32
            a1 = (sp["sc"] * c1 + sp["delta"] * f1) & MASK32
        for c in range(4):
            out[g, 4 * ph + c] = (a0 >> (8 * c)) & 0xFF
            out[g + 8, 4 * ph + c] = (a1 >> (8 * c)) & 0xFF
    return out


def parse_format_md_vectors() -> dict[str, tuple[int, int]]:
    if FORMAT_MD is None or not FORMAT_MD.is_file():
        return {}
    text = FORMAT_MD.read_text()
    m = re.search(r"<!-- vectors:begin -->.*?```text\n(.*?)```", text, re.S)
    if not m:
        return {}
    out: dict[str, tuple[int, int]] = {}
    for block in m.group(1).strip().split("\n\n"):
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("code "):
            continue
        header = lines[0].split()
        if len(header) != 2:
            continue  # skip ring 160 / ring 32 short-ring items
        code = header[1]
        sm = re.search(r"^sum (\d+)", block, re.M)
        cm = re.search(r"^check ([0-9A-Fa-f]+)", block, re.M)
        if sm and cm:
            out[code] = (int(sm.group(1)), int(cm.group(1), 16))
    return out


def hadamard_mat(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(n))).astype(np.float32)


def test_tile_decoders() -> None:
    rng = np.random.default_rng(20261217)
    spec_vecs = parse_format_md_vectors()
    if FORMAT_MD is not None and FORMAT_MD.is_file():
        assert len(spec_vecs) == 7, f"expected 7 FORMAT.md §6.8 vectors, got {sorted(spec_vecs)}"
    for name, sp in SPECS.items():
        # 1. All-zero invariant
        z = np.zeros(sp["W"], dtype=np.uint32)
        q_sim = decode_tile_lane_sim(name, z)
        assert int(q_sim.max()) == 0, f"{name} all-zero failed"

        # 2. Normative xorshift32 test vector
        w_spec = xorshift32_words(sp["W"])
        q_ref = decode_tile_ref_py(name, w_spec)
        q_sim = decode_tile_lane_sim(name, w_spec)
        assert np.array_equal(q_ref, q_sim), f"{name} spec vector mismatch"
        if CODE_TYPES is not None and decode_rings is not None:
            q_up = decode_rings(w_spec[None, :], 256, CODE_TYPES[name])[0].reshape(16, 16)
            assert np.array_equal(q_up, q_sim), f"{name} fitq_codec mismatch"
        if name in spec_vecs:
            flat = q_sim.reshape(-1).astype(np.uint64)
            got_sum = int(flat.sum())
            got_chk = int(((np.arange(1, 257, dtype=np.uint64) * flat).sum()) & MASK32)
            assert (got_sum, got_chk) == spec_vecs[name], (
                f"{name} FORMAT.md §6.8 vector mismatch: {(got_sum, hex(got_chk))} vs {spec_vecs[name]}"
            )

        # 3. 100 random tiles
        for _ in range(100):
            w = rng.integers(0, 1 << 32, size=sp["W"], dtype=np.uint64).astype(np.uint32)
            q_ref = decode_tile_ref_py(name, w)
            q_sim = decode_tile_lane_sim(name, w)
            assert np.array_equal(q_ref, q_sim), f"{name} random mismatch"
            if CODE_TYPES is not None and decode_rings is not None:
                q_up = decode_rings(w[None, :], 256, CODE_TYPES[name])[0].reshape(16, 16)
                assert np.array_equal(q_up, q_sim), f"{name} upstream random mismatch"
        print(f"PASS decode {name:4s}: zero + xorshift32 + 100 random tiles (0 mismatches)")


def test_hadamard_rot_in() -> None:
    rng = np.random.default_rng(1337)
    H = 5120
    scales = {
        128: np.float32(0.08838834764831845),
        256: np.float32(0.0625),
        512: np.float32(0.04419417382415922),
        1024: np.float32(0.03125),
    }
    x = rng.normal(size=H).astype(np.float32)
    suh = rng.choice([-1.0, 1.0], size=H).astype(np.float32)
    xs = x * suh
    for rot_in in (128, 256, 512, 1024):
        # Reference Sylvester Hadamard
        Hb = hadamard_mat(rot_in)
        ref = (xs.reshape(H // rot_in, rot_in) @ Hb.T).reshape(H)

        # Simulate gate_up_operand's 10 warps x 32 lanes x 16 regs
        v = np.zeros((10, 32, 16), dtype=np.float32)
        for it in range(10):
            for lane in range(32):
                lane_col = 128 * (lane >> 3) + 8 * (lane & 7)
                for h in range(2):
                    col = 512 * it + 64 * h + lane_col
                    v[it, lane, 8 * h : 8 * h + 8] = xs[col : col + 8]

        def reg_stage(dist: int) -> None:
            nonlocal v
            nxt = np.empty_like(v)
            for i in range(16):
                other = v[:, :, i ^ dist]
                nxt[:, :, i] = (other - v[:, :, i]) if (i & dist) else (v[:, :, i] + other)
            v = nxt

        def shfl_stage(mask: int) -> None:
            nonlocal v
            nxt = np.empty_like(v)
            for lane in range(32):
                other = v[:, lane ^ mask, :]
                nxt[:, lane, :] = (other - v[:, lane, :]) if (lane & mask) else (v[:, lane, :] + other)
            v = nxt

        reg_stage(1)
        reg_stage(2)
        reg_stage(4)
        shfl_stage(1)
        shfl_stage(2)
        shfl_stage(4)
        reg_stage(8)
        if rot_in >= 256:
            shfl_stage(8)
        if rot_in >= 512:
            shfl_stage(16)
        if rot_in == 1024:
            nxt = np.empty_like(v)
            for it in range(10):
                other = v[it ^ 1]
                nxt[it] = (other - v[it]) if (it & 1) else (v[it] + other)
            v = nxt
        v = v * scales[rot_in]

        got = np.empty(H, dtype=np.float32)
        for it in range(10):
            for lane in range(32):
                lane_col = 128 * (lane >> 3) + 8 * (lane & 7)
                for h in range(2):
                    col = 512 * it + 64 * h + lane_col
                    got[col : col + 8] = v[it, lane, 8 * h : 8 * h + 8]

        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        assert rel < 1e-6, f"rot_in={rot_in} Hadamard rel_err={rel}"
        print(f"PASS rot_in={rot_in:4d} Sylvester Hadamard layout: rel_err={rel:.2e}")


def test_gemm_i8_and_i8b() -> None:
    rng = np.random.default_rng(42)
    H128 = hadamard_mat(128)
    K, N, M = 256, 128, 3
    for name, sp in SPECS.items():
        # Exercise a custom non-default exact fp32 unit (e.g. unit_x = 1.07).
        unit = np.float32(sp["unit"] * 1.07)
        centre = np.float32(sp["centre"])
        streams = rng.integers(0, 1 << 32, size=(N // 16, K // 16, sp["W"]), dtype=np.uint64).astype(np.uint32)
        in_signs = rng.choice([-1.0, 1.0], size=K).astype(np.float16)
        out_signs = rng.choice([-1.0, 1.0], size=N).astype(np.float16)
        s_row = rng.uniform(0.02, 2.0, size=N).astype(np.float16)
        svh = np.copysign(s_row, out_signs).astype(np.float16)
        rec_sign = np.where((svh.view(np.uint16) & 0x8000) != 0, -1.0, 1.0).astype(np.float32)
        rec_srow = np.abs(svh.astype(np.float32))
        assert np.array_equal(rec_sign, out_signs.astype(np.float32))
        assert np.array_equal(rec_srow, s_row.astype(np.float32))

        trellis_i16 = np.ascontiguousarray(streams.transpose(1, 0, 2)).view(np.int16)
        Q = np.zeros((N, K), dtype=np.uint8)
        for kt in range(K // 16):
            for nt in range(N // 16):
                Q[nt * 16 : (nt + 1) * 16, kt * 16 : (kt + 1) * 16] = decode_tile_lane_sim(
                    name, np.ascontiguousarray(trellis_i16[kt, nt]).view(np.uint32)
                )
        W_tilde = (Q.astype(np.float32) - centre) * unit * s_row.astype(np.float32)[:, None]

        x = rng.normal(size=(M, K)).astype(np.float32)
        ux = ((x * in_signs.astype(np.float32)[None, :]).reshape(M, K // 128, 128) @ H128.T).reshape(M, K)

        # Per-row i8 (FORMAT.md §9.2)
        amax = np.maximum(np.max(np.abs(ux), axis=1, keepdims=True), np.float32(1e-8))
        q8 = np.clip(np.rint(ux * (np.float32(127.0) / amax)), -127, 127).astype(np.int8)
        unscale = amax / np.float32(127.0)
        y_ref = (((q8.astype(np.float32) * unscale) @ W_tilde.T).reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * out_signs.astype(np.float32)
        acc = q8.astype(np.int32) @ Q.astype(np.int32).T
        rsum = q8.astype(np.int32).sum(axis=1, keepdims=True).astype(np.float32)
        z_k = (acc.astype(np.float32) - centre * rsum) * (unscale * unit * rec_srow[None, :])
        y_k = (z_k.reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * rec_sign
        rel_i8 = float(np.linalg.norm(y_k - y_ref) / np.linalg.norm(y_ref))
        assert rel_i8 < 1e-5, f"{name} i8 rel_err={rel_i8}"

        # Per-128-block i8b
        ux_b = ux.reshape(M, K // 128, 128)
        bp = np.maximum(np.max(np.abs(ux_b), axis=2, keepdims=True), np.float32(1e-8))
        q8_b = np.clip(np.rint(ux_b * (np.float32(127.0) / bp)), -127, 127).astype(np.int8)
        bsc = (bp / np.float32(127.0)).squeeze(-1)
        bsum = q8_b.astype(np.int32).sum(axis=2).astype(np.float32)
        ux_qb = (q8_b.astype(np.float32) * bsc[:, :, None]).reshape(M, K)
        y_ref_b = ((ux_qb @ W_tilde.T).reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * out_signs.astype(np.float32)
        facc = np.zeros((M, N), dtype=np.float32)
        for blk in range(K // 128):
            ab = q8_b[:, blk, :].astype(np.int32) @ Q[:, blk * 128 : (blk + 1) * 128].astype(np.int32).T
            facc += (ab.astype(np.float32) - centre * bsum[:, blk : blk + 1]) * bsc[:, blk : blk + 1]
        z_kb = facc * (unit * rec_srow[None, :])
        y_kb = (z_kb.reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * rec_sign
        rel_i8b = float(np.linalg.norm(y_kb - y_ref_b) / np.linalg.norm(y_ref_b))
        assert rel_i8b < 1e-5, f"{name} i8b rel_err={rel_i8b}"
        print(f"PASS GEMM {name:4s} (custom unit={float(unit):.6f}): i8={rel_i8:.2e} i8b={rel_i8b:.2e}")


def test_workspace_plan() -> None:
    def align16(n: int) -> int:
        return (n + 15) & ~15

    def op_row_bytes(k: int) -> int:
        return align16(k + (k // 128) * 8)

    for inter in (512, 640, 768):
        for rows in (1, 8, 64, 2048):
            a = rows * 6
            gu_op = align16(2 * a * op_row_bytes(5120))
            gu_out = align16(2 * a * inter * 4)
            dn_op = align16(a * op_row_bytes(inter))
            dn_out = align16(a * 5120 * 4)
            assert dn_op < gu_op, "down_operand must not overwrite gate_up output"
            assert gu_op % 16 == 0 and gu_out % 16 == 0 and dn_op % 16 == 0 and dn_out % 16 == 0
            scratch = max(gu_op + gu_out, dn_op + dn_out)
            unscale = align16(a * 3 * 4)
            table_ints = 4 + ((a + 3) // 4) * 4 + 4 * a + a
            total = scratch + unscale + align16(table_ints * 4)
            assert total % 16 == 0
    print("PASS WorkspacePlan alignment & non-overlap checks (I=512/640/768)")


def test_cpp_header_decoder() -> None:
    """Directly compile & execute csrc/fitq_codec.cuh TileDecoder on CPU via g++."""
    codec_dir = Path(__file__).resolve().parent / "csrc"
    if not (codec_dir / "fitq_codec.cuh").is_file() or shutil.which("g++") is None:
        print("SKIP direct C++ header test (fitq_codec.cuh or g++ unavailable)")
        return
    harness = r'''
#include <cstdint>
#include <cstdio>
#include <cmath>
#define __device__
#define __host__
#define __forceinline__ inline
struct __half { uint16_t u; };
static inline uint16_t __half_as_ushort(__half h) { return h.u; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __shfl_xor_sync(uint32_t, float v, int) { return v; }
static inline void __syncthreads() {}
static inline uint32_t __funnelshift_l(uint32_t lo, uint32_t hi, int shift) {
  shift &= 31;
  if (shift == 0) return hi;
  return static_cast<uint32_t>(((uint64_t(hi) << 32) | uint64_t(lo)) << shift >> 32);
}
static const uint8_t* g_smem = nullptr;
#include "fitq_codec.cuh"
'''
    # Patch fitq_common.h & cuda_fp16.h stubs in a temp include dir so no torch/cuda is needed.
    with tempfile.TemporaryDirectory() as td:
        inc = Path(td) / "inc"
        inc.mkdir()
        (inc / "cuda_fp16.h").write_text("#pragma once\n")
        (inc / "fitq_common.h").write_text(
            "#pragma once\n#include <cstdint>\nnamespace fitq {\n"
            "enum class Code : int64_t { kT2=0,kT2p5=1,kT3=2,kT3p5=3,kT4=4,kT5=5,kT6=6,kCount=7 };\n"
            "}\n"
        )
        codec_src = (codec_dir / "fitq_codec.cuh").read_text()
        codec_src = codec_src.replace(
            'asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(address));',
            "v = *reinterpret_cast<const uint32_t*>(g_smem + address);",
        )
        (inc / "fitq_codec.cuh").write_text(codec_src)
        driver = harness + r'''
template <fitq::Code C>
static void run_one(const char* name) {
  constexpr int W = fitq::CodeSpec<C>::kW;
  uint32_t words[W];
  uint32_t x = 0x12345678u;
  for (int i = 0; i < W; ++i) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    words[i] = x;
  }
  g_smem = reinterpret_cast<const uint8_t*>(words);
  uint8_t q[256];
  for (int lane = 0; lane < 32; ++lane) {
    fitq::TileDecoder<C> dec(0u, lane);
    uint32_t a0, a1;
    dec.decode(0u, a0, a1);
    int g = lane >> 2, t = lane & 3;
    for (int c = 0; c < 4; ++c) {
      q[g * 16 + 4 * t + c] = static_cast<uint8_t>(a0 >> (8 * c));
      q[(g + 8) * 16 + 4 * t + c] = static_cast<uint8_t>(a1 >> (8 * c));
    }
  }
  uint64_t sum = 0; uint32_t chk = 0;
  for (int i = 0; i < 256; ++i) { sum += q[i]; chk += uint32_t(i + 1) * q[i]; }
  std::printf("%s %llu %08X\n", name, (unsigned long long)sum, chk);
}
int main() {
  run_one<fitq::Code::kT2>("t2");
  run_one<fitq::Code::kT2p5>("t2p5");
  run_one<fitq::Code::kT3>("t3");
  run_one<fitq::Code::kT3p5>("t3p5");
  run_one<fitq::Code::kT4>("t4");
  run_one<fitq::Code::kT5>("t5");
  run_one<fitq::Code::kT6>("t6");
  return 0;
}
'''
        cpp = Path(td) / "test.cpp"
        exe = Path(td) / "test_bin"
        cpp.write_text(driver)
        subprocess.run(
            ["g++", "-std=c++20", "-O2", "-I", str(inc), str(cpp), "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True).strip().splitlines()
        for line in out:
            name, s_str, c_str = line.split()
            q_ref = decode_tile_ref_py(name, xorshift32_words(SPECS[name]["W"])).reshape(-1).astype(np.uint64)
            want_s = int(q_ref.sum())
            want_c = int(((np.arange(1, 257, dtype=np.uint64) * q_ref).sum()) & MASK32)
            assert (int(s_str), int(c_str, 16)) == (want_s, want_c), (name, line, want_s, hex(want_c))
        print(f"PASS direct g++ fitq_codec.cuh TileDecoder ({len(out)}/7 codes match FORMAT.md §6.8)")


if __name__ == "__main__":
    test_tile_decoders()
    test_cpp_header_decoder()
    test_hadamard_rot_in()
    test_gemm_i8_and_i8b()
    test_workspace_plan()
    print("ALL_FITQ_MATH_TESTS_PASSED")
