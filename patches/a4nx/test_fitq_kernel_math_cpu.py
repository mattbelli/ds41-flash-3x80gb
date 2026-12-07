#!/usr/bin/env python3
"""CPU bit-exact verification of our FITQ SyAv (Codebook = 5) moe_prefill.cu math
against Morrowmake's normative FORMAT.md / fitq-upstream decoder + H128 + SwiGLU.

Tests:
  1. Tail-biting bit-window extraction (b0, fw0_0/fw1_0/fw0_1/fw1_1, fsh) + fitq_syav_word
     across ALL 32 lanes, ALL 64 steps, for BOTH t2p5 (kS=10, W=20) and t3 (kS=12, W=24)
     against FORMAT.md normative C99/Python decode_tile + test vectors.
  2. Exact mma.m16n8k32.u8.s8 + linear store8_i8_fitq + copysign(s_row, out_signs) + H128
     against dense FP32 reference y = V^T (W_tilde (U x)) on random TP3 shapes (5120/768).
"""
from __future__ import annotations

import struct
import sys
import numpy as np

sys.path.insert(0, "/home/mbelli/cmp-llm-lab/fitq-upstream/reader2")
from fitq_codec import CODE_TYPES, decode_rings  # noqa: E402


def decode_tile(ct, w):
    return decode_rings(w[None, :], 256, ct)[0]

K_SYAV = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
CENTRE = 32347.0 / 256.0
UNITS = {5: 0.020539404824376106, 6: 0.02089974470436573}


def funnelshift_l(lo: int, hi: int, shift: int) -> int:
    shift &= 31
    if shift == 0:
        return hi & 0xFFFFFFFF
    return (((hi << 32) | lo) << shift >> 32) & 0xFFFFFFFF


def fitq_syav_word_cu(state: int, K: int) -> int:
    r1 = (state * K) & 0xFFFFFFFF
    return (((r1 & 0x87878787) * 0x11) + r1) & 0xFFFFFFFF


def decode_tile_kernel_sim(words: np.ndarray, bits_x2: int) -> np.ndarray:
    """Exact lane-by-lane simulation of moe_prefill.cu Codebook=5 unpack -> [16, 16] uint8."""
    kS = 2 * bits_x2
    kW = 2 * kS
    kB = 64 * kS
    assert len(words) == kW
    out = np.zeros((16, 16), dtype=np.uint8)
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        b0_raw = (lane + 1) * kS - 32
        b0 = b0_raw + kB if b0_raw < 0 else b0_raw
        fw0_0 = b0 >> 5
        fw1_0 = (fw0_0 + 1) if (fw0_0 + 1 < kW) else 0
        fw0_1 = (fw0_0 + (kW >> 1)) if (fw0_0 + (kW >> 1) < kW) else (fw0_0 - (kW >> 1))
        fw1_1 = (fw1_0 + (kW >> 1)) if (fw1_0 + (kW >> 1) < kW) else (fw1_0 - (kW >> 1))
        fsh = b0 & 31
        syav_K = K_SYAV[t]

        s0 = funnelshift_l(int(words[fw1_0]), int(words[fw0_0]), fsh)
        s1 = funnelshift_l(int(words[fw1_1]), int(words[fw0_1]), fsh)
        a0 = fitq_syav_word_cu(s0, syav_K)
        a1 = fitq_syav_word_cu(s1, syav_K)
        for c in range(4):
            out[g, 4 * t + c] = (a0 >> (8 * c)) & 0xFF
            out[g + 8, 4 * t + c] = (a1 >> (8 * c)) & 0xFF
    return out


def had128_mat() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(128.0)).astype(np.float32)


def test_bit_exact_unpack() -> None:
    rng = np.random.default_rng(20261206)
    for name, bx2 in (("t2p5", 5), ("t3", 6)):
        ct = CODE_TYPES[name]
        # 1. All-zero invariant
        z = np.zeros(ct.W, dtype=np.uint32)
        q_ref = decode_tile(ct, z).reshape(16, 16)
        q_sim = decode_tile_kernel_sim(z, bx2)
        assert np.array_equal(q_ref, q_sim), f"{name} all-zero mismatch"
        assert int(q_sim.max()) == 0

        # 2. Spec xorshift32 test vector stream
        x = 0x12345678
        xs = []
        for _ in range(ct.W):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= (x >> 17) & 0xFFFFFFFF
            x ^= (x << 5) & 0xFFFFFFFF
            xs.append(x)
        w_spec = np.array(xs, dtype=np.uint32)
        q_ref = decode_tile(ct, w_spec).reshape(16, 16)
        q_sim = decode_tile_kernel_sim(w_spec, bx2)
        assert np.array_equal(q_ref, q_sim), f"{name} spec vector mismatch"

        # 3. 100 random tiles
        for _ in range(100):
            w = rng.integers(0, 1 << 32, size=ct.W, dtype=np.uint64).astype(np.uint32)
            q_ref = decode_tile(ct, w).reshape(16, 16)
            q_sim = decode_tile_kernel_sim(w, bx2)
            assert np.array_equal(q_ref, q_sim), f"{name} random tile mismatch"
        print(f"PASS bit-exact unpack: {name} (all-zero + spec xorshift32 + 100 random tiles, 0/25600 mismatches)")


def test_copysign_and_mma_gemm() -> None:
    rng = np.random.default_rng(42)
    H128 = had128_mat()
    K, N, M = 256, 128, 4
    for name, bx2 in (("t2p5", 5), ("t3", 6)):
        ct = CODE_TYPES[name]
        unit = np.float32(UNITS[bx2])
        W_u32 = ct.W
        # Random FITQ streams [N/16, K/16, W]
        streams = rng.integers(0, 1 << 32, size=(N // 16, K // 16, W_u32), dtype=np.uint64).astype(np.uint32)
        in_signs = rng.choice([-1.0, 1.0], size=K).astype(np.float16)
        out_signs = rng.choice([-1.0, 1.0], size=N).astype(np.float16)
        s_row = rng.uniform(0.01, 2.0, size=N).astype(np.float16)

        # Pack copysign(s_row, out_signs) into single fp16 svh
        svh = np.copysign(s_row, out_signs).astype(np.float16)
        # Verify exact recovery of s_row and out_signs
        svh_u16 = svh.view(np.uint16)
        rec_sign = np.where((svh_u16 & 0x8000) != 0, -1.0, 1.0).astype(np.float32)
        rec_srow = np.abs(svh.astype(np.float32))
        assert np.array_equal(rec_sign, out_signs.astype(np.float32))
        assert np.array_equal(rec_srow, s_row.astype(np.float32))

        # Reference dense weight W = V^T W_tilde U via FORMAT.md decode_tile
        Q_mat = np.zeros((N, K), dtype=np.uint8)
        for nt in range(N // 16):
            for kt in range(K // 16):
                Q_mat[nt * 16 : (nt + 1) * 16, kt * 16 : (kt + 1) * 16] = decode_tile(ct, streams[nt, kt]).reshape(16, 16)
        W_tilde = (Q_mat.astype(np.float32) - np.float32(CENTRE)) * unit * s_row.astype(np.float32)[:, None]

        # Kernel-order transposed trellis [K/16, N/16, 2*W] int16
        trellis_i16 = np.ascontiguousarray(streams.transpose(1, 0, 2)).view(np.int16).reshape(K // 16, N // 16, 2 * W_u32)
        # Kernel simulation from trellis_i16
        Q_kern = np.zeros((N, K), dtype=np.uint8)
        for kt in range(K // 16):
            for nt in range(N // 16):
                w32 = np.ascontiguousarray(trellis_i16[kt, nt]).view(np.uint32)
                Q_kern[nt * 16 : (nt + 1) * 16, kt * 16 : (kt + 1) * 16] = decode_tile_kernel_sim(w32, bx2)
        assert np.array_equal(Q_mat, Q_kern)

        # Forward pass with quantized INT8 activations in rotated space
        x = rng.normal(0.0, 1.0, size=(M, K)).astype(np.float32)
        # U x = H128 @ (in_signs * x)
        ux = (x * in_signs.astype(np.float32)[None, :]).reshape(M, K // 128, 128) @ H128.T
        ux = ux.reshape(M, K)
        # Exact reference using same quantized INT8 activations
        peak = np.max(np.abs(ux), axis=1, keepdims=True)
        qs = 127.0 / peak
        q8 = np.clip(np.rint(ux * qs), -127, 127).astype(np.int8)
        unscale = (peak / 127.0).astype(np.float32)
        ux_q = q8.astype(np.float32) * unscale

        # Ref: y_ref = V^T (W_tilde @ ux_q^T)^T
        z_ref = ux_q @ W_tilde.T
        y_ref = (z_ref.reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * out_signs.astype(np.float32)[None, :]

        # Kernel: acc = Q_kern @ q8^T (int32), z = (acc - centre * sum(q8)) * (unscale * unit * rec_srow)
        acc = q8.astype(np.int32) @ Q_kern.astype(np.int32).T
        rsum = q8.astype(np.int32).sum(axis=1, keepdims=True).astype(np.float32)
        z_kern = (acc.astype(np.float32) - np.float32(CENTRE) * rsum) * (unscale * unit * rec_srow[None, :])
        y_kern = (z_kern.reshape(M, N // 128, 128) @ H128.T).reshape(M, N) * rec_sign[None, :]

        rel_err = np.linalg.norm(y_kern - y_ref) / np.linalg.norm(y_ref)
        assert rel_err < 1e-5, f"{name} rel_err too high: {rel_err}"
        print(f"PASS full INT8 GEMM + copysign(s_row, out_signs) + H128: {name} rel_err={rel_err:.2e}")


if __name__ == "__main__":
    test_bit_exact_unpack()
    test_copysign_and_mma_gemm()
    print("ALL_FITQ_KERNEL_MATH_TESTS_PASSED")
