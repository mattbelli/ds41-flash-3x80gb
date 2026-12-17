# SPDX-License-Identifier: Apache-2.0
"""Canonical FITQ 1.0 code-type table and shard metadata helpers (FORMAT.md §6)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Mapping

# ASCII "FITQ" (0x46, 0x49, 0x54, 0x51) stored as little-endian I32 scalar.
FITQ_MARKER_U32 = 0x46495451
# Legacy A4NX marker — explicitly refused everywhere in the FITQ stack.
LEGACY_A4NX_MARKER_U32 = 0x83DCD12D
# Internal EXL3 manifest codebook slot shared with Exl3MoEMethod routing.
CODEBOOK_FITQ = 5

SUPPORTED_ROT_IN_GU = (128, 256, 512, 1024)
SUPPORTED_ROT_IN_DOWN = (128,)
SUPPORTED_ROT_OUT = (128,)


@dataclass(frozen=True)
class CodeSpec:
    name: str
    code_id: int  # matches fitq::Code in csrc_ext/fitq/csrc/fitq_common.h
    bits_x2: int  # half-bits per weight; trellis i16 stride = 8 * bits_x2 = 2 * W
    L: int
    kS: int
    W: int        # u32 words per 16x16 tile
    centre256: int
    default_unit: float
    is_split: bool

    @property
    def centre(self) -> float:
        return self.centre256 / 256.0

    @property
    def trellis_i16_stride(self) -> int:
        return 2 * self.W

    @property
    def tile_bytes(self) -> int:
        return 4 * self.W


CODES: dict[str, CodeSpec] = {
    "t2": CodeSpec("t2", 0, 4, 32, 8, 16, 32347, 0.01878814958035946, False),
    "t2p5": CodeSpec("t2p5", 1, 5, 32, 10, 20, 32347, 0.020539404824376106, False),
    "t3": CodeSpec("t3", 2, 6, 32, 12, 24, 32347, 0.02089974470436573, False),
    "t3p5": CodeSpec("t3p5", 3, 7, 24, 14, 28, 5376, 0.14546477794647217, True),
    "t4": CodeSpec("t4", 4, 8, 32, 16, 32, 7296, 0.12019883841276169, True),
    "t5": CodeSpec("t5", 5, 10, 32, 20, 40, 29312, 0.033017490059137344, True),
    "t6": CodeSpec("t6", 6, 12, 32, 24, 48, 28800, 0.036778420209884644, True),
}
CODES_BY_BITS_X2: dict[int, CodeSpec] = {c.bits_x2: c for c in CODES.values()}
CODES_BY_ID: dict[int, CodeSpec] = {c.code_id: c for c in CODES.values()}
VALID_BITS_X2 = frozenset(CODES_BY_BITS_X2)


def code_from_name(name: str) -> CodeSpec:
    spec = CODES.get(name)
    if spec is None:
        raise ValueError(
            f"Unknown FITQ 1.0 code type {name!r}; expected one of {sorted(CODES)}"
        )
    return spec


def code_from_bits_x2(bits_x2: int) -> CodeSpec:
    spec = CODES_BY_BITS_X2.get(int(bits_x2))
    if spec is None:
        raise ValueError(
            f"Unsupported FITQ 1.0 bits_x2={bits_x2}; expected one of {sorted(CODES_BY_BITS_X2)}"
        )
    return spec


def code_from_stride(stride_i16: int) -> CodeSpec:
    if stride_i16 % 8 != 0:
        raise ValueError(f"FITQ trellis i16 stride must be divisible by 8, got {stride_i16}")
    return code_from_bits_x2(stride_i16 // 8)


def is_exact_fp32(value: float) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    if not math.isfinite(value):
        return False
    return struct.unpack("<f", struct.pack("<f", float(value)))[0] == float(value)


def parse_shard_fitq_meta(
    metadata: Mapping[str, str] | None,
    prefix: str,
    spec: CodeSpec,
) -> tuple[int, int, float]:
    """Return ``(rot_in, rot_out, unit)`` for a FITQ matrix from shard
    ``__metadata__``.

    Shards without explicit FITQ rotation/unit metadata (e.g. legacy
    safetensors shards with ``fitq_syav_ds41``) default to ``rot_in=128``,
    ``rot_out=128``, and ``spec.default_unit``.
    """
    if not metadata:
        return 128, 128, spec.default_unit

    if prefix.endswith((".w1", ".gate_proj")):
        role, is_down = "gate", False
    elif prefix.endswith((".w3", ".up_proj")):
        role, is_down = "up", False
    elif prefix.endswith((".w2", ".down_proj")):
        role, is_down = "down", True
    else:
        role, is_down = "", False

    rot_in_key = "fitq_rot_in_down" if is_down else "fitq_rot_in_gu"
    raw_rot_in = metadata.get(rot_in_key) or metadata.get("fitq_rot_in")
    raw_rot_out = metadata.get(f"fitq_rot_out_{'down' if is_down else 'gu'}") or metadata.get("fitq_rot_out")
    rot_in = int(raw_rot_in) if raw_rot_in is not None else 128
    rot_out = int(raw_rot_out) if raw_rot_out is not None else 128

    if role:
        raw_code = metadata.get(f"fitq_code_{role}")
        if raw_code is not None and raw_code != spec.name:
            raise ValueError(
                f"FITQ shard metadata code mismatch for {prefix}: "
                f"metadata says {raw_code!r}, trellis stride implies {spec.name!r}"
            )
    raw_unit = metadata.get(f"fitq_unit_{role}") if role else None
    if raw_unit is None:
        raw_unit = metadata.get("fitq_unit")
    if raw_unit is not None:
        unit = float(raw_unit)
        if not math.isfinite(unit) or unit <= 0.0:
            raise ValueError(f"FITQ invalid unit {raw_unit!r} for {prefix}")
    else:
        unit = spec.default_unit
    return rot_in, rot_out, unit
