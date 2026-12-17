# SPDX-License-Identifier: Apache-2.0
"""Self-contained FITQ 1.0 ``.fitq`` container reader & routed-expert shard exporter.

Implements FORMAT.md §3–§8 (pure Python + numpy + stdlib; zero torch/GPU
dependency). Supports both local ``.fitq`` files and remote HTTP(S) URLs
(e.g. Hugging Face ``resolve/main/model.fitq``) via byte-range streaming so
individual decoder layers (~4.75 GiB each) can be imported without downloading
a 472 GB container.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import struct
import time
import urllib.error
import urllib.request
from typing import Callable, Iterable, Iterator

import numpy as np

try:
    from .spec import (
        CODES,
        FITQ_MARKER_U32,
        SUPPORTED_ROT_IN_DOWN,
        SUPPORTED_ROT_IN_GU,
        SUPPORTED_ROT_OUT,
        code_from_name,
        is_exact_fp32,
    )
except ImportError:
    from spec import (  # type: ignore
        CODES,
        FITQ_MARKER_U32,
        SUPPORTED_ROT_IN_DOWN,
        SUPPORTED_ROT_IN_GU,
        SUPPORTED_ROT_OUT,
        code_from_name,
        is_exact_fp32,
    )

MAGIC = b"FITQ"
CONTAINER_VERSION = 1
DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024
_DEC = json.JSONDecoder()


class FitqFormatError(ValueError):
    """Raised when a .fitq container violates FORMAT.md."""


def _align64(n: int) -> int:
    return (n + 63) // 64 * 64


def _is_pow2(n: int) -> bool:
    return type(n) is int and n >= 1 and (n & (n - 1)) == 0


def _pairs_no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise FitqFormatError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _bad_constant(name: str):
    raise FitqFormatError(f"non-JSON constant {name}")


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    if s[i] != "{":
        raise FitqFormatError("expected JSON object")
    out: dict[str, tuple[int, int]] = {}
    i += 1
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        while i < len(s) and s[i] in " \t\n\r":
            i += 1
        if s[i] != ":":
            raise FitqFormatError("expected ':'")
        i += 1
        while i < len(s) and s[i] in " \t\n\r":
            i += 1
        a = i
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = b
        while i < len(s) and s[i] in " \t\n\r":
            i += 1
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise FitqFormatError("expected ',' or '}'")
        i += 1
        while i < len(s) and s[i] in " \t\n\r":
            i += 1


class ByteSource(ABC):
    """Random-access byte source backed by a local file or HTTP(S) Range URL."""

    @abstractmethod
    def size(self) -> int | None: ...

    @abstractmethod
    def read_range(self, start: int, length: int) -> bytes: ...

    def iter_range(
        self, start: int, length: int, chunk_size: int = DEFAULT_CHUNK_BYTES
    ) -> Iterator[bytes]:
        pos = start
        end = start + length
        while pos < end:
            n = min(chunk_size, end - pos)
            yield self.read_range(pos, n)
            pos += n

    def close(self) -> None:
        pass

    def __enter__(self) -> "ByteSource":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class LocalByteSource(ByteSource):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._size = self.path.stat().st_size
        self._fp = self.path.open("rb")

    def size(self) -> int:
        return self._size

    def read_range(self, start: int, length: int) -> bytes:
        if length == 0:
            return b""
        self._fp.seek(start)
        data = self._fp.read(length)
        if len(data) != length:
            raise FitqFormatError(
                f"truncated read on {self.path}: offset={start} want={length} got={len(data)}"
            )
        return data

    def close(self) -> None:
        self._fp.close()


class HttpRangeByteSource(ByteSource):
    """HTTP(S) Range reader with automatic retry and partial-read resume."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 6,
    ):
        self.url = url
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.timeout = timeout
        self.max_retries = max_retries
        self._size: int | None = None

    def _headers(self, start: int, length: int) -> dict[str, str]:
        h = {
            "Range": f"bytes={start}-{start + length - 1}",
            "User-Agent": "fitq-sm80-importer/1.0",
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def size(self) -> int | None:
        return self._size

    def read_range(self, start: int, length: int) -> bytes:
        if length == 0:
            return b""
        buf = bytearray(length)
        filled = 0
        attempt = 0
        while filled < length:
            cur_start = start + filled
            cur_len = length - filled
            req = urllib.request.Request(self.url, headers=self._headers(cur_start, cur_len))
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = getattr(resp, "status", 206)
                    if status != 206:
                        raise FitqFormatError(
                            f"HTTP {status} for Range bytes={cur_start}-{cur_start + cur_len - 1} "
                            f"(server must support HTTP Range)"
                        )
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        total_s = cr.rsplit("/", 1)[1].strip()
                        if total_s.isdigit():
                            self._size = int(total_s)
                    while filled < length:
                        piece = resp.read(min(4 * 1024 * 1024, length - filled))
                        if not piece:
                            break
                        buf[filled : filled + len(piece)] = piece
                        filled += len(piece)
                    if filled < length:
                        raise http.client.IncompleteRead(bytes(buf[:filled]), length - filled)
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError(
                        f"HTTP Range read failed after {self.max_retries} retries "
                        f"(offset={cur_start}, len={cur_len}): {exc}"
                    ) from exc
                time.sleep(min(2.0 ** (attempt - 1), 15.0))
        return bytes(buf)


def open_source(location: str | Path, *, token: str | None = None) -> ByteSource:
    s = str(location)
    if s.startswith(("http://", "https://")):
        return HttpRangeByteSource(s, token=token)
    p = Path(location)
    if p.is_dir():
        fitqs = sorted(x for x in p.iterdir() if x.is_file() and x.suffix == ".fitq")
        if len(fitqs) != 1:
            raise FitqFormatError(
                f"expected exactly one .fitq file in {p}, found {[x.name for x in fitqs]}"
            )
        p = fitqs[0]
    return LocalByteSource(p)


class FitqContainer:
    """Validated FITQ 1.0 container (local file or remote HTTP Range source)."""

    def __init__(self, source: ByteSource, *, verify_header: bool = True):
        self.source = source
        pre = source.read_range(0, 16)
        if pre[:4] != MAGIC:
            raise FitqFormatError(f"bad magic {pre[:4]!r}, expected {MAGIC!r}")
        (cver,) = struct.unpack("<I", pre[4:8])
        if cver != CONTAINER_VERSION:
            raise FitqFormatError(f"unsupported container version {cver} (expected 1)")
        (H,) = struct.unpack("<Q", pre[8:16])
        if (16 + H) % 64 != 0:
            raise FitqFormatError(f"header length 16 + {H} is not 64-byte aligned")
        if H == 0 or H > 256 * 1024 * 1024:
            raise FitqFormatError(f"implausible header length {H}")
        raw = source.read_range(16, H)
        text = raw.rstrip(b" ")
        if _align64(16 + len(text)) - 16 != H:
            raise FitqFormatError(f"header padding is not minimal (H={H}, json={len(text)})")
        try:
            stext = text.decode("ascii")
            hdr = json.loads(stext, object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as exc:
            raise FitqFormatError(f"invalid header JSON: {exc}") from exc
        if type(hdr) is not dict or set(hdr) != {"format", "meta", "tensors", "version"}:
            raise FitqFormatError(f"unexpected top-level keys: {sorted(hdr)}")
        if hdr["format"] != "FITQ" or hdr["version"] != 1:
            raise FitqFormatError("header format/version mismatch")
        meta = hdr["meta"]
        tensors = hdr["tensors"]
        if type(meta) is not dict or type(tensors) is not dict or not tensors:
            raise FitqFormatError("missing meta or tensors")
        names = meta.get("names")
        if (
            type(names) is not dict
            or set(names) != {"embedding", "experts", "head", "layers"}
            or not all(type(names[k]) is str and names[k] for k in names)
        ):
            raise FitqFormatError("missing or malformed meta.names (§4.2.3)")

        self.header_len = H
        self.payload_start = 16 + H
        self.meta: dict = meta
        self.tensors: dict[str, dict] = tensors
        self.names: dict[str, str] = names
        self.tensor_sha256: dict[str, str] = meta.get("tensor_sha256") or {}

        # Validate total payload span against source size if known (local file).
        last_end = max(off + ln for rec in tensors.values() for off, ln in rec["parts"].values())
        self.expected_file_size = self.payload_start + last_end
        actual_size = source.size()
        if actual_size is not None and actual_size != self.expected_file_size:
            raise FitqFormatError(
                f"file size {actual_size} != header-implied {self.expected_file_size}"
            )

        if verify_header:
            self._verify_header_integrity(text, stext)

    def _verify_header_integrity(self, text: bytes, stext: str) -> None:
        sig = self.meta.get("signature")
        if not isinstance(sig, str) or len(sig) != 64:
            raise FitqFormatError("missing or invalid meta.signature")
        needle = b'"signature":"'
        if text.count(needle) != 1:
            raise FitqFormatError('header must contain exactly one `"signature":"`')
        pos = text.index(needle) + len(needle)
        if text[pos : pos + 64] != sig.encode("ascii"):
            raise FitqFormatError("meta.signature span mismatch")
        zeroed = text[:pos] + (b"0" * 64) + text[pos + 64 :]
        got_sig = hashlib.sha256(zeroed).hexdigest()
        if got_sig != sig:
            raise FitqFormatError(f"meta.signature mismatch: got {got_sig}, want {sig}")

        wsha = self.meta.get("weights_sha256")
        if not isinstance(wsha, str) or len(wsha) != 64:
            raise FitqFormatError("missing or invalid meta.weights_sha256")
        if set(self.tensor_sha256) != set(self.tensors):
            raise FitqFormatError("meta.tensor_sha256 keys do not match tensors")
        top_spans = _object_spans(stext, 0)
        meta_spans = _object_spans(stext, top_spans["meta"][0])
        ts_a, ts_b = meta_spans["tensor_sha256"]
        t_a, t_b = top_spans["tensors"]
        h = hashlib.sha256()
        h.update(b'{"tensor_sha256":')
        h.update(text[ts_a:ts_b])
        h.update(b',"tensors":')
        h.update(text[t_a:t_b])
        h.update(b"}")
        if h.hexdigest() != wsha:
            raise FitqFormatError("meta.weights_sha256 mismatch")

    def read_record_parts(
        self, name: str, *, verify_sha: bool = True
    ) -> dict[str, bytes]:
        rec = self.tensors[name]
        parts_spec = rec["parts"]
        ordered = sorted(parts_spec.items(), key=lambda kv: kv[0])
        min_off = min(off for _, (off, _) in ordered)
        max_end = max(off + ln for _, (off, ln) in ordered)
        blob = self.source.read_range(self.payload_start + min_off, max_end - min_off)
        out: dict[str, bytes] = {}
        h = hashlib.sha256() if verify_sha else None
        for pname, (off, ln) in ordered:
            rel = off - min_off
            chunk = blob[rel : rel + ln]
            out[pname] = chunk
            if h is not None:
                h.update(chunk)
        if h is not None and name in self.tensor_sha256:
            if h.hexdigest() != self.tensor_sha256[name]:
                raise FitqFormatError(f"tensor_sha256 mismatch for {name}")
        return out

    def num_experts_for_layer(self, layer: int) -> int:
        lp = self.names["layers"]
        ep = self.names["experts"]
        prefix = f"{lp}{layer}.{ep}."
        count = 0
        for name in self.tensors:
            if name.startswith(prefix) and name.endswith(".down"):
                mid = name[len(prefix) : -len(".down")]
                if mid.isdigit():
                    count += 1
        return count


def unpack_signs_f16(raw: bytes, n: int, *, name: str = "signs") -> np.ndarray:
    """Unpack FORMAT.md §5.5 sign bitset (1 -> -1.0, 0 -> +1.0) to float16[n]."""
    want_bytes = 4 * ((n + 31) // 32)
    if len(raw) != want_bytes:
        raise FitqFormatError(f"{name}: expected {want_bytes} sign bytes, got {len(raw)}")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    if len(bits) > n and bool(bits[n:].any()):
        raise FitqFormatError(f"{name}: non-zero unused trailing sign bits")
    return np.where(bits[:n] == 1, -1.0, 1.0).astype(np.float16)


def pack_svh_f16(s_row_raw: bytes, out_signs_raw: bytes, n: int, *, name: str) -> np.ndarray:
    """Combine fp16 s_row[n] and out_signs bitset into copysign(s_row, out_signs)."""
    if len(s_row_raw) != 2 * n:
        raise FitqFormatError(f"{name}: expected {2 * n} s_row bytes, got {len(s_row_raw)}")
    s_row = np.frombuffer(s_row_raw, dtype="<f2").copy()
    if not bool(np.all(np.isfinite(s_row))) or not bool(np.all(s_row > 0)):
        raise FitqFormatError(
            f"{name}: s_row must be strictly finite and positive (got min={float(s_row.min())})"
        )
    out_signs = unpack_signs_f16(out_signs_raw, n, name=f"{name}.out_signs")
    return np.copysign(s_row, out_signs).astype("<f2")


def _validate_packed_record(name: str, rec: dict) -> tuple[str, int, int, int, int, float]:
    if rec.get("kind") != "packed":
        raise FitqFormatError(f"{name}: expected kind='packed', got {rec.get('kind')!r}")
    code = rec["code"]
    if code not in CODES:
        raise FitqFormatError(f"{name}: unsupported code type {code!r}")
    spec = code_from_name(code)
    if (rec["L"], rec["kS"], rec["V"]) != (spec.L, spec.kS, 4):
        raise FitqFormatError(f"{name}: redundant (L,kS,V) disagrees with {code}")
    if rec["centre"] != spec.centre:
        raise FitqFormatError(f"{name}: centre {rec['centre']} != {spec.centre}")
    n, k = rec["shape"]
    if n <= 0 or k <= 0 or n % 128 != 0 or k % 128 != 0:
        raise FitqFormatError(f"{name}: shape [{n}, {k}] must be positive multiples of 128")
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    if not _is_pow2(rot_in) or k % rot_in != 0 or not _is_pow2(rot_out) or n % rot_out != 0:
        raise FitqFormatError(f"{name}: invalid rotations rot_in={rot_in} rot_out={rot_out}")
    unit = float(rec["unit"])
    if not math.isfinite(unit) or unit <= 0.0 or not is_exact_fp32(unit):
        raise FitqFormatError(f"{name}: unit {rec['unit']!r} is not a positive exact fp32")
    want_streams = (n // 16) * (k // 16) * spec.tile_bytes
    if rec["parts"]["streams"][1] != want_streams:
        raise FitqFormatError(f"{name}: streams nbytes mismatch")
    if rec["parts"]["s_row"][1] != 2 * n:
        raise FitqFormatError(f"{name}: s_row nbytes mismatch")
    if "out_signs" not in rec["parts"] or rec["parts"]["out_signs"][1] != 4 * ((n + 31) // 32):
        raise FitqFormatError(f"{name}: missing or wrong-sized out_signs")
    return code, n, k, rot_in, rot_out, unit


def _merge_spans(spans: Iterable[tuple[int, int]], max_gap: int = 4 * 1024 * 1024) -> list[tuple[int, int]]:
    ordered = sorted(spans)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + max_gap:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


class _RangeBuffer:
    """Streaming range reader that fetches large merged spans in sequential
    ``chunk_size`` HTTP/file slices and returns exact sub-slices in ascending
    offset order with O(chunk_size) RAM."""

    def __init__(self, source: ByteSource, payload_start: int, chunk_size: int = DEFAULT_CHUNK_BYTES):
        self.source = source
        self.payload_start = payload_start
        self.chunk_size = chunk_size
        self._buf = bytearray()
        self._buf_start = 0

    def read(self, payload_off: int, length: int, window_end: int) -> bytes:
        need_end = payload_off + length
        buf_end = self._buf_start + len(self._buf)
        if payload_off < self._buf_start or need_end > buf_end:
            if self._buf_start <= payload_off <= buf_end:
                # Keep unread overlap and extend forward.
                drop = payload_off - self._buf_start
                del self._buf[:drop]
                self._buf_start = payload_off
                have_end = self._buf_start + len(self._buf)
                fetch_end = max(need_end, min(window_end, payload_off + self.chunk_size))
                self._buf.extend(self.source.read_range(self.payload_start + have_end, fetch_end - have_end))
            else:
                self._buf.clear()
                self._buf_start = payload_off
                fetch_end = max(need_end, min(window_end, payload_off + self.chunk_size))
                self._buf.extend(self.source.read_range(self.payload_start + payload_off, fetch_end - payload_off))
        rel = payload_off - self._buf_start
        return bytes(self._buf[rel : rel + length])


def export_layer_shard(
    container: FitqContainer,
    layer: int,
    out_dir: str | Path,
    *,
    verify_sha: bool = True,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    out_layer_prefix: str = "layers.",
    out_experts_module: str = "ffn.experts",
    skip_existing: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Export one decoder layer's routed experts from a FITQ 1.0 container into
    a canonical ``.fitq``-marked safetensors shard (transposed to kernel order
    ``[K/16, N/16, 2*W]`` int16, split into ``w1``/``w3``/``w2``).

    Output filename: ``L<LL>-fitq-<tag>.safetensors`` (plus a companion
    ``L<LL>-fitq-<tag>.safetensors.json`` receipt).
    """
    lp = container.names["layers"]
    ep = container.names["experts"]
    n_experts = container.num_experts_for_layer(layer)
    if n_experts <= 0:
        raise FitqFormatError(f"layer {layer} has no routed experts in container")

    gu_names = [f"{lp}{layer}.{ep}.{e}.gate_up" for e in range(n_experts)]
    dn_names = [f"{lp}{layer}.{ep}.{e}.down" for e in range(n_experts)]

    # Validate uniform layer geometry/code/rotation/unit before reading payload.
    gu_code = dn_code = None
    gu_unit = dn_unit = None
    rot_in_gu = rot_in_dn = rot_out = None
    hidden = inter = None
    sign_names: set[str] = set()
    for e in range(n_experts):
        gn, dn = gu_names[e], dn_names[e]
        if gn not in container.tensors or dn not in container.tensors:
            raise FitqFormatError(f"layer {layer} expert {e}: missing gate_up or down record")
        gr, dr = container.tensors[gn], container.tensors[dn]
        gc, n2, h, grin, grout, gu = _validate_packed_record(gn, gr)
        dc, h2, i, drin, drout, du = _validate_packed_record(dn, dr)
        if n2 != 2 * i or h != h2:
            raise FitqFormatError(
                f"layer {layer} expert {e}: gate_up {gr['shape']} vs down {dr['shape']}"
            )
        if grin not in SUPPORTED_ROT_IN_GU:
            raise FitqFormatError(f"{gn}: unsupported rot_in={grin} (supported {SUPPORTED_ROT_IN_GU})")
        if drin not in SUPPORTED_ROT_IN_DOWN:
            raise FitqFormatError(f"{dn}: unsupported rot_in={drin} (supported {SUPPORTED_ROT_IN_DOWN})")
        if grout not in SUPPORTED_ROT_OUT or drout not in SUPPORTED_ROT_OUT:
            raise FitqFormatError(f"layer {layer} expert {e}: unsupported rot_out=({grout}, {drout})")
        if gr["sign_in"] is None or dr["sign_in"] is None:
            raise FitqFormatError(f"layer {layer} expert {e}: missing sign_in")
        for s_name, want_n, want_blk in ((gr["sign_in"], h, grin), (dr["sign_in"], i, drin)):
            srec = container.tensors.get(s_name)
            if not isinstance(srec, dict) or srec.get("kind") != "signs":
                raise FitqFormatError(f"{s_name}: missing or non-signs record")
            if srec.get("n") != want_n or srec.get("block") != want_blk:
                raise FitqFormatError(
                    f"{s_name}: (n={srec.get('n')}, block={srec.get('block')}) != ({want_n}, {want_blk})"
                )
        sign_names.add(gr["sign_in"])
        sign_names.add(dr["sign_in"])
        if gu_code is None:
            gu_code, dn_code = gc, dc
            gu_unit, dn_unit = gu, du
            rot_in_gu, rot_in_dn, rot_out = grin, drin, grout
            hidden, inter = h, i
        else:
            if (gc, dc, gu, du, grin, drin, grout, drout, h, i) != (
                gu_code, dn_code, gu_unit, dn_unit, rot_in_gu, rot_in_dn, rot_out, rot_out, hidden, inter
            ):
                raise FitqFormatError(
                    f"layer {layer} expert {e}: heterogeneous expert record metadata "
                    "(not yet supported by uniform-layer shard exporter)"
                )

    assert gu_code and dn_code and hidden and inter
    assert gu_unit is not None and dn_unit is not None
    assert rot_in_gu and rot_in_dn and rot_out
    gu_spec = code_from_name(gu_code)
    dn_spec = code_from_name(dn_code)
    tag = gu_code if gu_code == dn_code else f"{gu_code}d{dn_code}"

    # Pre-build exact safetensors header in numeric expert order 0..E-1.
    meta = {
        "format": "pt",
        "fitq_format": "1.0",
        "fitq_layer": str(layer),
        "fitq_code_gate": gu_code,
        "fitq_code_up": gu_code,
        "fitq_code_down": dn_code,
        "fitq_unit_gate": repr(float(gu_unit)),
        "fitq_unit_up": repr(float(gu_unit)),
        "fitq_unit_down": repr(float(dn_unit)),
        "fitq_rot_in_gu": str(rot_in_gu),
        "fitq_rot_in_down": str(rot_in_dn),
        "fitq_rot_out": str(rot_out),
        "fitq_source_weights_sha256": str(container.meta.get("weights_sha256", "")),
        "fitq_source_signature": str(container.meta.get("signature", "")),
    }
    st_hdr: dict = {"__metadata__": meta}
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def add_tensor(name: str, dtype: str, shape: list[int], itemsize: int) -> None:
        nonlocal cur
        sz = math.prod(shape) * itemsize if shape else itemsize
        st_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + sz]}
        offsets[name] = (cur, sz)
        cur += sz

    for e in range(n_experts):
        base = f"{out_layer_prefix}{layer}.{out_experts_module}.{e}"
        for role in ("w1", "w3"):
            add_tensor(f"{base}.{role}.trellis", "I16", [hidden // 16, inter // 16, gu_spec.trellis_i16_stride], 2)
            add_tensor(f"{base}.{role}.suh", "F16", [hidden], 2)
            add_tensor(f"{base}.{role}.svh", "F16", [inter], 2)
            add_tensor(f"{base}.{role}.fitq", "I32", [], 4)
        add_tensor(f"{base}.w2.trellis", "I16", [inter // 16, hidden // 16, dn_spec.trellis_i16_stride], 2)
        add_tensor(f"{base}.w2.suh", "F16", [inter], 2)
        add_tensor(f"{base}.w2.svh", "F16", [hidden], 2)
        add_tensor(f"{base}.w2.fitq", "I32", [], 4)

    hdr_bytes = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    data_start = 8 + len(hdr_bytes)
    total_file_size = data_start + cur

    out_path = Path(out_dir) / f"L{layer:02d}-fitq-{tag}.safetensors"
    if skip_existing and out_path.is_file() and out_path.with_suffix(".safetensors.json").is_file():
        if out_path.stat().st_size == total_file_size:
            if progress:
                progress(f"L{layer:02d}: skipping existing verified-size {out_path.name}")
            return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    marker_bytes = struct.pack("<I", FITQ_MARKER_U32)

    if progress:
        progress(
            f"L{layer:02d}: exporting {n_experts} experts ({tag}, rot_in={rot_in_gu}/{rot_in_dn}) "
            f"-> {out_path.name} ({total_file_size / 2**30:.2f} GiB)"
        )

    # 1. Fetch & verify all sign_in vectors in merged contiguous reads.
    sign_spans = []
    sign_rec_map: list[tuple[int, int, str]] = []
    for sn in sorted(sign_names):
        srec = container.tensors[sn]
        if srec.get("kind") != "signs":
            raise FitqFormatError(f"{sn}: expected kind='signs'")
        off, ln = srec["parts"]["bits"]
        sign_spans.append((off, off + ln))
        sign_rec_map.append((off, ln, sn))
    sign_rec_map.sort()
    merged_sign_spans = _merge_spans(sign_spans)
    signs_f16: dict[str, bytes] = {}
    for sa, sb in merged_sign_spans:
        blob = container.source.read_range(container.payload_start + sa, sb - sa)
        for off, ln, sn in sign_rec_map:
            if sa <= off and off + ln <= sb:
                raw = blob[off - sa : off - sa + ln]
                if verify_sha and sn in container.tensor_sha256:
                    if hashlib.sha256(raw).hexdigest() != container.tensor_sha256[sn]:
                        raise FitqFormatError(f"tensor_sha256 mismatch for sign record {sn}")
                n_val = int(container.tensors[sn]["n"])
                signs_f16[sn] = unpack_signs_f16(raw, n_val, name=sn).tobytes()

    # 2. Stream all expert packed records in container payload order (sequential HTTP/disk read).
    rec_items: list[tuple[int, int, str, int, bool]] = []
    for e in range(n_experts):
        for is_gu, rname in ((False, dn_names[e]), (True, gu_names[e])):
            parts = container.tensors[rname]["parts"]
            a = min(off for off, _ in parts.values())
            b = max(off + ln for off, ln in parts.values())
            rec_items.append((a, b, rname, e, is_gu))
    rec_items.sort()
    merged_rec_spans = _merge_spans((a, b) for a, b, _, _, _ in rec_items)

    def window_end_for(off: int) -> int:
        for a, b in merged_rec_spans:
            if a <= off < b:
                return b
        return off

    reader = _RangeBuffer(container.source, container.payload_start, chunk_size=chunk_bytes)
    try:
        with tmp_path.open("wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            fout.truncate(total_file_size)

            def write_tensor(tname: str, data: bytes) -> None:
                off, sz = offsets[tname]
                assert len(data) == sz, (tname, len(data), sz)
                fout.seek(data_start + off)
                fout.write(data)

            done = 0
            total_recs = len(rec_items)
            for a, b, rname, e, is_gu in rec_items:
                rec = container.tensors[rname]
                blob = reader.read(a, b - a, window_end_for(a))
                ordered = sorted(rec["parts"].items(), key=lambda kv: kv[0])
                h_sha = hashlib.sha256() if verify_sha else None
                parts_data: dict[str, bytes] = {}
                for pname, (off, ln) in ordered:
                    chunk = blob[off - a : off - a + ln]
                    parts_data[pname] = chunk
                    if h_sha is not None:
                        h_sha.update(chunk)
                if h_sha is not None and rname in container.tensor_sha256:
                    if h_sha.hexdigest() != container.tensor_sha256[rname]:
                        raise FitqFormatError(f"tensor_sha256 mismatch for {rname}")

                base = f"{out_layer_prefix}{layer}.{out_experts_module}.{e}"
                suh_bytes = signs_f16[rec["sign_in"]]
                if is_gu:
                    streams = np.frombuffer(parts_data["streams"], dtype="<u4").reshape(
                        (2 * inter) // 16, hidden // 16, gu_spec.W
                    )
                    svh = pack_svh_f16(parts_data["s_row"], parts_data["out_signs"], 2 * inter, name=rname)
                    half_tiles = inter // 16
                    g_t = np.ascontiguousarray(streams[:half_tiles].transpose(1, 0, 2)).view("<i2")
                    u_t = np.ascontiguousarray(streams[half_tiles:].transpose(1, 0, 2)).view("<i2")
                    write_tensor(f"{base}.w1.trellis", g_t.tobytes())
                    write_tensor(f"{base}.w1.suh", suh_bytes)
                    write_tensor(f"{base}.w1.svh", svh[:inter].tobytes())
                    write_tensor(f"{base}.w1.fitq", marker_bytes)
                    write_tensor(f"{base}.w3.trellis", u_t.tobytes())
                    write_tensor(f"{base}.w3.suh", suh_bytes)
                    write_tensor(f"{base}.w3.svh", svh[inter:].tobytes())
                    write_tensor(f"{base}.w3.fitq", marker_bytes)
                else:
                    streams = np.frombuffer(parts_data["streams"], dtype="<u4").reshape(
                        hidden // 16, inter // 16, dn_spec.W
                    )
                    svh = pack_svh_f16(parts_data["s_row"], parts_data["out_signs"], hidden, name=rname)
                    d_t = np.ascontiguousarray(streams.transpose(1, 0, 2)).view("<i2")
                    write_tensor(f"{base}.w2.trellis", d_t.tobytes())
                    write_tensor(f"{base}.w2.suh", suh_bytes)
                    write_tensor(f"{base}.w2.svh", svh.tobytes())
                    write_tensor(f"{base}.w2.fitq", marker_bytes)

                done += 1
                if progress and (done % 128 == 0 or done == total_recs):
                    progress(f"  L{layer:02d}: {done}/{total_recs} records")
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    receipt = {
        "layer": layer,
        "format": "fitq-1.0",
        "code_gate": gu_code,
        "code_up": gu_code,
        "code_down": dn_code,
        "tag": tag,
        "unit_gate": float(gu_unit),
        "unit_up": float(gu_unit),
        "unit_down": float(dn_unit),
        "rot_in_gu": rot_in_gu,
        "rot_in_down": rot_in_dn,
        "rot_out": rot_out,
        "marker": FITQ_MARKER_U32,
        "num_experts": n_experts,
        "source_weights_sha256": container.meta.get("weights_sha256"),
        "source_signature": container.meta.get("signature"),
        "bytes": total_file_size,
        "verified_sha256": verify_sha,
    }
    out_path.with_suffix(".safetensors.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return out_path
