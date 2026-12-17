#!/usr/bin/env python3
"""import_fitq_shards.py - Export routed-expert safetensors shards from any
FITQ 1.0 ``.fitq`` container (local file/folder or Hugging Face URL).

Example (stream selected layers from a FITQ 1.0 container on Hugging Face
via HTTP Range without downloading the full multi-hundred-GB file):

    python3 tools/import_fitq_shards.py \\
      --src https://huggingface.co/<org>/<repo>/resolve/main/model.fitq \\
      --layers 0-6,13,15,19,23,38 \\
      --out /path/to/fitq-shards
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "overlay" / "vllm_sm80" / "kernels" / "fitq"))

from container import FitqContainer, export_layer_shard, open_source  # type: ignore  # noqa: E402


def parse_layers(spec: str) -> list[int]:
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    if not out:
        raise ValueError("empty --layers specification")
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Import FITQ 1.0 routed-expert shards.")
    ap.add_argument("--src", required=True, help="Local .fitq path/folder or HTTP(S) URL")
    ap.add_argument("--layers", default="", help="Layer indices/ranges, e.g. 0-6,13 (omit for --inspect)")
    ap.add_argument("--out", type=Path, help="Output directory for L<LL>-fitq-<tag>.safetensors")
    ap.add_argument("--chunk-mb", type=int, default=32, help="Streaming read chunk size in MiB (default 32)")
    ap.add_argument("--no-verify", action="store_true", help="Skip header/tensor SHA-256 checks")
    ap.add_argument("--skip-existing", action="store_true", help="Skip layers whose shard+receipt already exist with expected size")
    ap.add_argument("--inspect", action="store_true", help="Verify header and print summary, then exit")
    args = ap.parse_args()

    verify = not args.no_verify
    with open_source(args.src) as src:
        print(f"Opening {args.src} ...", flush=True)
        container = FitqContainer(src, verify_header=verify)
        print(
            f"FITQ 1.0 OK: tensors={len(container.tensors)} "
            f"names={container.names} "
            f"size={container.expected_file_size / 2**30:.2f} GiB "
            f"weights_sha256={container.meta.get('weights_sha256', '')[:16]}...",
            flush=True,
        )
        if args.inspect:
            return
        if not args.layers or args.out is None:
            ap.error("--layers and --out are required unless --inspect is set")
        layers = parse_layers(args.layers)
        for layer in layers:
            path = export_layer_shard(
                container,
                layer,
                args.out,
                verify_sha=verify,
                chunk_bytes=args.chunk_mb * 1024 * 1024,
                skip_existing=args.skip_existing,
                progress=lambda msg: print(msg, flush=True),
            )
            print(f"WROTE {path}", flush=True)


if __name__ == "__main__":
    main()
