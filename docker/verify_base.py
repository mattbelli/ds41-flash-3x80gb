#!/usr/bin/env python3
"""CPU-only verification gate run at the end of Dockerfile.base."""
from pathlib import Path
import lmcache
import torch
import triton
import vllm
import vllm_sm80
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

sm80_dir = Path(vllm_sm80.__file__).resolve().parent
exl3_so = sm80_dir / "_exl3_C.abi3.so"
marlin_so = sm80_dir / "_ampere_marlin_C.abi3.so"
assert exl3_so.is_file(), f"missing {exl3_so}"
assert marlin_so.is_file(), f"missing {marlin_so}"
torch.ops.load_library(str(exl3_so))
torch.ops.load_library(str(marlin_so))
print(
    "BASE_VERIFY_OK:",
    f"vllm={vllm.__version__}",
    f"torch={torch.__version__}",
    f"triton={triton.__version__}",
    f"lmcache={lmcache.__version__}",
    f"offload={OffloadingConnector.__name__}",
    f"exl3_so={exl3_so.stat().st_size}",
    f"marlin_so={marlin_so.stat().st_size}",
)
