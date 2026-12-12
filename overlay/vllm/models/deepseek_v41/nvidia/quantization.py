# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization methods on NVIDIA GPUs before SM100.

`DeepseekV4FP8Config` asks this module, on CUDA only, for the methods of
the MXFP8 linear layers and of the MXFP4 routed experts:

- On A100 (SM80) and H100 (SM90, except at TP1) the MXFP8 linear layers run
  as BF16 GEMMs on weights dequantized once at load, and decode steps of a few
  rows on an FP8 GEMV kernel that reads a packed copy of the FP8 weights.
- On A100 and H100 the Marlin MXFP4 experts pad the per-rank intermediate
  size to a multiple of 64 instead of 128, and leave their top-k reduction to
  the next mHC boundary. vLLM picks the experts' backend: Marlin on A100,
  Humming on H100 unless `--moe-backend marlin` is given.

Every other GPU gets the stock methods.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

logger = init_logger(__name__)


def _mxfp8_linear_mode() -> str:
    """SM80 dense MXFP8 linear mode (`VLLM_DSV41_MXFP8_LINEAR_MODE`):
    - ``bf16_gemv`` (default): upstream BF16 dequant + packed FP8 GEMV (~3 B/param).
    - ``bf16_only``: BF16 dequant only, no extra packed FP8 GEMV copy (~2 B/param).
    - ``marlin``: stay in Marlin MXFP8 W8A16 (~1.031 B/param, saves ~7.6 GiB/card on
      3x80GB; ``wo_a`` uses vllm_sm80's WoAGroupedGemmMethod or GroupedLinearMethod).
      Under ``marlin``, setting ``DSV41_FP8W_DUAL_BYTES`` (> 0) promotes only small
      dense MXFP8 linears (``N * K <= DSV41_FP8W_DUAL_BYTES``) to BF16 cuBLAS.
    - ``fp8_gemv``: strictly 1.004 B/param packed FP8 weights (`mxfp8_gemv` layout,
      Marlin freed, zero BF16 weight copy). Decode (`M <= DSV41_FP8_GEMV_MAX_M`)
      runs `mxfp8_gemv` directly at peak HBM bandwidth; prefill (`M > max_m`)
      dequantizes on-the-fly into a transient <=32 MiB BF16 scratch (chunked along
      N for >16 MiB weights) and runs cuBLAS BF16 GEMM.
    """
    mode = os.environ.get("VLLM_DSV41_MXFP8_LINEAR_MODE", "bf16_gemv").strip().lower()
    if mode not in ("bf16_gemv", "bf16_only", "marlin", "fp8_gemv"):
        raise ValueError(
            "VLLM_DSV41_MXFP8_LINEAR_MODE must be fp8_gemv, marlin, bf16_only, "
            f"or bf16_gemv; got {mode!r}"
        )
    return mode


def fp8_gemv_max_m() -> int:
    """Decode row threshold ``DSV41_FP8_GEMV_MAX_M`` for
    ``VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv`` (default 24, valid 1..48)."""
    raw = os.environ.get("DSV41_FP8_GEMV_MAX_M", "").strip()
    if not raw:
        return GEMV_MAX_ROWS
    val = int(raw)
    if not (1 <= val <= 48):
        raise ValueError(f"DSV41_FP8_GEMV_MAX_M must be in 1..48, got {val}")
    return val


def fp8_gemv_scratch_bytes() -> int:
    """Maximum transient BF16 scratch size per prefill dequant chunk in bytes
    (``DSV41_FP8_GEMV_SCRATCH_MB``, default 32 MiB)."""
    raw = os.environ.get("DSV41_FP8_GEMV_SCRATCH_MB", "").strip()
    if not raw:
        return 32 * 1024 * 1024
    mb = int(raw)
    if mb < 4:
        raise ValueError(f"DSV41_FP8_GEMV_SCRATCH_MB must be >= 4, got {mb}")
    return mb * 1024 * 1024


def estimate_fp8_gemv_vram(
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    scratch_bytes: int = 32 * 1024 * 1024,
) -> dict[str, int]:
    """Compute exact per-rank persistent weight VRAM and peak transient prefill
    scratch for ``VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv`` across dense MXFP8
    ``(N, K)`` shapes, compared against Marlin MXFP8."""
    eligible = 0
    packed_bytes = 0
    factor_bytes = 0
    counter_bytes = 0
    marlin_weight_bytes = 0
    marlin_scale_bytes = 0
    peak_scratch_bytes = 0
    for n, k in shapes:
        n, k = int(n), int(k)
        wb = n * k
        ms = n * (k // 32)
        marlin_weight_bytes += wb
        marlin_scale_bytes += ms
        if n > 0 and k > 0 and n % 32 == 0 and k % 32 == 0:
            eligible += 1
            packed_bytes += wb
            factor_bytes += (n // 32) * (k // 32) * 4
            counter_bytes += (n // 16) * 4
            full_bf16 = wb * 2
            if full_bf16 <= scratch_bytes:
                peak_scratch_bytes = max(peak_scratch_bytes, full_bf16)
            else:
                chunk_rows = max(32, (scratch_bytes // (2 * k)) // 32 * 32)
                peak_scratch_bytes = max(peak_scratch_bytes, chunk_rows * k * 2)
        else:
            packed_bytes += wb
            factor_bytes += ms
    total_persistent = packed_bytes + factor_bytes + counter_bytes
    total_marlin = marlin_weight_bytes + marlin_scale_bytes
    return {
        "total_layers": len(shapes),
        "eligible_layers": eligible,
        "packed_weight_bytes": packed_bytes,
        "factor_bytes": factor_bytes,
        "counter_bytes": counter_bytes,
        "total_persistent_bytes": total_persistent,
        "marlin_baseline_bytes": total_marlin,
        "delta_vs_marlin_bytes": total_persistent - total_marlin,
        "peak_transient_scratch_bytes": peak_scratch_bytes,
    }


def fp8w_dual_bytes() -> int:
    """Maximum per-rank FP8 weight size (``N * K`` bytes) promoted to BF16 cuBLAS
    under ``VLLM_DSV41_MXFP8_LINEAR_MODE=marlin`` (``DSV41_FP8W_DUAL_BYTES``).
    0 (default when unset) disables small-GEMM BF16 promotion so every dense MXFP8
    linear stays strictly at 1 B/param Marlin."""
    raw = os.environ.get("DSV41_FP8W_DUAL_BYTES", "").strip()
    if not raw:
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(f"DSV41_FP8W_DUAL_BYTES must be >= 0, got {val}")
    return val


def fp8w_dual_max_m() -> int:
    """Optional row-count cap ``DSV41_FP8W_DUAL_MAX_M`` for ``DSV41_FP8W_DUAL_BYTES``.
    - ``0`` (default): BF16 replaces Marlin for promoted small linears (runs fast
      cuBLAS BF16 at all M and frees the Marlin FP8 weight -> net ~+0.97 B/param).
    - ``> 0``: strict dual-weight mode (retains Marlin for ``M > max_m`` and uses
      the BF16 copy for low-M decode ``M <= max_m`` -> net +2 B/param)."""
    raw = os.environ.get("DSV41_FP8W_DUAL_MAX_M", "").strip()
    if not raw:
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(f"DSV41_FP8W_DUAL_MAX_M must be >= 0, got {val}")
    return val


def estimate_dual_bf16_vram(
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    dual_bytes: int,
    dual_max_m: int = 0,
) -> dict[str, int]:
    """Compute exact per-rank VRAM delta for ``DSV41_FP8W_DUAL_BYTES`` given
    a list of per-rank ``(N, K)`` MXFP8 linear weight shapes."""
    selected = 0
    fp8_bytes = 0
    scale_bytes = 0
    bf16_bytes = 0
    for n, k in shapes:
        wb = int(n) * int(k)
        if 0 < wb <= dual_bytes:
            selected += 1
            fp8_bytes += wb
            scale_bytes += int(n) * (int(k) // 32)
            bf16_bytes += wb * 2
    if dual_max_m > 0:
        # Strict dual mode retains Marlin FP8 weight + scales and adds BF16 weight.
        net_extra_bytes = bf16_bytes
    else:
        # Replace mode frees Marlin FP8 weight; scales remain tiny (Emulation keeps
        # weight_scale for shape/dtype asserts, so net extra is bf16 - fp8 = +1 B/param).
        net_extra_bytes = bf16_bytes - fp8_bytes
    return {
        "total_layers": len(shapes),
        "selected_layers": selected,
        "fp8_bytes": fp8_bytes,
        "scale_bytes": scale_bytes,
        "bf16_bytes": bf16_bytes,
        "net_extra_bytes": net_extra_bytes,
    }


def mxfp8_linear_as_bf16() -> bool:
    """Whether the MXFP8 linear layers run as BF16 GEMMs: on A100 (SM80) and
    H100 (SM90), whose MXFP8 kernels (Marlin, Humming) are slower than cuBLAS
    on the weights dequantized once at load at decode sizes. SM80 honors
    ``VLLM_DSV41_MXFP8_LINEAR_MODE=marlin`` to stay in 1 B/param Marlin MXFP8
    when VRAM is tight (e.g. 3x 80 GB TP3); SM90 only when no MXFP8 linear
    backend is requested explicitly and not at TP1."""
    if current_platform.is_device_capability(80):
        return _mxfp8_linear_mode() in ("bf16_gemv", "bf16_only")
    if not current_platform.is_device_capability(90):
        return False
    if get_tensor_model_parallel_world_size() == 1:
        return False
    kernel_config = get_current_vllm_config().kernel_config
    overrides = kernel_config.linear_backend_per_quant or {}
    return (overrides.get("mxfp8") or kernel_config.linear_backend) == "auto"


# Decode steps of at most this many rows run the MXFP8 linear layers on the
# FP8 GEMV kernel (``specialized_decode/ampere/gemv.py``), which reads the FP8
# weights, half the bytes of the BF16 copy. Larger steps and prefill keep
# cuBLAS on the BF16 copy. On H100 at TP8 a layer's dense GEMMs take 0.65x
# cuBLAS's time at 6 rows, 0.71x at 12 and 0.77x at 24, and about the same
# time at 48. The packed copy costs N x K bytes per layer (about 29 MB per
# decoder layer, 1.2 GB per GPU at TP8), taken from the KV cache.
GEMV_MAX_ROWS = 24


def pack_for_gemv(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV kernel's copy of an MXFP8 weight `[N, K]` with row-expanded
    UE8M0 scales `[N, K / 32]`, or None for a weight it cannot take: a
    shape that is not whole 32 x 32 blocks, scales that differ within a block's
    rows, or a scale above `2^7`."""
    from .specialized_decode.ampere.gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


@functools.cache
def bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` with the MXFP8 weights dequantized to BF16 at
    load (the emulation kernel) instead of the platform's MXFP8 kernel, and
    decode steps of at most `GEMV_MAX_ROWS` rows on the FP8 GEMV kernel."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )

    from .specialized_decode.ampere.gemv import mxfp8_gemv

    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        # The packed weights, their scale factors and their own ticket
        # counters (one per 16 rows; projections of one layer run on several
        # streams at once), or None when the GEMV cannot take the weight.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            if self.config.bmm_batch_size is None and _mxfp8_linear_mode() != "bf16_only":
                packed = pack_for_gemv(weight.data, scales.data)
            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A reload of the weights (reload_weights, a weight update in
                # RL) runs this again, and captured CUDA graphs read the first
                # packed copy by its address: write the new one into it. (A
                # reload in the kernel's own format copies only the layer's
                # parameters and leaves the packed copy as it was.)
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                self.gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= GEMV_MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                blocks, factors, counters = self.gemv
                return mxfp8_gemv(x, blocks, factors, counters=counters)
            return super().apply_weights(layer, x, bias)

    class BF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """The MXFP8 linear layer as a BF16 GEMM on dequantized weights."""

        # As declared by `ModelOptLinearMethod`, which holds any selected
        # kernel; mypy would otherwise type it from the assignment below.
        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers: BF16 GEMMs on weights "
                "dequantized at load, FP8 GEMV up to %d rows, in place of %s",
                GEMV_MAX_ROWS,
                type(self.kernel).__name__,
            )
            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod


@functools.cache
def small_dual_bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` under ``VLLM_DSV41_MXFP8_LINEAR_MODE=marlin`` that
    promotes only small dense MXFP8 linears (``N * K <= DSV41_FP8W_DUAL_BYTES``)
    to BF16 cuBLAS while keeping all larger matrices strictly at 1 B/param Marlin."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.marlin import (
        MarlinMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        dequant_mxfp8_to_bf16,
    )

    class DualBF16MarlinMxfp8LinearKernel(MarlinMxfp8LinearKernel):
        """Retains Marlin MXFP8 for ``M > max_m`` and keeps a load-time dequantized
        BF16 copy for low-M decode (``M <= max_m``) via cuBLAS ``F.linear``."""

        def __init__(self, c: Mxfp8LinearLayerConfig, max_m: int) -> None:
            super().__init__(c)
            self.max_m = int(max_m)
            self.bf16_weight: torch.Tensor | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight = layer.weight.data
            n, k = weight.shape
            scale_k = k // MXFP8_BLOCK_SIZE
            weight_scale = layer.weight_scale.data[:n, :scale_k].contiguous()
            w_bf16 = dequant_mxfp8_to_bf16(weight.contiguous(), weight_scale).contiguous()
            if self.bf16_weight is not None:
                # Preserve tensor address across weight reloads for CUDA graphs.
                self.bf16_weight.copy_(w_bf16)
            else:
                self.bf16_weight = w_bf16
            super().process_weights_after_loading(layer)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self.bf16_weight is not None:
                rows = x.reshape(-1, x.shape[-1]).shape[0]
                if 0 < rows <= self.max_m:
                    out = torch.nn.functional.linear(
                        x, self.bf16_weight.to(x.dtype), bias
                    )
                    return out.to(x.dtype)
            return super().apply_weights(layer, x, bias)

    _logged_shapes: set[tuple[int, int, int, int]] = set()

    class SmallDualBF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """Marlin MXFP8 for large matrices; BF16 cuBLAS for small matrices with
        ``N * K <= DSV41_FP8W_DUAL_BYTES``."""

        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            dual_bytes = fp8w_dual_bytes()
            if dual_bytes <= 0 or getattr(layer, "bmm_batch_size", None) is not None:
                return
            weight_shape = self.fmt.kernel_weight_shape(layer)
            n, k = int(weight_shape[0]), int(weight_shape[1])
            fp8_bytes = n * k
            if fp8_bytes <= 0 or fp8_bytes > dual_bytes:
                return
            max_m = fp8w_dual_max_m()
            cfg = Mxfp8LinearLayerConfig(
                weight_shape=(n, k),
                bmm_batch_size=None,
            )
            if max_m > 0:
                self.kernel = DualBF16MarlinMxfp8LinearKernel(cfg, max_m=max_m)
                mode_desc = f"dual BF16 (M<={max_m}) + Marlin (+2 B/param)"
            else:
                self.kernel = EmulationMxfp8LinearKernel(cfg)
                mode_desc = "BF16 cuBLAS replace (+1 B/param net, Marlin freed)"
            key = (n, k, dual_bytes, max_m)
            if key not in _logged_shapes:
                _logged_shapes.add(key)
                logger.info(
                    "DSV41 small-GEMM BF16 promotion (DSV41_FP8W_DUAL_BYTES=%d): "
                    "shape=(%d, %d) fp8=%.2f MiB -> %s",
                    dual_bytes,
                    n,
                    k,
                    fp8_bytes / (1024 * 1024),
                    mode_desc,
                )

    return SmallDualBF16Mxfp8LinearMethod


@functools.cache
def packed_fp8_gemv_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """Strictly 1 B/param MXFP8 linear method for SM80
    (``VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv``): stores only the single
    `mxfp8_gemv`-packed FP8 weight (`1.000 B/param`) + block-32 BF16x2 scale
    factors (`0.0039 B/param`, 8x smaller than Marlin's row-expanded scales).
    Decode (`M <= DSV41_FP8_GEMV_MAX_M`) runs `mxfp8_gemv` directly; prefill
    (`M > max_m`) dequantizes on-the-fly into transient `<= 32 MiB` BF16
    scratch (chunked along N for weights > 16 MiB) and runs cuBLAS BF16 GEMM."""
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
        kMxfp8Static,
    )
    from vllm.model_executor.utils import replace_parameter
    from vllm_sm80.kernels.mxfp8_packed_dequant import dequant_packed_mxfp8_to_bf16

    from .specialized_decode.ampere.gemv import GROUP, mxfp8_gemv

    class PackedMxfp8GemvLinearKernel(Mxfp8LinearKernel):
        """Single-copy 1 B/param packed FP8 GEMV decode + transient scratch BF16
        cuBLAS prefill (zero Marlin duplicate, zero permanent BF16 copy)."""

        def __init__(
            self,
            c: Mxfp8LinearLayerConfig,
            fallback_kernel: Any,
            max_m: int,
            scratch_bytes: int,
        ) -> None:
            super().__init__(c)
            self.fallback_kernel = fallback_kernel
            self.max_m = int(max_m)
            self.scratch_bytes = int(scratch_bytes)
            self.counters: torch.Tensor | None = None
            self._use_fallback = False

        @classmethod
        def executed_activation_key(
            cls, activation_quant_key: QuantKey | None
        ) -> QuantKey | None:
            return None

        @classmethod
        def _supports_quant_scheme(
            cls, weight_key: QuantKey | None, activation_key: QuantKey | None
        ) -> bool:
            return weight_key == kMxfp8Static and activation_key in (
                None,
                kMxfp8Dynamic,
            )

        @classmethod
        def is_supported(
            cls, compute_capability: int | None = None
        ) -> tuple[bool, str | None]:
            return True, None

        @classmethod
        def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
            n, k = c.weight_shape
            if n <= 0 or k <= 0 or n % GROUP != 0 or k % GROUP != 0:
                return (
                    False,
                    f"PackedMxfp8Gemv requires N, K divisible by {GROUP}, got ({n}, {k})",
                )
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight = layer.weight.data
            scales = layer.weight_scale.data
            packed = pack_for_gemv(weight, scales)
            if packed is None:
                if self.counters is not None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit packed FP8 GEMV"
                    )
                self._use_fallback = True
                logger.warning(
                    "PackedMxfp8Gemv fallback to %s for shape=%s (scales incompatible)",
                    type(self.fallback_kernel).__name__,
                    tuple(weight.shape),
                )
                self.fallback_kernel.process_weights_after_loading(layer)
                return
            blocks, factors = packed
            if (
                self.counters is not None
                and layer.weight.shape == blocks.shape
                and layer.weight.dtype == blocks.dtype
            ):
                # In-place weight reload: preserve parameter addresses for CUDA graphs.
                layer.weight.data.copy_(blocks)
                layer.weight_scale.data.copy_(factors)
            else:
                # Replace raw FP8 weight & row-expanded scales so old copies are freed.
                replace_parameter(layer, "weight", blocks.contiguous())
                replace_parameter(layer, "weight_scale", factors.contiguous())
                self.counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )

        def _apply_dequant_cublas(
            self,
            layer: torch.nn.Module,
            x2: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> torch.Tensor:
            packed = layer.weight
            factors = layer.weight_scale
            n = packed.shape[0] * 16
            k = packed.shape[1] * 32
            if n * k * 2 <= self.scratch_bytes:
                w_bf16 = dequant_packed_mxfp8_to_bf16(packed, factors)
                out = torch.nn.functional.linear(x2, w_bf16.to(x2.dtype), bias)
                return out.to(x2.dtype)
            # Chunk along N in multiples of 32 rows so transient scratch stays
            # strictly <= scratch_bytes (e.g. engram.wkv 150 MiB -> <= 32 MiB).
            chunk_rows = max(32, (self.scratch_bytes // (2 * k)) // 32 * 32)
            scratch = torch.empty((chunk_rows, k), dtype=torch.bfloat16, device=x2.device)
            out = torch.empty((x2.shape[0], n), dtype=x2.dtype, device=x2.device)
            for row0 in range(0, n, chunk_rows):
                row1 = min(row0 + chunk_rows, n)
                cur = row1 - row0
                t0, t1 = row0 // 16, row1 // 16
                s0, s1 = row0 // 32, row1 // 32
                w_slice = dequant_packed_mxfp8_to_bf16(
                    packed[t0:t1], factors[s0:s1], out=scratch[:cur]
                )
                b_slice = None if bias is None else bias[row0:row1]
                out[:, row0:row1] = torch.nn.functional.linear(
                    x2, w_slice.to(x2.dtype), b_slice
                ).to(x2.dtype)
            return out

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self._use_fallback:
                return self.fallback_kernel.apply_weights(layer, x, bias)
            x2 = x.reshape(-1, x.shape[-1])
            rows = x2.shape[0]
            n = layer.weight.shape[0] * 16
            if rows == 0:
                return x.new_empty((*x.shape[:-1], n))
            if (
                x2.is_cuda
                and x2.dtype == torch.bfloat16
                and rows <= self.max_m
            ):
                if (
                    x2.stride(1) != 1
                    or x2.stride(0) % 8 != 0
                    or x2.data_ptr() % 16 != 0
                ):
                    x2 = x2.contiguous()
                out = mxfp8_gemv(
                    x2, layer.weight, layer.weight_scale, counters=self.counters
                )
                if bias is not None:
                    out = out + bias
                return out.view(*x.shape[:-1], n)
            out = self._apply_dequant_cublas(layer, x2, bias)
            return out.view(*x.shape[:-1], n)

    class PackedFp8GemvMxfp8LinearMethod(ModelOptLinearMethod):
        """1 B/param packed FP8 GEMV decode + <=32 MiB transient scratch prefill."""

        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            if getattr(layer, "bmm_batch_size", None) is not None:
                return
            weight_shape = self.fmt.kernel_weight_shape(layer)
            n, k = int(weight_shape[0]), int(weight_shape[1])
            cfg = Mxfp8LinearLayerConfig(
                weight_shape=(n, k),
                bmm_batch_size=None,
            )
            ok, _ = PackedMxfp8GemvLinearKernel.can_implement(cfg)
            if not ok:
                return
            max_m = fp8_gemv_max_m()
            scratch_bytes = fp8_gemv_scratch_bytes()
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers (VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv): "
                "1.004 B/param packed FP8 GEMV for M<=%d, transient <=%d MiB BF16 scratch "
                "+ cuBLAS for M>%d (replacing %s; zero duplicate weights)",
                max_m,
                scratch_bytes >> 20,
                max_m,
                type(self.kernel).__name__,
            )
            self.kernel = PackedMxfp8GemvLinearKernel(
                cfg,
                fallback_kernel=self.kernel,
                max_m=max_m,
                scratch_bytes=scratch_bytes,
            )

        def dequantize_weight(self, layer: torch.nn.Module) -> torch.Tensor:
            if (
                isinstance(self.kernel, PackedMxfp8GemvLinearKernel)
                and not self.kernel._use_fallback
            ):
                return dequant_packed_mxfp8_to_bf16(layer.weight, layer.weight_scale)
            return super().dequantize_weight(layer)

    return PackedFp8GemvMxfp8LinearMethod


def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`,
    1 B/param `fp8_gemv`, or small-GEMM BF16 promotion under `marlin`)."""
    if mxfp8_linear_as_bf16():
        return bf16_mxfp8_linear_method_cls()
    if current_platform.is_device_capability(80):
        if _mxfp8_linear_mode() == "fp8_gemv":
            return packed_fp8_gemv_mxfp8_linear_method_cls()
        if fp8w_dual_bytes() > 0:
            return small_dual_bf16_mxfp8_linear_method_cls()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    return ModelOptLinearMethod


@functools.cache
def _identity_index(device: torch.device, length: int) -> torch.Tensor:
    """`arange(length)` as INT32 on `device`, one copy per process: a
    weight reload rebuilds the experts, and the captured CUDA graphs keep
    reading this address."""
    return torch.arange(length, dtype=torch.int32, device=device)


class DeferringMarlinExperts(MarlinExperts):
    """Marlin's experts that can leave the top-k reduction to the next mHC
    boundary's fused all-reduce (`AllReduceMHC.finalize`), as SM100's
    TRT-LLM-Gen experts do: when the layer's config defers a call, GEMM2
    writes its rows unweighted, one per route, and the boundary weights and
    sums them and adds the shared output inside the all-reduce. The rows are
    in route order, so the boundary's row index is the identity: one copy
    per device (`_identity_index`) serves every deferred call (Marlin's
    `post_gemm2_hook` path would build it with a kernel per call)."""

    route_index: torch.Tensor | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0 and self.w1_scale is not None
            self.route_index = _identity_index(
                self.w1_scale.device, max_num_tokens * self.moe_config.experts_per_token
            )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
            super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return None
        if (
            self.post_gemm2_hook is not None
            or self._lora_context is not None
            or apply_router_weight_on_input
            or expert_map is not None
        ):
            raise NotImplementedError(
                "A deferred Marlin call takes no post-GEMM2 hook, LoRA, router "
                "weights on the input or expert map."
            )
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.route_index is not None
        routes: list[torch.Tensor] = []
        # As MarlinExperts.apply, but GEMM2 leaves its rows unweighted and
        # moe_sum keeps them.
        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=lambda rows, *_: routes.append(rows),
            output=output,
            # Swapped as in MarlinExperts.apply (see workspace_shapes).
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=False,
        )
        num_routes = topk_ids.numel()
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes[0].view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
        )


class MarlinMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM80 and SM90: with the Marlin backend, the
    per-rank intermediate size is padded to a multiple of 64 instead of 128.

    Marlin's MXFP4 path rounds the intermediate size up to 128, but Marlin
    needs only 64, its smallest N tile of GEMM1 and K tile of GEMM2 (as
    `marlin_moe_padded_intermediate` states). At TP8 the 2304-wide experts
    leave 288 columns per rank: 384 with 128, so a quarter of every expert's
    bytes are zeros, and 320 with 64. The padded weights are zero, so the
    products are unchanged; only FP32 summation orders change (GEMM2's K
    split, and how the GEMMs split their work across SMs).

    The backend is vLLM's choice: Marlin on SM80; on SM90, Humming with block
    FP8 activations unless `--moe-backend marlin` is given."""

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability(80)
        ) and self.experts_cls is MarlinExperts:
            # SM90 fuses the TP all-reduce into the mHC boundaries and SM80
            # reduces at them with its own kernel; both can take the top-k
            # reduction too.
            self.experts_cls = DeferringMarlinExperts

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        """The stock sizes, except the Marlin intermediate size (class
        docstring)."""
        hidden_size, rounded = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if self.mxfp4_backend == Mxfp4MoeBackend.MARLIN:
            rounded = round_up(intermediate_size_per_partition, 64)
        return hidden_size, rounded


def mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
    """The method of the MXFP4 routed experts: `MarlinMxfp4MoEMethod`
    on A100 (SM80) and H100 (SM90), the stock method elsewhere, with the
    checkpoint's MXFP8 activation."""
    method_cls = (
        MarlinMxfp4MoEMethod
        if current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
        else Mxfp4MoEMethod
    )
    return method_cls(moe, activation_key=kMxfp8Dynamic)
