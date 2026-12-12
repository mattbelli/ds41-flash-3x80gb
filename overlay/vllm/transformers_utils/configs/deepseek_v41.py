# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import Any

from transformers import PreTrainedConfig


class DeepseekV41Config(PreTrainedConfig):
    """DeepSeek V4.1 config.

    The HF config nests the text model under `text_config` and the vision
    tower under `vision_config`. The vLLM model code (ported from
    `deepseek_v4`) reads flat attributes, so both sub-configs are flattened
    onto the top level here: text fields are exposed as-is, vision fields
    with the `vision_*` naming used by `deepseek_v41.common.vision`.
    """

    model_type = "deepseek_v41"

    def __init__(
        self,
        text_config: dict[str, Any] | None = None,
        vision_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        text_config = dict(text_config or {})
        vision_config = dict(vision_config or {})

        for key, value in text_config.items():
            if key == "model_type":
                continue
            # Skip read-only properties (e.g. is_encoder_decoder)
            attr = getattr(type(self), key, None)
            if isinstance(attr, property) and attr.fset is None:
                continue
            setattr(self, key, value)

        super().__init__(**kwargs)

        # The v4.1 quantization_config carries the expert dtype (or nests it
        # under non_routed_quantization for hybrid EXL3/FITQ checkpoints).
        quant_cfg = getattr(self, "quantization_config", None) or {}
        if not hasattr(self, "expert_dtype"):
            if "expert_dtype" in quant_cfg:
                self.expert_dtype = quant_cfg["expert_dtype"]
            else:
                non_routed = quant_cfg.get("non_routed_quantization") or {}
                if isinstance(non_routed, dict) and "expert_dtype" in non_routed:
                    self.expert_dtype = non_routed["expert_dtype"]

        # [vllm-ampere-next] Optional Engram table directory from env.
        engram_dir = os.environ.get("DSV41_ENGRAM_DIR", "").strip()
        if engram_dir and not getattr(self, "engram_table_dir", None):
            self.engram_table_dir = engram_dir

        # [vllm-ampere-next] TP3 head/group padding (e.g. DSV41_TP_PAD_GROUPS=9:
        # 8 -> 9 groups, 64 -> 72 heads, with sm80_tp_pad zeroing virtual group wo_b).
        pad_groups_raw = os.environ.get("DSV41_TP_PAD_GROUPS", "").strip()
        if pad_groups_raw:
            pad_groups = int(pad_groups_raw)
            ckpt_groups = getattr(self, "dsv41_ckpt_o_groups", None)
            orig_groups = int(
                ckpt_groups if ckpt_groups is not None else getattr(self, "o_groups", 0)
            )
            orig_heads = int(getattr(self, "num_attention_heads", 0))
            if orig_groups > 0 and pad_groups > orig_groups:
                if orig_heads % orig_groups != 0:
                    raise ValueError(
                        f"DSV41_TP_PAD_GROUPS={pad_groups}: num_attention_heads "
                        f"{orig_heads} is not divisible by o_groups {orig_groups}"
                    )
                hpg = orig_heads // orig_groups
                self.dsv41_ckpt_o_groups = orig_groups
                self.o_groups = pad_groups
                self.num_attention_heads = pad_groups * hpg

        vision_n_layers = vision_config.get("num_hidden_layers", 0)
        self.vision_n_layers = vision_n_layers
        self.vision_dim = vision_config.get("hidden_size", 1024)
        self.vision_n_heads = vision_config.get("num_attention_heads", 16)
        self.vision_inter_dim = vision_config.get("intermediate_size", 2816)
        self.vision_patch_size = vision_config.get("patch_size", 14)
        self.vision_rope_theta = vision_config.get("rope_theta", 10000.0)
        self.vision_downsample_ratio = vision_config.get("downsample_ratio", 3)
        self.vision_max_n_token = vision_config.get("max_image_tokens", 1024)
        self.vision_min_pixels = vision_config.get("min_pixels", 295936)
        self.vision_max_wh_ratio = vision_config.get("max_wh_ratio")
