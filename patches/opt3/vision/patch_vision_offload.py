#!/usr/bin/env python3
"""patch_vision_offload.py SITE_PACKAGES [--check]

ds41-opt3 (opt3-mxfp4) Task 1: VLLM_DSV41_OFFLOAD_VISION_EMBED + VLLM_DSV41_IN_GRAPH_TEXT_EMBED for the
DeepSeek-V4.1 VL wrapper (vllm/models/deepseek_v4_1/nvidia/vl_model.py) and the V1 GPU model runner.
Both switches default off; with them off every patched site takes the original code path (one bool read per
image call / per step). Behaviour with them on: see vision_offload.py (installed next to the model).

  vl_model.py         towers built on the host; pinned + per-call upload hooks after loading; image calls run
                      in a session; forward embeds input_ids itself when the runner passes inputs_embeds=None
  gpu_model_runner.py text-only steps skip the eager embed + copy and pass inputs_embeds=None (also in the
                      dummy / capture runs, so the decode graphs contain the embedding); a step that still carries
                      image rows never replays a CUDA graph
Each anchor must match exactly once; re-running on a patched tree changes nothing (exit 0); --check only verifies
(unpatched: anchors present; patched: every marker present and the module installed).
"""
import os
import shutil
import sys

MARK = "[dsv41-vision-offload]"
HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = "vision_offload.py"

VL = "vllm/models/deepseek_v4_1/nvidia/vl_model.py"
RUNNER = "vllm/v1/worker/gpu_model_runner.py"
MOD_DST = "vllm/models/deepseek_v4_1/common/vision_offload.py"

# ----------------------------------------------------------------------------------------------- vl_model.py
VL_EDITS = [
    ("import", '''from .model import (
    DeepseekV41LLMForCausalLM,
    _linear_scale_param_name,
    _make_deepseek_v4_weights_mapper,
)
''', f'''from .model import (
    DeepseekV41LLMForCausalLM,
    _linear_scale_param_name,
    _make_deepseek_v4_weights_mapper,
)
from ..common import vision_offload as _dsv41_vo  # {MARK}
'''),
    ("towers on host", '''        with self._mark_tower_model(vllm_config, {"image"}):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            self.vision = DeepseekV4ViT(config)
            self.aligner = DeepseekV4Aligner(config)
''', f'''        # {MARK} VLLM_DSV41_OFFLOAD_VISION_EMBED=1: ViT + aligner are built (and stay) in host RAM;
        # VLLM_DSV41_IN_GRAPH_TEXT_EMBED: forward() embeds input_ids when the runner passes no inputs_embeds.
        self._dsv41_offload = _dsv41_vo.offload_requested(vllm_config)
        self._dsv41_towers = None
        self.dsv41_in_graph_text_embed = _dsv41_vo.in_graph_text_embed_enabled()
        with self._mark_tower_model(vllm_config, {{"image"}}):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            with _dsv41_vo.build_device(self._dsv41_offload):
                self.vision = DeepseekV4ViT(config)
                self.aligner = DeepseekV4Aligner(config)
'''),
    ("image session", '''    def _process_image_input(
        self,
        image_input: DeepseekV4VLImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
''', f'''    def _process_image_input(
        self,
        image_input: DeepseekV4VLImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
        # {MARK} offloaded towers visit the GPU for this call only
        towers = getattr(self, "_dsv41_towers", None)
        if towers is None:
            return self._dsv41_process_image_input(image_input)
        with towers.session():
            return self._dsv41_process_image_input(image_input)

    def _dsv41_process_image_input(
        self,
        image_input: DeepseekV4VLImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
'''),
    ("in-graph embed", '''    ) -> torch.Tensor:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
''', f'''    ) -> torch.Tensor:
        # {MARK} in-graph text embed: same masked_fill + vocab-parallel lookup as the runner's eager
        # embed_input_ids, but inside this forward (and so inside the captured decode graphs)
        if (
            inputs_embeds is None
            and intermediate_tensors is None
            and input_ids is not None
            and getattr(self, "dsv41_in_graph_text_embed", False)
        ):
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
'''),
    ("post-load", '''    def process_weights_after_loading(self) -> None:
        # Model-level post-load hook (called by the loader after any load
        # format). Under DummyModelLoader the child's load_weights — and
        # hence its finalize step — is bypassed, so run it here instead.
        if getattr(self, "_weights_finalized", False):
            return
''', f'''    def _dsv41_finalize_towers(self) -> None:
        # {MARK} pin the host towers and install their per-call upload hooks (idempotent)
        if getattr(self, "_dsv41_offload", False) and getattr(self, "_dsv41_towers", None) is None:
            self._dsv41_towers = _dsv41_vo.HostTowers.install(
                {{"vision": self.vision, "aligner": self.aligner}}
            )

    def process_weights_after_loading(self) -> None:
        # Model-level post-load hook (called by the loader after any load
        # format). Under DummyModelLoader the child's load_weights — and
        # hence its finalize step — is bypassed, so run it here instead.
        self._dsv41_finalize_towers()  # {MARK}
        if getattr(self, "_weights_finalized", False):
            return
'''),
]

# ----------------------------------------------------------------------------------------------- gpu_model_runner.py
RUNNER_EDITS = [
    ("helpers", '''    def _prepare_mm_inputs(
        self, num_tokens: int
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
''', f'''    # {MARK} VLLM_DSV41_IN_GRAPH_TEXT_EMBED (see vllm/models/deepseek_v4_1/common/vision_offload.py):
    # text-only steps pass inputs_embeds=None and the model embeds input_ids in its forward / CUDA graph.
    def _dsv41_igte(self) -> bool:
        v = self.__dict__.get("_dsv41_igte_v")
        if v is None:
            if "model" not in self.__dict__:
                return False
            m = self.get_model()
            want = bool(getattr(m, "dsv41_in_graph_text_embed", False))
            v = (
                want
                and self.supports_mm_inputs
                and bool(getattr(m, "requires_raw_input_tokens", False))
                and not self.model_config.is_encoder_decoder
                and self.compilation_config.mode == CompilationMode.NONE
            )
            self._dsv41_igte_v = v
            if want:
                logger.info(
                    "DSV41 in-graph text embed: %s",
                    "on (text-only steps embed inside the model / decode CUDA graphs)"
                    if v
                    else "off (needs a multimodal model with raw input ids and compilation mode NONE)",
                )
        return v

    def _dsv41_igte_guard(
        self, inputs_embeds: torch.Tensor | None, cudagraph_mode: CUDAGraphMode
    ) -> CUDAGraphMode:
        # Graphs are captured with the in-graph embedding: a step that carries image rows (inputs_embeds) must
        # run eagerly. Image spans are prefill-shaped, so this never fires in practice; it is a guard.
        if (
            inputs_embeds is not None
            and cudagraph_mode != CUDAGraphMode.NONE
            and self._dsv41_igte()
        ):
            logger.warning_once(
                "DSV41 in-graph text embed: a step with image rows was dispatched to a CUDA graph; "
                "running it eagerly"
            )
            return CUDAGraphMode.NONE
        return cudagraph_mode

    def _prepare_mm_inputs(
        self, num_tokens: int
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
'''),
    ("preprocess flag", '''            # NOTE(woosuk): To unify token ids and soft tokens (vision
            # embeddings), we always use embeddings (rather than token ids)
            # as input to the multimodal model, even when the input is text.
            if self.enable_prompt_embeds and self.input_batch.req_prompt_embeds:
''', f'''            # NOTE(woosuk): To unify token ids and soft tokens (vision
            # embeddings), we always use embeddings (rather than token ids)
            # as input to the multimodal model, even when the input is text.
            _dsv41_text_only = False  # {MARK}
            if self.enable_prompt_embeds and self.input_batch.req_prompt_embeds:
'''),
    ("preprocess text-only", '''            else:
                inputs_embeds_scheduled = self.model.embed_input_ids(
                    self.input_ids.gpu[:num_scheduled_tokens],
                    multimodal_embeddings=mm_embeds,
                    is_multimodal=is_mm_embed,
                )

                # TODO(woosuk): Avoid the copy. Optimize.
                self.inputs_embeds.gpu[:num_scheduled_tokens].copy_(
                    inputs_embeds_scheduled
                )

            input_ids, inputs_embeds = self._prepare_mm_inputs(num_input_tokens)
''', f'''            elif not mm_embeds and self._dsv41_igte():
                # {MARK} no image rows in this step: the model embeds input_ids
                # inside its forward (captured in the decode graphs); no eager embed + copy.
                _dsv41_text_only = True
            else:
                inputs_embeds_scheduled = self.model.embed_input_ids(
                    self.input_ids.gpu[:num_scheduled_tokens],
                    multimodal_embeddings=mm_embeds,
                    is_multimodal=is_mm_embed,
                )

                # TODO(woosuk): Avoid the copy. Optimize.
                self.inputs_embeds.gpu[:num_scheduled_tokens].copy_(
                    inputs_embeds_scheduled
                )

            input_ids, inputs_embeds = self._prepare_mm_inputs(num_input_tokens)
            if _dsv41_text_only:  # {MARK}
                input_ids, inputs_embeds = self.input_ids.gpu[:num_input_tokens], None
'''),
    ("execute guard", '''            ) = self._preprocess(
                scheduler_output, num_tokens_padded, intermediate_tensors
            )
''', f'''            ) = self._preprocess(
                scheduler_output, num_tokens_padded, intermediate_tensors
            )
            cudagraph_mode = self._dsv41_igte_guard(inputs_embeds, cudagraph_mode)  # {MARK}
'''),
    ("dummy run", '''            if self.supports_mm_inputs and not self.model_config.is_encoder_decoder:
                input_ids, inputs_embeds = self._prepare_mm_inputs(num_tokens_padded)
''', f'''            if self.supports_mm_inputs and not self.model_config.is_encoder_decoder:
                input_ids, inputs_embeds = self._prepare_mm_inputs(num_tokens_padded)
                if self._dsv41_igte():  # {MARK} capture / profile with the in-graph embedding
                    input_ids, inputs_embeds = self.input_ids.gpu[:num_tokens_padded], None
'''),
]

FILES = [(VL, VL_EDITS), (RUNNER, RUNNER_EDITS)]


def _marks(edits) -> int:
    return sum(new.count(MARK) for _, _, new in edits)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    sp, check = args[0], "--check" in sys.argv
    mod_dst = os.path.join(sp, MOD_DST)
    plan = []
    for rel, edits in FILES:
        path = os.path.join(sp, rel)
        s = open(path).read()
        n = s.count(MARK)
        if n:
            want = _marks(edits)
            if n != want:
                print(f"vision-offload: {rel}: {n} markers, expected {want} (partial or foreign patch)")
                return 1
            print(f"vision-offload: {rel}: already patched ({n} markers)")
            continue
        for name, old, _ in edits:
            c = s.count(old)
            if c != 1:
                print(f"vision-offload: {rel}: anchor '{name}' matched {c} times")
                return 1
        plan.append((path, rel, s, edits))
    if check:
        if plan:
            print(f"vision-offload: anchors ok in {[p[1] for p in plan]} (not applied)")
        elif not os.path.exists(mod_dst):
            print(f"vision-offload: patched but {MOD_DST} is missing")
            return 1
        else:
            print("vision-offload: patched, module present")
        return 0
    for path, rel, s, edits in plan:
        for _, old, new in edits:
            s = s.replace(old, new, 1)
        open(path, "w").write(s)
        print(f"vision-offload: {rel}: patched ({_marks(edits)} markers)")
    src = os.path.join(HERE, MODULE)
    if not os.path.exists(mod_dst) or open(src).read() != open(mod_dst).read():
        shutil.copyfile(src, mod_dst)
        print(f"vision-offload: installed {MOD_DST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
