"""Qwen4-MoE (`qwen4_moe`, `qwen4_moe_text`): GatedDeltaNet + QSA + PLE + vision encoder.

Per-document packing resets mirror Qwen3.5 (kept out of the vision tower). The 41 GB frozen PLE n-gram
table (`ple.ple_embedding.ngram_embedding`) and the vision tower (`model.visual`) are kept frozen so Adam
allocates no state for them and mixed text-only/multimodal ranks stay symmetric under FSDP2.
"""

import logging

import torch

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import hf_packing_kwargs, keep_packing_kwargs_out_of_vision

logger = logging.getLogger(__name__)


class Qwen4MoeAdapter(ArchAdapter):
    model_types = frozenset({"qwen4_moe", "qwen4_moe_text"})

    def packing_kwargs(self, *, cu_seqlens, cu_seqlens_host, max_seqlen, num_documents):
        # Single-document microbatches need no packing kwargs; passing seq_idx when causal_conv1d
        # isn't installed makes transformers' reference causal_conv1d_fn refuse the call.
        if num_documents <= 1:
            return {}
        return hf_packing_kwargs(cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    def patch_model(self, model, args):
        keep_packing_kwargs_out_of_vision(model)
        frozen_ple = 0
        frozen_vis = 0
        for name, param in model.named_parameters():
            if "ple.ple_embedding.ngram_embedding" in name:
                param.requires_grad = False
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(torch.bfloat16)
                frozen_ple += param.numel()
            elif name.startswith(("model.visual.", "visual.")):
                param.requires_grad = False
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(torch.bfloat16)
                frozen_vis += param.numel()
        if frozen_ple or frozen_vis:
            logger.info(
                "Qwen4MoeAdapter froze %.2fB PLE n-gram params and %.2fB vision params",
                frozen_ple / 1e9,
                frozen_vis / 1e9,
            )

        # Flush fragmented caching-allocator blocks immediately around the 38.15 GiB PLE n-gram
        # FSDP2 all-gather (needed when expandable_segments is disabled for colocated SGLang).
        for name, module in model.named_modules():
            if name.endswith("ple.ple_embedding") and hasattr(module, "ngram_embedding"):
                module.register_forward_pre_hook(lambda _m, _inp: torch.cuda.empty_cache())
                module.register_forward_hook(lambda _m, _inp, _out: torch.cuda.empty_cache())

    def should_sync_param(self, name: str, param) -> bool:
        # The 41 GB PLE n-gram table and vision tower stay frozen and are never pushed to SGLang.
        if "ple.ple_embedding.ngram_embedding" in name or name.startswith(("model.visual.", "visual.")):
            return False
        return True
