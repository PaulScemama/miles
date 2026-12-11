"""Qwen4-MoE (`qwen4_moe`, `qwen4_moe_text`): GatedDeltaNet + QSA + PLE + vision encoder.

Per-document packing resets mirror Qwen3.5 (kept out of the vision tower). The frozen 41 GB PLE n-gram
table (`ple.ple_embedding.ngram_embedding`) is kept host-resident on CPU via read-only `safetensors` mmap
(matching SGLang and HuggingFace's own `execution_device` path) so it uses 0 bytes of GPU VRAM and never
triggers a 38 GiB FSDP2 all-gather; the 0.45B vision tower (`model.visual`) is frozen in bf16 so Adam
allocates no state for it and mixed text-only/multimodal ranks stay symmetric under FSDP2.
"""

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import hf_packing_kwargs, keep_packing_kwargs_out_of_vision

logger = logging.getLogger(__name__)


class _HostResidentEmbedding(nn.Module):
    """Frozen CPU embedding table invisible to FSDP2 / `.to(cuda)` / AdamW / DCP.

    HuggingFace's `Qwen4MoeTextNGramEmbedding.forward` checks `self.ngram_embedding.weight.device`
    and automatically moves `ngram_ids` to CPU for the lookup and moves the tiny output back to GPU.
    """

    def __init__(self, weight_cpu: torch.Tensor):
        super().__init__()
        self._cpu_weight = weight_cpu

    @property
    def weight(self) -> torch.Tensor:
        return self._cpu_weight

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices.to("cpu"), self._cpu_weight)


def _load_tensor_from_hf_dir(hf_dir: str, tensor_name: str) -> torch.Tensor | None:
    from safetensors import safe_open

    root = Path(hf_dir)
    index_path = root / "model.safetensors.index.json"
    shard_path: Path | None = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        rel = weight_map.get(tensor_name)
        if rel:
            shard_path = root / rel
    elif (root / "model.safetensors").is_file():
        shard_path = root / "model.safetensors"
    if shard_path is None or not shard_path.is_file():
        return None
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        if tensor_name not in f.keys():
            return None
        t = f.get_tensor(tensor_name)
        return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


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

        # Move the frozen 41 GB PLE n-gram table out of GPU / FSDP2 onto host-resident CPU mmap.
        hf_ckpt = getattr(args, "hf_checkpoint", None) if args is not None else None
        offloaded_ple = 0
        for mod_name, module in model.named_modules():
            if not (mod_name.endswith("ple.ple_embedding") and hasattr(module, "ngram_embedding")):
                continue
            orig = module.ngram_embedding
            if isinstance(orig, _HostResidentEmbedding):
                continue
            full_key = f"{mod_name}.ngram_embedding.weight"
            cpu_w = _load_tensor_from_hf_dir(hf_ckpt, full_key) if hf_ckpt else None
            if cpu_w is None and orig.weight.device.type != "meta":
                cpu_w = orig.weight.detach().to("cpu", dtype=torch.bfloat16)
            if cpu_w is not None:
                offloaded_ple += cpu_w.numel()
                module.ngram_embedding = _HostResidentEmbedding(cpu_w)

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
        if offloaded_ple or frozen_ple or frozen_vis:
            logger.info(
                "Qwen4MoeAdapter host-offloaded %.2fB PLE n-gram params (CPU mmap) and froze %.2fB PLE / %.2fB vision params",
                offloaded_ple / 1e9,
                frozen_ple / 1e9,
                frozen_vis / 1e9,
            )

    def should_sync_param(self, name: str, param) -> bool:
        # The 41 GB PLE n-gram table and vision tower stay frozen and are never pushed to SGLang.
        if "ple.ple_embedding.ngram_embedding" in name or name.startswith(("model.visual.", "visual.")):
            return False
        return True
