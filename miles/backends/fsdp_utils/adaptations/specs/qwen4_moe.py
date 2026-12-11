"""Qwen4-MoE (`qwen4_moe`, `qwen4_moe_text`): GatedDeltaNet + QSA + PLE + vision encoder.

Per-document packing resets mirror Qwen3.5 (kept out of the vision tower). The frozen 41 GB PLE n-gram
table (`ple.ple_embedding.ngram_embedding`) is kept host-resident on CPU via a shared read-only OS mmap
(matching SGLang and HuggingFace's own `execution_device` path) so it uses 0 bytes of GPU VRAM and never
triggers a 38 GiB FSDP2 all-gather; the 0.45B vision tower (`model.visual`) is frozen in bf16 so Adam
allocates no state for it and mixed text-only/multimodal ranks stay symmetric under FSDP2.
"""

import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import hf_packing_kwargs, keep_packing_kwargs_out_of_vision
from miles.utils.distributed_utils import get_gloo_group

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


def _shared_mmap_ple_weight(orig: nn.Embedding, cache_path: Path) -> torch.Tensor:
    """Persist the frozen bf16 PLE n-gram table once from rank 0 and share via OS copy-on-write mmap."""
    shape = tuple(orig.weight.shape)
    expected_bytes = int(orig.weight.numel()) * 2  # bfloat16 = 2 bytes

    if not (cache_path.is_file() and cache_path.stat().st_size == expected_bytes):
        if orig.weight.device.type != "meta":
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(cache_path.name + f".part.{os.getpid()}")
            w_bf16 = orig.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            mm = np.memmap(tmp, dtype=np.uint16, mode="w+", shape=shape)
            mm[:] = w_bf16.view(torch.uint16).numpy()
            mm.flush()
            del mm, w_bf16
            os.replace(tmp, cache_path)
            logger.info("Qwen4MoeAdapter wrote shared CPU PLE mmap cache %s (%.2f GiB)", cache_path, expected_bytes / (1024**3))

    if dist.is_initialized():
        dist.barrier(group=get_gloo_group())

    assert cache_path.is_file() and cache_path.stat().st_size == expected_bytes, (
        f"missing shared PLE mmap cache {cache_path} (expected {expected_bytes} bytes)"
    )
    arr = np.memmap(cache_path, dtype=np.uint16, mode="c", shape=shape)
    return torch.from_numpy(arr).view(torch.bfloat16)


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

        hf_ckpt = (
            getattr(args, "hf_checkpoint", None)
            or getattr(getattr(args, "backend", None), "hf_checkpoint", None)
            or getattr(getattr(model, "config", None), "_name_or_path", None)
        )
        cache_dir = Path(hf_ckpt) if hf_ckpt and Path(hf_ckpt).is_dir() else Path("/tmp/miles-qwen4-ple")

        # Move the frozen 41 GB PLE n-gram table out of GPU / FSDP2 onto shared CPU mmap across all ranks.
        offloaded_ple = 0
        for mod_name, module in model.named_modules():
            if not (mod_name.endswith("ple.ple_embedding") and hasattr(module, "ngram_embedding")):
                continue
            orig = module.ngram_embedding
            if isinstance(orig, _HostResidentEmbedding):
                continue
            cache_path = cache_dir / f".ple_ngram_bf16_{mod_name.replace('.', '_')}.bin"
            cpu_w = _shared_mmap_ple_weight(orig, cache_path)
            offloaded_ple += cpu_w.numel()
            module.ngram_embedding = _HostResidentEmbedding(cpu_w)

        frozen_vis = 0
        for name, param in model.named_parameters():
            if name.startswith(("model.visual.", "visual.")):
                param.requires_grad = False
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(torch.bfloat16)
                frozen_vis += param.numel()
        if offloaded_ple or frozen_vis:
            logger.info(
                "Qwen4MoeAdapter host-offloaded %.2fB PLE n-gram params (shared CPU mmap) and froze %.2fB vision params",
                offloaded_ple / 1e9,
                frozen_vis / 1e9,
            )

    def should_sync_param(self, name: str, param) -> bool:
        # The 41 GB PLE n-gram table and vision tower stay frozen and are never pushed to SGLang.
        if "ple.ple_embedding.ngram_embedding" in name or name.startswith(("model.visual.", "visual.")):
            return False
        return True
