"""Qwen4-MoE (`qwen4_moe`, `qwen4_moe_text`): GatedDeltaNet + QSA + PLE + vision encoder.

Per-document packing resets mirror Qwen3.5 (kept out of the vision tower). The frozen 41 GB PLE n-gram
table (`ple.ple_embedding.ngram_embedding`) is kept host-resident on CPU via a shared read-only OS mmap
(matching SGLang and HuggingFace's own `execution_device` path) so it uses 0 bytes of GPU VRAM and never
triggers a 38 GiB FSDP2 all-gather; the 0.45B vision tower (`model.visual`) is frozen in compute dtype so
Adam allocates no state for it and mixed text-only/multimodal ranks stay symmetric under FSDP2.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import hf_packing_kwargs, keep_packing_kwargs_out_of_vision
from miles.utils import distributed_utils

logger = logging.getLogger(__name__)


class _HostResidentEmbedding(nn.Module):
    """Frozen CPU embedding table invisible to FSDP2 / `.to(cuda)` / AdamW / DCP.

    HuggingFace's `Qwen4MoeTextNGramEmbedding.forward` checks `self.ngram_embedding.weight.device`
    and automatically moves `ngram_ids` to CPU for the lookup and moves the tiny output back to GPU.
    """

    def __init__(
        self,
        weight_cpu: torch.Tensor,
        *,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
    ):
        super().__init__()
        self._cpu_weight = weight_cpu
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    @property
    def weight(self) -> torch.Tensor:
        return self._cpu_weight

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices.to("cpu"), self._cpu_weight, padding_idx=self.padding_idx)


def _ple_cache_path(ckpt_id: str, mod_name: str, shape: tuple[int, ...]) -> Path:
    """Return a writable local cache path uniquely keyed by checkpoint identity, mtime, module, and shape."""
    base = Path(os.environ.get("MILES_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or tempfile.gettempdir())
    cache_dir = base / "miles-qwen4-ple"

    resolved = str(Path(ckpt_id).resolve()) if ckpt_id and Path(ckpt_id).is_dir() else str(ckpt_id)
    index_mtime = 0
    if ckpt_id and Path(ckpt_id).is_dir():
        for fname in ("model.safetensors.index.json", "model.safetensors"):
            p = Path(ckpt_id) / fname
            if p.is_file():
                index_mtime = p.stat().st_mtime_ns
                break

    key_src = f"{resolved}|{index_mtime}|{mod_name}|{shape}".encode()
    digest = hashlib.sha256(key_src).hexdigest()[:16]
    return cache_dir / f"ple_ngram_bf16_{digest}.bin"


def _write_ple_mmap_from_safetensors(ckpt_dir: Path, param_key: str, shape: tuple[int, ...], tmp_path: Path) -> bool:
    """Stream `<param_key>` (or its `shard_0..N.weight` chunks) from HF safetensors directly into `tmp_path`."""
    idx_path = ckpt_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if idx_path.is_file():
        with idx_path.open() as f:
            weight_map = json.load(f).get("weight_map", {})

    mm = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=shape)
    try:
        if param_key in weight_map:
            with safe_open(str(ckpt_dir / weight_map[param_key]), framework="pt", device="cpu") as f:
                t = f.get_tensor(param_key).to(torch.bfloat16).contiguous()
                assert tuple(t.shape) == shape, f"PLE shape mismatch for {param_key}: {tuple(t.shape)} != {shape}"
                mm[:] = t.view(torch.uint16).numpy()
            mm.flush()
            return True

        single_path = ckpt_dir / "model.safetensors"
        if not weight_map and single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                if param_key in f.keys():
                    t = f.get_tensor(param_key).to(torch.bfloat16).contiguous()
                    assert tuple(t.shape) == shape, f"PLE shape mismatch for {param_key}: {tuple(t.shape)} != {shape}"
                    mm[:] = t.view(torch.uint16).numpy()
                    mm.flush()
                    return True

        if param_key.endswith(".weight") and weight_map:
            pref = param_key[: -len(".weight")] + ".shard_"
            shard_re = re.compile(re.escape(pref) + r"(\d+)\.weight$")
            parts: list[tuple[int, str, str]] = []
            for wk, ws in weight_map.items():
                m = shard_re.fullmatch(wk)
                if m:
                    parts.append((int(m.group(1)), wk, ws))
            if parts:
                parts.sort()
                indices = [idx for idx, _, _ in parts]
                assert indices == list(range(len(parts))), f"non-contiguous PLE shards for {param_key}: {indices[:10]}"
                row = 0
                for _, wk, ws in parts:
                    with safe_open(str(ckpt_dir / ws), framework="pt", device="cpu") as f:
                        chunk = f.get_tensor(wk).to(torch.bfloat16).contiguous()
                    nrows = int(chunk.shape[0])
                    mm[row : row + nrows] = chunk.view(torch.uint16).numpy()
                    row += nrows
                    del chunk
                assert row == shape[0], f"concatenated PLE rows {row} != expected {shape[0]} for {param_key}"
                mm.flush()
                return True
        return False
    finally:
        del mm


def _barrier() -> None:
    if not dist.is_initialized():
        return
    if distributed_utils.GLOO_GROUP is not None:
        dist.barrier(group=distributed_utils.GLOO_GROUP)
    else:
        dist.barrier()


def _is_node_writer() -> bool:
    if not dist.is_initialized():
        return True
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return int(local_rank) == 0
    return dist.get_rank() == 0


def _shared_mmap_ple_weight(
    orig: nn.Embedding,
    *,
    ckpt_id: str,
    mod_name: str,
) -> torch.Tensor:
    """Persist the frozen bf16 PLE n-gram table once per node and share via OS copy-on-write mmap."""
    shape = tuple(orig.weight.shape)
    expected_bytes = int(orig.weight.numel()) * 2  # bfloat16 = 2 bytes
    cache_path = _ple_cache_path(ckpt_id, mod_name, shape)

    if not (cache_path.is_file() and cache_path.stat().st_size == expected_bytes):
        if _is_node_writer():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(cache_path.name + f".part.{os.getpid()}")
            wrote = False
            try:
                if orig.weight.device.type != "meta":
                    w_bf16 = orig.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                    mm = np.memmap(tmp, dtype=np.uint16, mode="w+", shape=shape)
                    mm[:] = w_bf16.view(torch.uint16).numpy()
                    mm.flush()
                    del mm, w_bf16
                    wrote = True
                elif ckpt_id and Path(ckpt_id).is_dir():
                    param_key = f"{mod_name}.ngram_embedding.weight"
                    wrote = _write_ple_mmap_from_safetensors(Path(ckpt_id), param_key, shape, tmp)
                if wrote:
                    os.replace(tmp, cache_path)
                    logger.info(
                        "Qwen4MoeAdapter wrote shared CPU PLE mmap cache %s (%.2f GiB)",
                        cache_path,
                        expected_bytes / (1024**3),
                    )
            finally:
                if tmp.exists():
                    tmp.unlink()

    _barrier()

    assert cache_path.is_file() and cache_path.stat().st_size == expected_bytes, (
        f"missing shared PLE mmap cache {cache_path} (expected {expected_bytes} bytes; ckpt_id={ckpt_id!r})"
    )
    arr = np.memmap(cache_path, dtype=np.uint16, mode="c", shape=shape)
    return torch.from_numpy(arr).view(torch.bfloat16)


class Qwen4MoeAdapter(ArchAdapter):
    model_types = frozenset({"qwen4_moe", "qwen4_moe_text"})
    optimizer_foreach = False

    def packing_kwargs(self, *, cu_seqlens, cu_seqlens_host, max_seqlen, num_documents):
        # Single-document microbatches need no packing kwargs; passing seq_idx when causal_conv1d
        # isn't installed makes transformers' reference causal_conv1d_fn refuse the call.
        if num_documents <= 1:
            return {}
        return hf_packing_kwargs(cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    def patch_model(self, model, args):
        keep_packing_kwargs_out_of_vision(model)

        # Prefer model.config._name_or_path so ref_model uses ref_load rather than the actor's hf_checkpoint.
        ckpt_id = (
            getattr(getattr(model, "config", None), "_name_or_path", None)
            or getattr(args, "hf_checkpoint", None)
            or getattr(getattr(args, "backend", None), "hf_checkpoint", None)
            or ""
        )

        # Move the frozen 41 GB PLE n-gram table out of GPU / FSDP2 onto shared CPU mmap across all ranks.
        offloaded_ple = 0
        for mod_name, module in model.named_modules():
            if not (mod_name.endswith("ple.ple_embedding") and hasattr(module, "ngram_embedding")):
                continue
            orig = module.ngram_embedding
            if isinstance(orig, _HostResidentEmbedding):
                continue
            cpu_w = _shared_mmap_ple_weight(orig, ckpt_id=str(ckpt_id), mod_name=mod_name)
            offloaded_ple += cpu_w.numel()
            module.ngram_embedding = _HostResidentEmbedding(
                cpu_w,
                num_embeddings=int(orig.num_embeddings),
                embedding_dim=int(orig.embedding_dim),
                padding_idx=orig.padding_idx,
            )

        vision_dtype = torch.float16 if getattr(getattr(args, "backend", None), "fp16", False) else torch.bfloat16
        frozen_vis = 0
        for name, param in model.named_parameters():
            if name.startswith(("model.visual.", "visual.")):
                param.requires_grad = False
                if param.is_floating_point() and param.dtype != vision_dtype:
                    param.data = param.data.to(vision_dtype)
                frozen_vis += param.numel()
        if offloaded_ple or frozen_vis:
            logger.info(
                "Qwen4MoeAdapter host-offloaded %.2fB PLE n-gram params (shared CPU mmap) and froze %.2fB vision params",
                offloaded_ple / 1e9,
                frozen_vis / 1e9,
            )

    def should_sync_param(self, name: str, param) -> bool:
        # The 41 GB PLE n-gram table (plus its int64 hash buffers) and vision tower stay frozen.
        if "ple_embedding." in name or name.startswith(("model.visual.", "visual.")):
            return False
        return True
