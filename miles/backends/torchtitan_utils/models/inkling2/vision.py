"""Frozen vision tower and image-embedding scatter for Inkling 2 on torchtitan.

The tower loads ``model.visual.*`` tensors from the HF checkpoint (BF16) and runs under
``torch.no_grad()`` in eval mode. Keeping it in ``Inkling2Model.__dict__`` keeps it out of FSDP2,
the optimizer, ``Inkling2StateDictAdapter``, ``project_row_norms``, and checkpoints, while
``Inkling2Model._apply`` still moves it on offload/reload and reference-model host swaps.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from miles.backends.torchtitan_utils.hf_weight_iterator import checkpoint_shard_files

# `<|unused_200054|>`: Inkling 2's HF / token-space image placeholder (inkling_fixed.jinja / Inkling2LoopConfig).
DEFAULT_IMAGE_TOKEN_ID = 200054
# `sglang.srt.parser.inkling_tokenizer.IMAGE_TOKEN_ID`: sentinel SGLang's native Inkling2 processor emits.
SGLANG_IMAGE_TOKEN_ID = -101
# Tensors SGLang's Inkling2ImageProcessor emits and Inkling2Model.forward accepts.
IMAGE_INPUT_KEYS = ("vision_patches_bthwc", "vision_grid_thw", "vision_original_thw")
_VISUAL_PREFIX = "model.visual."


def _visual_weight_files(hf_checkpoint: str) -> dict[str, list[str]]:
    """Map safetensors shard filename -> `model.visual.*` tensor names in `hf_checkpoint`."""
    root = Path(hf_checkpoint)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        by_file: dict[str, list[str]] = {}
        for name, filename in weight_map.items():
            if name.startswith(_VISUAL_PREFIX):
                by_file.setdefault(filename, []).append(name)
        return by_file

    by_file = {}
    for filename in checkpoint_shard_files(hf_checkpoint):
        with safe_open(str(root / filename), framework="pt") as shard:
            names = [name for name in shard.keys() if name.startswith(_VISUAL_PREFIX)]
        if names:
            by_file[filename] = names
    return by_file


def has_visual_weights(hf_checkpoint: str) -> bool:
    """Whether `hf_checkpoint` carries `model.visual.*` safetensors weights."""
    return bool(_visual_weight_files(hf_checkpoint))


def _load_visual_state_dict(hf_checkpoint: str) -> dict[str, torch.Tensor]:
    names_by_file = _visual_weight_files(hf_checkpoint)
    if not names_by_file:
        raise RuntimeError(f"no {_VISUAL_PREFIX} weights in {hf_checkpoint}")
    state_dict: dict[str, torch.Tensor] = {}
    root = Path(hf_checkpoint)
    for filename, names in names_by_file.items():
        with safe_open(str(root / filename), framework="pt") as shard:
            for name in names:
                state_dict[name.removeprefix(_VISUAL_PREFIX)] = shard.get_tensor(name)
    return state_dict


def _load_vision_configs(hf_checkpoint: str) -> tuple[dict, int]:
    """Return `(vision_config, text_hidden_size)` from `hf_checkpoint/config.json`."""
    config_path = Path(hf_checkpoint) / "config.json"
    with config_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    vision_config = raw.get("vision_config")
    if not isinstance(vision_config, dict):
        raise ValueError(f"{config_path} has no vision_config dict")
    text_config = raw.get("text_config")
    if not isinstance(text_config, dict) or "hidden_size" not in text_config:
        raise ValueError(f"{config_path} has no text_config.hidden_size")
    return vision_config, int(text_config["hidden_size"])


def build_inkling2_visual(hf_checkpoint: str, *, device: torch.device, dtype: torch.dtype) -> nn.Module:
    """Build and strictly load the checkpoint's frozen `Inkling2VisionEncoder`."""
    if dtype != torch.bfloat16:
        raise ValueError(f"Inkling2VisionEncoder requires torch.bfloat16, got {dtype}")
    # Deferred: sglang is not installed in CPU-only test environments.
    from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder

    vision_config, text_hidden_size = _load_vision_configs(hf_checkpoint)
    with torch.device(device):
        visual = Inkling2VisionEncoder(vision_config, text_hidden_size)
    visual.load_state_dict(_load_visual_state_dict(hf_checkpoint), strict=True)
    # Move only device (not dtype) so fp32 _clip_mean/_clip_std buffers keep their precision.
    visual.to(device=device)
    visual.requires_grad_(False)
    visual.eval()
    return visual


class Inkling2ImageEncoder:
    """Frozen Inkling 2 vision tower wrapper that enforces the encoder's device and dtype contracts."""

    def __init__(self, hf_checkpoint: str, *, device: torch.device, dtype: torch.dtype):
        self.visual = build_inkling2_visual(hf_checkpoint, device=device, dtype=dtype)
        self._dtype = dtype

    def apply_tensors(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """Apply a device-move transform from `nn.Module._apply` while preserving each tensor's dtype
        (keeps bf16 weights and fp32 `_clip_mean`/`_clip_std` buffers intact)."""
        self.visual._apply(lambda t: fn(t).to(dtype=t.dtype))

    @torch.no_grad()
    def encode(self, vision_patches_bthwc: torch.Tensor, vision_grid_thw: torch.Tensor) -> torch.Tensor:
        device = next(self.visual.parameters()).device
        # Inkling2VisionEncoder requires bf16 patches on the encoder device and integer grids on CPU.
        return self.visual(
            vision_patches_bthwc.to(device=device, dtype=self._dtype),
            vision_grid_thw.to(device="cpu"),
        )


def image_token_mask(tokens: torch.Tensor, *, image_token_id: int) -> torch.Tensor:
    """Boolean mask of image placeholder tokens in `tokens`.

    When `image_token_id` is `DEFAULT_IMAGE_TOKEN_ID` (derived from `vision_config`), accepts either the HF /
    token-space placeholder (`200054`) or SGLang's native sentinel (`-101`), refusing sequences that mix both.
    """
    flat = tokens.flatten()
    primary = flat == image_token_id
    if image_token_id != DEFAULT_IMAGE_TOKEN_ID:
        return primary
    sglang_mask = flat == SGLANG_IMAGE_TOKEN_ID
    if primary.any() and sglang_mask.any():
        raise ValueError(
            f"sequence mixes HF image token {DEFAULT_IMAGE_TOKEN_ID} and SGLang sentinel {SGLANG_IMAGE_TOKEN_ID}"
        )
    return primary | sglang_mask


def write_image_features(
    h_TD: torch.Tensor,
    tokens: torch.Tensor,
    *,
    image_token_id: int,
    features: torch.Tensor,
) -> torch.Tensor:
    """Return `h_TD` (`[T, D]`) with every `image_token_id` row replaced by the matching row of `features`."""
    if h_TD.ndim != 2:
        raise ValueError(f"expected 2D decoder embeddings [T, D], got shape {tuple(h_TD.shape)}")
    flat_tokens = tokens.flatten()
    if flat_tokens.numel() != h_TD.shape[0]:
        raise ValueError(
            f"tokens length {flat_tokens.numel()} does not match decoder embeddings length {h_TD.shape[0]}"
        )
    if features.ndim != 2 or features.shape[1] != h_TD.shape[1]:
        raise ValueError(f"vision feature shape {tuple(features.shape)} does not match decoder width {h_TD.shape[1]}")
    positions = image_token_mask(flat_tokens, image_token_id=image_token_id).nonzero(as_tuple=True)[0]
    if positions.numel() != features.shape[0]:
        raise ValueError(
            f"image token/feature mismatch: the sequence has {positions.numel()} image token(s) "
            f"(id={image_token_id}) but the vision tower returned {features.shape[0]} feature row(s)"
        )
    if positions.numel() == 0:
        return h_TD
    return h_TD.index_put((positions,), features.to(device=h_TD.device, dtype=h_TD.dtype))
