"""``--log-probs-backend fused_lm_head`` adapter for TorchTitan models.

Sets ``model._skip_lm_head = True`` so ``model.forward`` returns hidden states ``[T, H]`` instead of
materializing ``[T, V]`` logits. During loss and forward-only log-prob passes, ``TitanLMHead.run_tiled``
invokes ``model.lm_head`` once per microbatch (unsharding ``lm_head.weight`` once across DP ranks under
FSDP2 and reduce-scattering once after all tiles finish, even when DP ranks score different numbers of
tiles), while ``TitanLMHead.project`` projects each tile of rows to unpadded, softcapped logits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class TitanLMHead:
    """Implements the `LMHead` protocol (+ single-unshard `run_tiled`) for a TorchTitan model."""

    model: torch.nn.Module

    def project(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        return self.model.project_logits(hidden_rows)

    def run_tiled(
        self,
        hidden: torch.Tensor,
        compute: Callable[[], tuple[torch.Tensor, torch.Tensor | None]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run `compute()` inside one `model.lm_head` call so FSDP2 unshards/reduce-scatters once per microbatch."""
        result = self.model.lm_head(hidden, _tile_runner=compute)
        return result


def attach_fused_lm_head(model: torch.nn.Module) -> TitanLMHead:
    """Enable `_skip_lm_head` on `model` and return its `TitanLMHead` adapter."""
    if (
        not hasattr(model, "project_logits")  # config-access-exempt: runtime capability check on nn.Module
        or not hasattr(model, "_skip_lm_head")  # config-access-exempt: runtime capability check on nn.Module
        or getattr(model, "lm_head", None) is None  # config-access-exempt: runtime capability check on nn.Module
    ):
        raise ValueError(
            f"--log-probs-backend fused_lm_head on torchtitan requires a model with lm_head, _skip_lm_head, "
            f"and project_logits; {type(model).__name__} does not implement them"
        )
    model._skip_lm_head = True
    return TitanLMHead(model)
