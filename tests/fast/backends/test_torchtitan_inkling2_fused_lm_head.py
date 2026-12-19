"""CPU unit tests for TorchTitan Inkling-2 `--log-probs-backend fused_lm_head`."""

from __future__ import annotations

from argparse import Namespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

from miles.utils.arguments import validate_log_probs_backend_args  # noqa: E402


def _base_args(**overrides) -> Namespace:
    base = dict(
        train_backend="torchtitan",
        log_probs_backend="fused_lm_head",
        true_on_policy_mode=False,
        use_sampling_support_replay=False,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        loss_type="policy_loss",
        multi_lora_n_adapters=0,
    )
    return Namespace(**{**base, **overrides})


def test_validate_log_probs_backend_allows_torchtitan_fused_lm_head_without_megatron_attrs():
    validate_log_probs_backend_args(_base_args(loss_type="policy_loss"))
    validate_log_probs_backend_args(_base_args(loss_type="sft_loss"))
    with pytest.raises(ValueError, match="policy_loss and sft_loss"):
        validate_log_probs_backend_args(_base_args(loss_type="value_loss"))
    with pytest.raises(ValueError, match="megatron or torchtitan"):
        validate_log_probs_backend_args(_base_args(train_backend="fsdp"))


def test_softcap_forward_and_backward_match_reference_even_with_inplace_output_overwrite():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.models.inkling2.model import _Softcap

    torch.manual_seed(0)
    x = torch.randn(32, 128, dtype=torch.float32) * 15.0
    grad_out = torch.randn_like(x)
    cap = 30.0

    x_ref = x.clone().requires_grad_(True)
    y_ref = cap * torch.tanh(x_ref / cap)
    y_ref.backward(grad_out)

    x_opt = x.clone().requires_grad_(True)
    y_opt = _Softcap.apply(x_opt, cap)
    torch.testing.assert_close(y_opt, y_ref, rtol=1e-6, atol=1e-6)
    # Simulate fused_log_probs_and_entropy(inplace_backward=True) overwriting `y_opt`'s storage.
    y_opt.detach().fill_(-999.0)
    y_opt.backward(grad_out)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-6, atol=1e-6)


def test_titan_lm_head_and_loss_adapter_inject_lm_head_without_mutating_batch():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.lm_head import attach_fused_lm_head
    from miles.backends.torchtitan_utils.loss import RLLossAdapter

    class _DummyLMHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(10, 4))
            self.calls = 0

        def forward(self, x, *, _tile_runner=None):
            self.calls += 1
            if _tile_runner is not None:
                return _tile_runner()
            return x @ self.weight.t()

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._skip_lm_head = False
            self.lm_head = _DummyLMHead()

        def project_logits(self, rows):
            return rows @ self.lm_head.weight.t()

    model = _DummyModel()
    lm_head = attach_fused_lm_head(model)
    assert model._skip_lm_head is True

    h = torch.randn(6, 4)
    out = lm_head.run_tiled(h, lambda: (lm_head.project(h[:2]), lm_head.project(h[2:])))
    assert model.lm_head.calls == 1
    assert out[0].shape == (2, 10) and out[1].shape == (4, 10)

    adapter = RLLossAdapter(RLLossAdapter.Config())
    adapter.set_lm_head(lm_head)
    raw_batch = {"tokens": torch.zeros(1, 6, dtype=torch.long)}
    seen = {}

    def closure(pred, batch):
        seen["lm_head"] = batch.get("lm_head")
        return torch.zeros(()), {"ok": True}

    adapter.arm([raw_batch], closure, is_training=True)
    adapter(h, torch.zeros(6, dtype=torch.long))
    assert seen["lm_head"] is lm_head
    assert "lm_head" not in raw_batch
