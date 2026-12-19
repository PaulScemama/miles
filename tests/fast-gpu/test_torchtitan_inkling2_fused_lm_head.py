"""GPU parity, 2-GPU FSDP2 asymmetric-tile, and peak-memory tests for TorchTitan Inkling-2 `fused_lm_head`."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
import tempfile

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, suite="stage-b-2-gpu-h200", labels=["torchtitan", "precision"], hardware=["hopper", "blackwell"], num_gpus=2
)

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from torch.distributed.fsdp import FSDPModule  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402

pytest.importorskip("torchtitan")

from tests.fast.backends.inkling2_tiny import TEXT_CONFIG, as_trained, model_config, random_model  # noqa: E402
from tests.fast.backends.training_utils.loss.loss_test_utils import (  # noqa: E402
    make_args,
    make_parallel_state,
)
from tests.fast.dist_utils import find_free_port  # noqa: E402

from miles.backends.torchtitan_utils.lm_head import attach_fused_lm_head  # noqa: E402
from miles.backends.torchtitan_utils.models.inkling2.model import Fp32OutLinear, Inkling2Model  # noqa: E402
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy  # noqa: E402
from miles.backends.training_utils.loss.objective import loss_function  # noqa: E402


def _make_packed_batch(tokens_1d: torch.Tensor, response_len: int, *, include_ppo: bool = True) -> dict:
    total = tokens_1d.numel()
    mask = torch.ones(response_len, dtype=torch.int32, device=tokens_1d.device)
    batch = {
        "tokens": tokens_1d.unsqueeze(0),
        "unconcat_tokens": [tokens_1d],
        "total_lengths": [total],
        "response_lengths": [response_len],
        "loss_masks": [mask],
    }
    if include_ppo:
        g = torch.Generator(device=tokens_1d.device).manual_seed(7)
        batch["log_probs"] = [torch.randn(response_len, device=tokens_1d.device, generator=g) * 0.5 - 2.0]
        batch["advantages"] = [torch.randn(response_len, device=tokens_1d.device, generator=g)]
    return batch


@pytest.mark.parametrize("loss_type", ["policy_loss", "sft_loss"])
@pytest.mark.parametrize("entropy_coef", [0.0, 0.01])
@pytest.mark.parametrize("softcap", [30.0, 0.0])
def test_single_gpu_inkling2_fused_lm_head_matches_materialized(tmp_path, loss_type, entropy_coef, softcap):
    if loss_type == "sft_loss" and entropy_coef > 0:
        pytest.skip("sft_loss has no entropy term")

    torch.manual_seed(123)
    cfg = model_config(tmp_path / f"{loss_type}_{entropy_coef}_{softcap}", final_logit_softcapping=softcap)
    m_ref = as_trained(cfg.build()).cuda()
    with torch.no_grad():
        for p in m_ref.parameters():
            p.normal_(std=0.05)

    m_fused = as_trained(cfg.build()).cuda()
    m_fused.load_state_dict(m_ref.state_dict(), strict=True)
    lm_head = attach_fused_lm_head(m_fused)

    make_parallel_state()
    g = torch.Generator(device="cuda").manual_seed(42)
    tokens = torch.randint(0, TEXT_CONFIG["unpadded_vocab_size"], (160,), device="cuda", generator=g)
    positions = torch.arange(tokens.numel(), device="cuda")
    response_len = 53  # uneven vs tile_rows=17

    args_ref = make_args(
        loss_type=loss_type,
        log_probs_backend="fused",
        entropy_coef=entropy_coef,
        observe_training_entropy=False,
        rollout_temperature=1.0,
    )
    args_ref.train_backend = "torchtitan"
    args_fused = make_args(
        loss_type=loss_type,
        log_probs_backend="fused_lm_head",
        log_probs_chunk_size=17,
        entropy_coef=entropy_coef,
        observe_training_entropy=False,
        rollout_temperature=1.0,
    )
    args_fused.train_backend = "torchtitan"

    # 1. Forward-only no_grad log-probs + entropy parity through `PackedSlices.forward_log_probs`
    #    (the exact path `TorchNativeTrainRayActor._log_probs` and `ref_runner` call).
    from miles.backends.training_utils.loss.hub.response_layout import PackedSlices

    with torch.no_grad():
        logits_ref = m_ref(tokens, positions).unsqueeze(0)
        hidden_fused = m_fused(tokens, positions).unsqueeze(0)
        b_fwd_ref = _make_packed_batch(tokens, response_len, include_ppo=False)
        b_fwd_fused = {**_make_packed_batch(tokens, response_len, include_ppo=False), "lm_head": lm_head}
        out_ref = PackedSlices.build(args_ref, b_fwd_ref, logits_ref).forward_log_probs(
            logits_ref, with_entropy=True, use_sampling_mask=False
        )
        out_fused = PackedSlices.build(args_fused, b_fwd_fused, hidden_fused).forward_log_probs(
            hidden_fused, with_entropy=True, use_sampling_mask=False
        )
    torch.testing.assert_close(out_fused["log_probs"][0], out_ref["log_probs"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_fused["entropy"][0], out_ref["entropy"][0], rtol=1e-4, atol=2e-4)

    # 2. Training forward + backward parity across EVERY parameter (including lm_head.weight & looped core).
    m_ref.train()
    m_fused.train()
    m_ref.zero_grad(set_to_none=True)
    m_fused.zero_grad(set_to_none=True)

    batch_ref = _make_packed_batch(tokens, response_len, include_ppo=(loss_type == "policy_loss"))
    batch_fused = {**_make_packed_batch(tokens, response_len, include_ppo=(loss_type == "policy_loss")), "lm_head": lm_head}

    loss_ref, _, _ = loss_function(
        args=args_ref,
        batch=batch_ref,
        num_microbatches=1,
        logits=m_ref(tokens, positions).unsqueeze(0),
        apply_megatron_loss_scaling=False,
    )
    loss_ref.backward()

    loss_fused, _, _ = loss_function(
        args=args_fused,
        batch=batch_fused,
        num_microbatches=1,
        logits=m_fused(tokens, positions).unsqueeze(0),
        apply_megatron_loss_scaling=False,
    )
    loss_fused.backward()

    torch.testing.assert_close(loss_fused.detach(), loss_ref.detach(), rtol=1e-4, atol=1e-4)
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fused.named_parameters(), strict=True):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {n1}"
        if p1.grad is not None:
            torch.testing.assert_close(p2.grad.float(), p1.grad.float(), rtol=2e-2, atol=2e-2, msg=f"grad mismatch on {n1}")


def _fsdp2_asymmetric_worker(
    rank: int, world_size: int, port: int, tmp_dir: str, cpu_offload: bool, gather_once: bool
) -> None:
    # Match TitanTrainer.__init__: checkpoint recompute in backward must stay on the main thread so thread-local
    # spmd_types mesh context remains active during MoE EP recompute.
    torch.autograd.set_multithreading_enabled(False)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        TORCHINDUCTOR_CACHE_DIR=os.path.join(tmp_dir, f"inductor_r{rank}"),
        TRITON_CACHE_DIR=os.path.join(tmp_dir, f"triton_r{rank}"),
    )
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    backend = "cpu:gloo,cuda:nccl" if cpu_offload else "nccl"
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
        device_id=device if not cpu_offload else None,
    )
    try:
        from argparse import Namespace

        import spmd_types as spmd
        from torchtitan.config import TrainingConfig
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.distributed.fsdp import post_validate_fsdp_for_cuda_graph
        from tests.fast.backends.inkling2_tiny import write_checkpoint_config

        from miles.backends.torchtitan_utils.config import build_model_config
        from miles.backends.torchtitan_utils.parallel import (
            create_titan_parallel_state,
            parallelism_context_from_config,
        )
        from miles.backends.training_utils.loss.hub.response_layout import PackedSlices
        from miles.backends.training_utils.parallel import set_parallel_state
        from miles.utils.distributed_utils import init_gloo_group

        init_gloo_group()
        p_cfg = ParallelismConfig(
            expert_parallel_degree=world_size,
            fsdp_reshard_after_forward="never" if gather_once else "default",
            fsdp_defer_gradient_reduction=gather_once,
        )
        p_ctx = parallelism_context_from_config(p_cfg, output_dir=tmp_dir)
        set_parallel_state(create_titan_parallel_state(p_ctx, is_pp_last_stage=True))

        t_cfg = TrainingConfig(
            max_context_length=256,
            num_tokens_per_microbatch_per_dp_rank=256,
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            enable_cpu_offload=cpu_offload,
        )

        # Build two identical FSDP2-wrapped Inkling2Models via TorchTitan's exact meta -> parallelize -> to_empty path.
        ckpt_dir = write_checkpoint_config(Path(tmp_dir) / f"r{rank}")
        cfg = build_model_config(
            Namespace(backend=Namespace(titan_model_name="inkling2", titan_model_flavor="tiny", seq_length=256)),
            parallelism=p_cfg,
            hf_assets_path=ckpt_dir,
        )
        init_device = "cpu" if cpu_offload else device
        buffer_device = device if cpu_offload else None
        with p_ctx.activate_spmd(), torch.device("meta"):
            m_ref = cfg.build()
            m_fused = cfg.build()
        with p_ctx.activate_spmd():
            m_ref = m_ref.parallelize(
                parallelism_context=p_ctx,
                training=t_cfg,
                parallelism=p_cfg,
                activation_remat=None,
                dump_folder=tmp_dir,
                local_compile_regions=cfg.local_compile_regions,
            )
            m_fused = m_fused.parallelize(
                parallelism_context=p_ctx,
                training=t_cfg,
                parallelism=p_cfg,
                activation_remat=None,
                dump_folder=tmp_dir,
                local_compile_regions=cfg.local_compile_regions,
            )
            for m in (m_ref, m_fused):
                m.to_empty(device=init_device)
                with torch.no_grad():
                    m.init_weights(buffer_device=buffer_device)
                m.train()
                for mod in m.modules():
                    if isinstance(mod, FSDPModule):
                        mod.set_force_sum_reduction_for_comms(True)

        torch.manual_seed(99 + rank)
        with torch.no_grad():
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_fused.named_parameters(), strict=True):
                l1 = p1.to_local() if isinstance(p1, DTensor) else p1
                l2 = p2.to_local() if isinstance(p2, DTensor) else p2
                l1.normal_(std=0.05)
                l2.copy_(l1)

        lm_head = attach_fused_lm_head(m_fused)

        # Deliberately ASYMMETRIC tile counts across ranks (seq_len >= 128 for FlexAttention prefill kernel):
        #   Microbatch 0: rank 0 scores 55 rows (4 tiles of 16), rank 1 scores 11 rows (1 tile of 16).
        #   Microbatch 1: rank 0 scores 37 rows (3 tiles of 16), rank 1 scores 0 rows (empty tile!).
        g = torch.Generator(device=device).manual_seed(100 + rank)
        mb_specs = [
            (torch.randint(0, TEXT_CONFIG["unpadded_vocab_size"], (160,), device=device, generator=g), 55 if rank == 0 else 11),
            (torch.randint(0, TEXT_CONFIG["unpadded_vocab_size"], (144,), device=device, generator=g), 37 if rank == 0 else 0),
        ]

        args_ref = make_args(
            loss_type="policy_loss",
            log_probs_backend="fused",
            entropy_coef=0.01,
            observe_training_entropy=False,
            rollout_temperature=1.0,
        )
        args_ref.train_backend = "torchtitan"
        args_fused = make_args(
            loss_type="policy_loss",
            log_probs_backend="fused_lm_head",
            log_probs_chunk_size=16,
            entropy_coef=0.01,
            observe_training_entropy=False,
            rollout_temperature=1.0,
        )
        args_fused.train_backend = "torchtitan"

        with p_ctx.activate_spmd():
            # Forward-only no_grad check with asymmetric tile counts through PackedSlices (must not deadlock!),
            # followed by TorchTitan's grouped-forward cleanup (`post_validate_fsdp_for_cuda_graph`).
            with torch.no_grad():
                tok0, rlen0 = mb_specs[0]
                pos0 = torch.arange(tok0.numel(), device=device)
                logits0 = m_ref(tok0, pos0).unsqueeze(0)
                hidden0 = m_fused(tok0, pos0).unsqueeze(0)
                bf_ref = _make_packed_batch(tok0, rlen0, include_ppo=False)
                bf_fused = {**_make_packed_batch(tok0, rlen0, include_ppo=False), "lm_head": lm_head}
                lp_ref = PackedSlices.build(args_ref, bf_ref, logits0).forward_log_probs(
                    logits0, with_entropy=True, use_sampling_mask=False
                )
                lp_fused = PackedSlices.build(args_fused, bf_fused, hidden0).forward_log_probs(
                    hidden0, with_entropy=True, use_sampling_mask=False
                )
                torch.testing.assert_close(lp_fused["log_probs"][0], lp_ref["log_probs"][0], rtol=1e-4, atol=1e-4)
            post_validate_fsdp_for_cuda_graph([m_ref, m_fused])
            for mod in m_fused.modules():
                if isinstance(mod, FSDPModule):
                    assert not mod._get_fsdp_state()._modules_to_run_forward

            # 2-microbatch training forward+backward with asymmetric tile counts + 0-row rank.
            m_ref.zero_grad(set_to_none=True)
            m_fused.zero_grad(set_to_none=True)
            for mb_idx, (tok, rlen) in enumerate(mb_specs):
                is_last = mb_idx == len(mb_specs) - 1
                if gather_once:
                    for root in (m_ref, m_fused):
                        root.set_is_last_backward(is_last)
                        root.set_reshard_after_backward(is_last)
                        root.set_requires_gradient_sync(is_last)
                pos = torch.arange(tok.numel(), device=device)
                b_ref = _make_packed_batch(tok, rlen, include_ppo=True)
                b_fused = {**_make_packed_batch(tok, rlen, include_ppo=True), "lm_head": lm_head}

                l_ref, _, _ = loss_function(
                    args=args_ref,
                    batch=b_ref,
                    num_microbatches=2,
                    logits=m_ref(tok, pos).unsqueeze(0),
                    apply_megatron_loss_scaling=False,
                )
                with spmd.no_typecheck():
                    l_ref.backward()

                l_fused, _, _ = loss_function(
                    args=args_fused,
                    batch=b_fused,
                    num_microbatches=2,
                    logits=m_fused(tok, pos).unsqueeze(0),
                    apply_megatron_loss_scaling=False,
                )
                with spmd.no_typecheck():
                    l_fused.backward()

        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fused.named_parameters(), strict=True):
            assert n1 == n2
            g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
            g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
            assert (g1 is None) == (g2 is None), f"rank {rank} grad presence mismatch on {n1}"
            if g1 is not None:
                torch.testing.assert_close(g2.float(), g1.float(), rtol=3e-2, atol=3e-2, msg=f"rank {rank} grad mismatch on {n1}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("cpu_offload", "gather_once"),
    [(False, False), (True, False), (False, True)],
    ids=["gpu_state", "cpu_offload", "gather_once"],
)
def test_two_gpu_fsdp2_asymmetric_tiles_and_empty_rank(cpu_offload, gather_once):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 GPUs")
    port = find_free_port()
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(_fsdp2_asymmetric_worker, args=(2, port, tmp_dir, cpu_offload, gather_once), nprocs=2, join=True)


def test_real_inkling2_dims_49k_peak_memory_stays_under_12gb():
    """At exact Inkling-2-Mini dims (T=49152, H=2304, V=201024/200058, cap=30.0), full materialized softcap
    logits would allocate ~118 GiB; tiled `fused_lm_head` (`tile_rows=2048`) must stay under 12 GiB."""
    from miles.backends.training_utils.loss.hub.fused_log_probs import fused_lm_head_log_probs_and_entropy
    from miles.backends.torchtitan_utils.models.inkling2.model import _Fp32OutMatmul, _Softcap

    seq_len, dim, vocab, unpadded, tile_rows = 49_152, 2304, 201_024, 200_058, 2048
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    hidden = torch.randn(seq_len, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lm_head = Fp32OutLinear(Fp32OutLinear.Config(in_features=dim, out_features=vocab)).to(
        device="cuda", dtype=torch.bfloat16
    )
    rows = torch.arange(seq_len, device="cuda")
    targets = torch.randint(0, unpadded, (seq_len,), device="cuda")

    def project(h_tile: torch.Tensor) -> torch.Tensor:
        raw = _Fp32OutMatmul.apply(h_tile, lm_head.weight.to(h_tile.dtype))[..., :unpadded]
        return _Softcap.apply(raw, 30.0)

    log_probs, entropy = fused_lm_head_log_probs_and_entropy(
        hidden,
        project,
        rows,
        targets,
        tp_group=None,
        with_entropy=True,
        entropy_requires_grad=False,
        tile_rows=tile_rows,
    )
    log_probs.mean().backward()
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    assert hidden.grad is not None and lm_head.weight.grad is not None
    assert peak_gb < 12.0, f"expected peak VRAM < 12 GiB at 49k tokens, got {peak_gb:.2f} GiB"
