from tests.ci.ci_register import register_cuda_ci

# flex attention returns the log-sum-exp the attention residuals read only on GPU
register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["torchtitan"], hardware=["hopper", "blackwell"], num_gpus=1
)

import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torchtitan")

from tests.fast.backends.inkling2_tiny import TEXT_CONFIG, as_trained, random_model  # noqa: E402


def test_a_packed_document_does_not_see_the_one_before_it(tmp_path):
    _, model = random_model(tmp_path)
    model = as_trained(model).cuda()
    first, second = 12, 10
    positions = torch.cat([torch.arange(first), torch.arange(second)]).cuda()
    tokens = torch.randint(0, TEXT_CONFIG["unpadded_vocab_size"], (first + second,), device="cuda")
    other_first = tokens.clone()
    other_first[:first] = torch.randint(0, TEXT_CONFIG["unpadded_vocab_size"], (first,), device="cuda")
    with torch.no_grad():
        logits = model(tokens, positions)
        logits_other_first = model(other_first, positions)
    assert logits.shape[-1] == TEXT_CONFIG["unpadded_vocab_size"]
    assert logits.abs().max() <= TEXT_CONFIG["final_logit_softcapping"]
    torch.testing.assert_close(logits[first:], logits_other_first[first:])
    assert not torch.allclose(logits[:first], logits_other_first[:first])


def test_multimodal_forward_and_backward_use_frozen_vision_features(tmp_path):
    image_id = 9
    _, model = random_model(tmp_path)
    model.image_token_id = image_id
    model = as_trained(model).cuda()

    class _FakeEncoder:
        def encode(self, vision_patches_bthwc, vision_grid_thw):
            return torch.full(
                (vision_patches_bthwc.shape[0], TEXT_CONFIG["hidden_size"]),
                2.5,
                device=vision_patches_bthwc.device,
                dtype=torch.bfloat16,
            )

    model.__dict__["_image_encoder"] = _FakeEncoder()
    tokens = torch.tensor([1, image_id, image_id, 2, 3, image_id, 4, 5], device="cuda")
    positions = torch.arange(tokens.numel(), device="cuda")
    patches = torch.zeros(3, 2, 40, 40, 3, dtype=torch.bfloat16, device="cuda")
    grid = torch.tensor([[1, 1, 2], [1, 1, 1]], dtype=torch.int64)

    with torch.no_grad():
        logits_text = model(tokens, positions)
        logits_mm = model(tokens, positions, vision_patches_bthwc=patches, vision_grid_thw=grid)
    assert not torch.allclose(logits_mm, logits_text)

    model.train()
    model.zero_grad()
    model(tokens, positions, vision_patches_bthwc=patches, vision_grid_thw=grid).sum().backward()
    assert torch.equal(model.tok_embeddings.weight.grad[image_id], torch.zeros_like(model.tok_embeddings.weight[0]))
    assert model.tok_embeddings.weight.grad[1].abs().sum() > 0


def test_attach_vision_tower_runs_real_inkling2_vision_encoder_on_gpu(tmp_path):
    """End-to-end check of SGLang's Inkling2VisionEncoder through attach_vision_tower, parity, and offload."""
    import json

    from safetensors.torch import save_file

    inkling2_vision = pytest.importorskip("sglang.srt.models.inkling2_vision")
    from miles.backends.training_utils.torch_native.offload import move_train_state

    image_id = 9
    vision_config = {
        "temporal_patch_size": 2,
        "native_patch_size": 4,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 64,
        "projector_bias": False,
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "mlp_ratio": 2.0,
        "posemb_grid_size": 4,
        "layer_norm_eps": 1e-5,
    }
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "model_type": "inkling2_loop",
                "image_token_id": image_id,
                "text_config": TEXT_CONFIG,
                "vision_config": vision_config,
            }
        )
    )
    torch.manual_seed(0)
    ref_encoder = inkling2_vision.Inkling2VisionEncoder(vision_config, TEXT_CONFIG["hidden_size"]).cuda().eval()
    with torch.no_grad():
        for param in ref_encoder.parameters():
            param.normal_(std=0.05)
    save_file({f"model.visual.{k}": v.cpu() for k, v in ref_encoder.state_dict().items()}, ckpt / "model.safetensors")

    _, model = random_model(tmp_path / "model_cfg")
    model.image_token_id = image_id
    model = as_trained(model).cuda()
    model.attach_vision_tower(str(ckpt), device=torch.device("cuda:0"), dtype=torch.bfloat16)

    # side = native_patch_size * adapter_merge_size = 8; two images of 1x2 and 1x1 merged patches -> 3 image tokens.
    # Pass grid on CUDA too (matching token_space_media_process) and include vision_original_thw.
    side = vision_config["native_patch_size"] * vision_config["adapter_merge_size"]
    patches = torch.randn(3, vision_config["temporal_patch_size"], side, side, 3, dtype=torch.bfloat16, device="cuda")
    grid_cpu = torch.tensor([[1, 1, 2], [1, 1, 1]], dtype=torch.int64)
    grid_cuda = grid_cpu.cuda()
    original_thw = torch.tensor([[1, side, 2 * side], [1, side, side]], dtype=torch.int64, device="cuda")
    tokens = torch.tensor([1, image_id, image_id, 2, image_id, 3], device="cuda")
    positions = torch.arange(tokens.numel(), device="cuda")

    with torch.no_grad():
        expected_features = ref_encoder(patches, grid_cpu)
        captured = {}

        def _capture(_mod, args):
            captured["partial"] = args[1].detach().clone()

        handle = model.layers["0"].register_forward_pre_hook(_capture)
        try:
            logits_text = model(tokens, positions)
            logits_mm = model(
                tokens,
                positions,
                vision_patches_bthwc=patches,
                vision_grid_thw=grid_cuda,
                vision_original_thw=original_thw,
            )
        finally:
            handle.remove()

    assert logits_mm.isfinite().all()
    assert not torch.allclose(logits_mm, logits_text)
    torch.testing.assert_close(captured["partial"][tokens == image_id], expected_features)

    # Offload and reload must move the hidden vision tower off and back onto CUDA cleanly.
    encoder = model.__dict__["_image_encoder"]
    move_train_state([model], [], to_host=True)
    assert all(p.device.type == "cpu" for p in encoder.visual.parameters())
    assert encoder.visual._clip_mean.dtype == torch.float32
    move_train_state([model], [], to_host=False)
    assert all(p.device.type == "cuda" for p in encoder.visual.parameters())

    model.train()
    model.zero_grad()
    model(tokens, positions, vision_patches_bthwc=patches, vision_grid_thw=grid_cuda).sum().backward()
    assert torch.equal(model.tok_embeddings.weight.grad[image_id], torch.zeros_like(model.tok_embeddings.weight[0]))
    assert model.tok_embeddings.weight.grad[1].abs().sum() > 0
