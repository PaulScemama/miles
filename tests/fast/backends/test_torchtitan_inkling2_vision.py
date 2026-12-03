import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tests.ci.ci_register import register_cpu_ci
from torch import nn

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

pytest.importorskip("torchtitan")

from miles.backends.torchtitan_utils.models.inkling2.vision import (  # noqa: E402
    DEFAULT_IMAGE_TOKEN_ID,
    IMAGE_INPUT_KEYS,
    SGLANG_IMAGE_TOKEN_ID,
    Inkling2ImageEncoder,
    _load_vision_configs,
    _load_visual_state_dict,
    has_visual_weights,
    image_token_mask,
    write_image_features,
)

_IMAGE_ID = 9
_VISION_CONFIG = {
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 32,
    "projector_bias": False,
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "mlp_ratio": 2.0,
    "posemb_grid_size": 4,
    "layer_norm_eps": 1e-5,
}


class _FakeEncoder:
    """Returns deterministic features [num_patches, dim] and records every call's grid."""

    def __init__(self, features: torch.Tensor):
        self.features = features
        self.calls: list[tuple[tuple[int, ...], list[list[int]]]] = []
        self.applied: int = 0

    def apply_tensors(self, fn) -> None:
        self.applied += 1
        self.features = fn(self.features).to(dtype=self.features.dtype)

    def encode(self, vision_patches_bthwc: torch.Tensor, vision_grid_thw: torch.Tensor) -> torch.Tensor:
        self.calls.append((tuple(vision_patches_bthwc.shape), vision_grid_thw.tolist()))
        return self.features


def test_write_image_features_replaces_only_image_rows_and_zeros_their_input_grad():
    tokens = torch.tensor([1, _IMAGE_ID, _IMAGE_ID, 2, _IMAGE_ID, 3])
    h = torch.randn(6, 4, requires_grad=True)
    features = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    out = write_image_features(h, tokens, image_token_id=_IMAGE_ID, features=features)

    is_image = tokens == _IMAGE_ID
    assert torch.equal(out[is_image], features)
    assert torch.equal(out[~is_image], h[~is_image])
    out.sum().backward()
    assert torch.equal(h.grad[is_image], torch.zeros(3, 4))
    assert torch.equal(h.grad[~is_image], torch.ones(3, 4))


def test_write_image_features_rejects_mismatched_shapes_and_counts():
    tokens = torch.tensor([1, _IMAGE_ID, _IMAGE_ID, 2])
    h = torch.zeros(4, 8)
    with pytest.raises(ValueError, match="expected 2D decoder embeddings"):
        write_image_features(h.unsqueeze(0), tokens, image_token_id=_IMAGE_ID, features=torch.zeros(2, 8))
    with pytest.raises(ValueError, match="tokens length 3 does not match decoder embeddings length 4"):
        write_image_features(h, tokens[:3], image_token_id=_IMAGE_ID, features=torch.zeros(2, 8))
    with pytest.raises(ValueError, match="2 image token.*3 feature row"):
        write_image_features(h, tokens, image_token_id=_IMAGE_ID, features=torch.zeros(3, 8))
    with pytest.raises(ValueError, match="does not match decoder width 8"):
        write_image_features(h, tokens, image_token_id=_IMAGE_ID, features=torch.zeros(2, 4))


def test_default_image_token_id_accepts_sglang_negative_sentinel_and_rejects_mixed(tmp_path):
    _, model = _build_mm_model(
        tmp_path / "default_id",
        image_token_id=None,
        text_overrides={"vocab_size": 201024, "unpadded_vocab_size": 200058},
    )
    tokens = torch.tensor([1, SGLANG_IMAGE_TOKEN_ID, SGLANG_IMAGE_TOKEN_ID, 2])
    features = torch.full((2, 64), 2.5, dtype=torch.bfloat16)
    model.__dict__["_image_encoder"] = _FakeEncoder(features)
    patches = torch.zeros(2, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 2]], dtype=torch.int64)

    out = model._embed_tokens(tokens, vision_patches_bthwc=patches, vision_grid_thw=grid)
    assert torch.equal(out[1:3], features)

    model.zero_grad()
    out.float().sum().backward()
    # Sentinel rows were masked to 0 before lookup and overwritten, so row 0 receives zero gradient too.
    assert torch.equal(model.tok_embeddings.weight.grad[0], torch.zeros(64))
    assert model.tok_embeddings.weight.grad[1].abs().sum() > 0

    mixed = torch.tensor([1, DEFAULT_IMAGE_TOKEN_ID, SGLANG_IMAGE_TOKEN_ID, 2])
    with pytest.raises(ValueError, match="mixes HF image token"):
        image_token_mask(mixed, image_token_id=DEFAULT_IMAGE_TOKEN_ID)


def test_visual_weight_loading_handles_indexed_unindexed_and_text_only(tmp_path):
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    save_file(
        {"model.visual.proj_in.weight": torch.ones(2, 3), "model.llm.norm.weight": torch.zeros(3)},
        sharded / "a.safetensors",
    )
    save_file({"model.visual.proj_out.weight": torch.full((4, 2), 2.0)}, sharded / "b.safetensors")
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.visual.proj_in.weight": "a.safetensors",
                    "model.llm.norm.weight": "a.safetensors",
                    "model.visual.proj_out.weight": "b.safetensors",
                }
            }
        )
    )
    assert has_visual_weights(str(sharded))
    sd = _load_visual_state_dict(str(sharded))
    assert set(sd) == {"proj_in.weight", "proj_out.weight"}
    assert torch.equal(sd["proj_in.weight"], torch.ones(2, 3))
    assert torch.equal(sd["proj_out.weight"], torch.full((4, 2), 2.0))

    unindexed = tmp_path / "unindexed"
    unindexed.mkdir()
    save_file({"model.visual.w": torch.tensor([1.0, 2.0])}, unindexed / "model-00001-of-00001.safetensors")
    assert has_visual_weights(str(unindexed))
    assert torch.equal(_load_visual_state_dict(str(unindexed))["w"], torch.tensor([1.0, 2.0]))

    text_only = tmp_path / "text_only"
    text_only.mkdir()
    save_file({"model.llm.norm.weight": torch.zeros(3)}, text_only / "model.safetensors")
    assert not has_visual_weights(str(text_only))
    with pytest.raises(RuntimeError, match="no model.visual. weights"):
        _load_visual_state_dict(str(text_only))


def test_load_vision_configs_reads_checkpoint_and_rejects_missing(tmp_path):
    ckpt = tmp_path / "mm"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"vision_config": _VISION_CONFIG, "text_config": {"hidden_size": 64}})
    )
    vision_cfg, hidden = _load_vision_configs(str(ckpt))
    assert vision_cfg == _VISION_CONFIG
    assert hidden == 64

    text_only = tmp_path / "text"
    text_only.mkdir()
    (text_only / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 64}}))
    with pytest.raises(ValueError, match="no vision_config dict"):
        _load_vision_configs(str(text_only))


def _write_mm_config(directory, *, vision_config=_VISION_CONFIG, image_token_id=None, text_overrides=None):
    from tests.fast.backends.inkling2_tiny import TEXT_CONFIG

    config = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {**TEXT_CONFIG, **(text_overrides or {})},
    }
    if vision_config is not None:
        config["vision_config"] = vision_config
    if image_token_id is not None:
        config["image_token_id"] = image_token_id
    directory.mkdir(exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


def _build_mm_model(directory, *, vision_config=_VISION_CONFIG, image_token_id=_IMAGE_ID, text_overrides=None):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    checkpoint = _write_mm_config(
        directory, vision_config=vision_config, image_token_id=image_token_id, text_overrides=text_overrides
    )
    config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="inkling2", titan_model_flavor="tiny", seq_length=256)),
        parallelism=ParallelismConfig(),
        hf_assets_path=checkpoint,
    )
    torch.manual_seed(0)
    model = config.build()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.1)
    return config, model


def test_model_config_derives_and_validates_image_token_id(tmp_path):
    cfg_default, _ = _build_mm_model(
        tmp_path / "default_id",
        image_token_id=None,
        text_overrides={"vocab_size": 201024, "unpadded_vocab_size": 200058},
    )
    assert cfg_default.image_token_id == DEFAULT_IMAGE_TOKEN_ID

    cfg_explicit, _ = _build_mm_model(tmp_path / "explicit_id", image_token_id=_IMAGE_ID)
    assert cfg_explicit.image_token_id == _IMAGE_ID

    cfg_text, _ = _build_mm_model(tmp_path / "text_only", vision_config=None, image_token_id=None)
    assert cfg_text.image_token_id is None

    for bad_id in (0, -101, 128):
        with pytest.raises(ValueError, match="must satisfy 0 < image_token_id < vocab_size"):
            _build_mm_model(tmp_path / f"bad_{bad_id}", image_token_id=bad_id)


def test_attached_encoder_stays_out_of_state_dict_but_moves_on_apply(tmp_path):
    _, model = _build_mm_model(tmp_path / "ckpt")
    before_params = set(dict(model.named_parameters()))
    before_state = set(model.state_dict())

    # Text-only checkpoint without model.visual.* weights leaves attach_vision_tower a no-op.
    model.attach_vision_tower(str(tmp_path / "ckpt"), device=torch.device("cpu"), dtype=torch.bfloat16)
    assert "_image_encoder" not in model.__dict__

    class _DummyVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, dtype=torch.bfloat16)
            self.register_buffer("_clip_mean", torch.ones(3, dtype=torch.float32), persistent=False)

    encoder = object.__new__(Inkling2ImageEncoder)
    encoder.visual = _DummyVisual()
    encoder._dtype = torch.bfloat16
    model.__dict__["_image_encoder"] = encoder

    assert set(dict(model.named_parameters())) == before_params
    assert set(model.state_dict()) == before_state
    model.project_row_norms()

    # _apply moves the hidden tower while preserving bf16 weights and fp32 _clip_mean.
    seen = []

    def _record_and_cast(t: torch.Tensor) -> torch.Tensor:
        seen.append(t.shape)
        return t.to(dtype=torch.bfloat16)

    model._apply(_record_and_cast)
    assert (3,) in seen
    assert encoder.visual.proj.weight.dtype == torch.bfloat16
    assert encoder.visual._clip_mean.dtype == torch.float32


def test_preprocess_inputs_passes_image_tensors_through_without_mutating_caller_dict(tmp_path, monkeypatch):
    from torchtitan.models.common.decoder import Decoder

    _, model = _build_mm_model(tmp_path / "mm")
    seen_decoder_keys: list[set[str]] = []

    def _fake_super_preprocess(self, input_dict, **kwargs):
        seen_decoder_keys.append(set(input_dict))
        return input_dict["input"], input_dict["labels"], {"positions": input_dict["positions"]}, {}

    monkeypatch.setattr(Decoder, "preprocess_inputs", _fake_super_preprocess)

    patches = torch.zeros(2, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 2]], dtype=torch.int64)
    original = torch.tensor([[1, 40, 80]], dtype=torch.int64)
    input_dict = {
        "input": torch.tensor([1, _IMAGE_ID, _IMAGE_ID, 2]),
        "labels": torch.zeros(4, dtype=torch.long),
        "positions": torch.arange(4),
        "vision_patches_bthwc": patches,
        "vision_grid_thw": grid,
        "vision_original_thw": original,
    }
    before_keys = set(input_dict)

    _, _, model_kwargs, _ = model.preprocess_inputs(input_dict)

    assert set(input_dict) == before_keys
    assert seen_decoder_keys == [{"input", "labels", "positions"}]
    assert model_kwargs["vision_patches_bthwc"] is patches
    assert model_kwargs["vision_grid_thw"] is grid
    assert model_kwargs["vision_original_thw"] is original


def test_embed_tokens_injects_raw_vision_features_after_embed_norm(tmp_path):
    _, model = _build_mm_model(tmp_path / "mm")
    tokens = torch.tensor([1, _IMAGE_ID, _IMAGE_ID, 2, 3, _IMAGE_ID])

    # Without image tensors, embedding stays bit-identical whether or not an encoder is attached.
    out_plain = model._embed_tokens(tokens)
    features = torch.full((3, 64), 3.5, dtype=torch.bfloat16)
    encoder = _FakeEncoder(features)
    model.__dict__["_image_encoder"] = encoder
    assert torch.equal(model._embed_tokens(tokens), out_plain)
    assert encoder.calls == []

    # Injected vision rows bypass embed_norm (their exact values land in partial), while text rows stay normalized.
    patches = torch.zeros(3, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 2], [1, 1, 1]], dtype=torch.int64)
    out_mm = model._embed_tokens(tokens, vision_patches_bthwc=patches, vision_grid_thw=grid)
    assert encoder.calls == [((3, 2, 40, 40, 3), [[1, 1, 2], [1, 1, 1]])]
    assert torch.equal(out_mm[tokens == _IMAGE_ID], features)
    assert torch.equal(out_mm[tokens != _IMAGE_ID], out_plain[tokens != _IMAGE_ID])

    # Gradients flow into tok_embeddings on text rows only, never on image rows.
    model.zero_grad()
    out_mm.float().sum().backward()
    assert torch.equal(model.tok_embeddings.weight.grad[_IMAGE_ID], torch.zeros(64))
    assert model.tok_embeddings.weight.grad[1].abs().sum() > 0


def test_embed_tokens_refuses_incomplete_or_unattached_vision_inputs(tmp_path):
    _, model = _build_mm_model(tmp_path / "mm")
    tokens = torch.tensor([1, _IMAGE_ID, 2])
    patches = torch.zeros(1, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 1]], dtype=torch.int64)

    with pytest.raises(ValueError, match="both vision_patches_bthwc and vision_grid_thw"):
        model._embed_tokens(tokens, vision_patches_bthwc=patches)
    with pytest.raises(ValueError, match="both vision_patches_bthwc and vision_grid_thw"):
        model._embed_tokens(tokens, vision_grid_thw=grid)
    with pytest.raises(RuntimeError, match="no vision tower is attached"):
        model._embed_tokens(tokens, vision_patches_bthwc=patches, vision_grid_thw=grid)


def test_trainer_image_inputs_uses_model_declared_keys_and_rejects_unsupported(tmp_path):
    _, model = _build_mm_model(tmp_path / "mm")
    from miles.backends.torchtitan_utils.trainer import TitanTrainer, _model_image_input_keys

    trainer = SimpleNamespace(model_parts=[model], _image_input_keys=_model_image_input_keys(model))
    assert trainer._image_input_keys == frozenset(IMAGE_INPUT_KEYS)

    patches = torch.zeros(1, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 1, 1]], dtype=torch.int64)
    original = torch.tensor([[1, 40, 40]], dtype=torch.int64)
    batch = {
        "multimodal_train_inputs": {
            "vision_patches_bthwc": patches,
            "vision_grid_thw": grid,
            "vision_original_thw": original,
        }
    }
    assert TitanTrainer._image_inputs(trainer, batch) == batch["multimodal_train_inputs"]
    assert TitanTrainer._image_inputs(trainer, {}) == {}
    assert TitanTrainer._image_inputs(trainer, {"multimodal_train_inputs": None}) == {}

    with pytest.raises(ValueError, match="unsupported_key"):
        TitanTrainer._image_inputs(trainer, {"multimodal_train_inputs": {"unsupported_key": torch.zeros(1)}})

    class _TextOnlyModel:
        def forward(self, tokens, positions=None):
            return tokens

    text_model = _TextOnlyModel()
    text_trainer = SimpleNamespace(model_parts=[text_model], _image_input_keys=_model_image_input_keys(text_model))
    assert text_trainer._image_input_keys == frozenset()
    with pytest.raises(ValueError, match="vision_patches_bthwc"):
        TitanTrainer._image_inputs(text_trainer, batch)
