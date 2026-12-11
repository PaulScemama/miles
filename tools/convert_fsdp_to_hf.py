import argparse
import os
import pickle
import shutil
import time

import torch
import torch.distributed.checkpoint as dist_cp
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
from typing_extensions import override

from miles.utils.hf_utils.config import load_hf_config


class UnpicklerWrapper(pickle.Unpickler):
    @override
    def find_class(self, mod_name, name):
        class DummyClass:
            def __init__(self, *args, **kwargs):
                pass

        if mod_name.startswith("megatron") or mod_name.startswith("glm"):
            return DummyClass
        return super().find_class(mod_name, name)


class WrappedStorageReader(dist_cp.FileSystemReader):
    @override
    def read_metadata(self):
        path = self.fs.concat_path(self.path, ".metadata")
        with self.fs.create_stream(path, "rb") as metadata_file:
            metadata = UnpicklerWrapper(metadata_file).load()
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = dist_cp.StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        if metadata.planner_data is None:
            metadata.planner_data = {}
        return metadata


class EmptyStateDictLoadPlanner(dist_cp.default_planner.DefaultLoadPlanner):
    @override
    def set_up_planner(
        self,
        state_dict: dist_cp.metadata.STATE_DICT_TYPE,
        metadata: dist_cp.metadata.Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        for k, v in metadata.state_dict_metadata.items():
            if "optimizer" in k:
                continue
            print(f"find {k} in torch_dist ckpt")
            if isinstance(v, dist_cp.metadata.TensorStorageMetadata):
                v = torch.empty(v.size, dtype=v.properties.dtype)  # type: ignore[assignment]
            state_dict[k] = v
        super().set_up_planner(state_dict, metadata, is_coordinator)


def _detect_model_dir(input_dir: str) -> str:
    model_dir = os.path.join(input_dir, "model")
    return model_dir if os.path.isdir(model_dir) else input_dir


def _load_fsdp_state_dict(input_dir: str) -> dict[str, torch.Tensor]:
    state_dict: dict[str, torch.Tensor] = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict,
        storage_reader=WrappedStorageReader(input_dir),
        planner=EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    return state_dict


def _get_candidate_prefixes(keys: list[str]) -> list[str]:
    predefined = [
        "model_state.model.",
        "model_state.",
        "model.",
        "module.",
        "",
    ]

    detected: set[str] = set()
    for key in keys:
        for prefix in predefined:
            if prefix and key.startswith(prefix):
                detected.add(prefix)

    # Always keep empty string as a fall back option for exact match.
    detected.add("")
    # Preserve predefined order while keeping only detected prefixes.
    return [p for p in predefined if p in detected]


def _strip_best_prefix(keys: list[str], target_keys: set[str]) -> tuple[str, int]:
    best_prefix = ""
    best_match = -1

    for prefix in _get_candidate_prefixes(keys):
        mapped_keys = {k.removeprefix(prefix) for k in keys}
        match_count = len(mapped_keys & target_keys)
        if match_count > best_match:
            best_match = match_count
            best_prefix = prefix

    return best_prefix, best_match


def _convert_fsdp_to_hf(
    origin_hf_dir: str,
    input_dir: str,
    output_dir: str,
) -> None:
    print(f"loading FSDP model from {input_dir}")
    t = time.time()
    state_dict = _load_fsdp_state_dict(input_dir)
    print(f"FSDP model loaded in {time.time()-t:.2f} sec.")

    tensor_items = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}

    from accelerate import init_empty_weights

    config = load_hf_config(origin_hf_dir)
    model_cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    with init_empty_weights():
        hf_model = model_cls.from_config(config, trust_remote_code=True, dtype=torch.bfloat16)
    target_keys = set(hf_model.state_dict().keys())

    best_prefix, best_match = _strip_best_prefix(list(tensor_items.keys()), target_keys)
    total_keys = len(tensor_items)

    print(f"Using prefix '{best_prefix}' for key mapping. " f"Matched {best_match}/{total_keys} parameter keys.")

    model_state = {k.removeprefix(best_prefix): v for k, v in tensor_items.items()}

    if not model_state:
        raise ValueError(
            "No model weights found in checkpoint. "
            "Please pass the checkpoint directory (e.g. iter_xxx or iter_xxx/model)."
        )

    # Backfill frozen host-resident weights (e.g. Qwen4's 41 GB PLE n-gram table) from origin_hf_dir.
    missing_from_dcp = sorted(target_keys - set(model_state.keys()))
    if missing_from_dcp:
        import json
        from safetensors import safe_open

        idx_path = os.path.join(origin_hf_dir, "model.safetensors.index.json")
        weight_map = json.load(open(idx_path)).get("weight_map", {}) if os.path.isfile(idx_path) else {}
        by_shard: dict[str, list[str]] = {}
        for k in missing_from_dcp:
            shard = weight_map.get(k) or ("model.safetensors" if os.path.isfile(os.path.join(origin_hf_dir, "model.safetensors")) else None)
            if shard:
                by_shard.setdefault(shard, []).append(k)
        for shard, keys in by_shard.items():
            with safe_open(os.path.join(origin_hf_dir, shard), framework="pt", device="cpu") as f:
                for k in keys:
                    model_state[k] = f.get_tensor(k)
        print(f"Backfilled {sum(len(v) for v in by_shard.values())} frozen keys from {origin_hf_dir}: {missing_from_dcp[:10]}")

    missing, unexpected = hf_model.load_state_dict(model_state, strict=False, assign=True)
    if missing:
        # Backfill frozen host-resident tensors (e.g. Qwen4's 41 GB PLE n-gram table) from origin_hf_dir.
        import json as _json
        from safetensors import safe_open

        index_path = os.path.join(origin_hf_dir, "model.safetensors.index.json")
        weight_map = {}
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as fh:
                weight_map = _json.load(fh).get("weight_map") or {}
        backfilled = {}
        by_shard: dict[str, list[str]] = {}
        for k in missing:
            rel = weight_map.get(k)
            if rel:
                by_shard.setdefault(os.path.join(origin_hf_dir, rel), []).append(k)
        for shard_path, keys in by_shard.items():
            if os.path.isfile(shard_path):
                with safe_open(shard_path, framework="pt", device="cpu") as sf:
                    for k in keys:
                        if k in sf.keys():
                            backfilled[k] = sf.get_tensor(k)
        if backfilled:
            print(f"Backfilled {len(backfilled)} frozen key(s) from origin_hf_dir: {list(backfilled.keys())[:10]}")
            model_state.update(backfilled)
            missing, unexpected = hf_model.load_state_dict(model_state, strict=False, assign=True)
    print(f"Missing keys ({len(missing)}): {missing[:20]}\nUnexpected keys ({len(unexpected)}): {unexpected[:20]}")

    target_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if target_dtype == torch.bfloat16 or target_dtype == "bfloat16":
        hf_model = hf_model.to(torch.bfloat16)

    os.makedirs(output_dir, exist_ok=True)
    hf_model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    print(f"Model weights saved to {output_dir}")


def copy_assets(origin_hf_dir: str, output_dir: str) -> None:
    for filename in os.listdir(origin_hf_dir):
        if filename.startswith(".") or filename == "model.safetensors.index.json" or filename.endswith(".safetensors"):
            continue
        origin_filename = os.path.join(origin_hf_dir, filename)
        dst = os.path.join(output_dir, filename)
        if os.path.isdir(origin_filename):
            print(f"copy dir from {origin_filename} to {dst}")
            shutil.copytree(origin_filename, dst, dirs_exist_ok=True)
            continue
        if not os.path.isfile(origin_filename):
            print(f"Skip {filename}, not a file.")
            continue
        print(f"copy from {origin_filename} to {dst}")
        shutil.copy(origin_filename, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--origin-hf-dir",
        type=str,
        required=True,
        help="The original Hugging Face model directory to load config/tokenizer assets.",
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Force overwrite the output directory if it exists."
    )
    args = parser.parse_args()

    if os.path.exists(args.output_dir) and not args.force:
        raise ValueError(f"Output directory {args.output_dir} already exists. Use --force to overwrite it.")

    model_dir = _detect_model_dir(args.input_dir)
    _convert_fsdp_to_hf(args.origin_hf_dir, model_dir, args.output_dir)
    copy_assets(args.origin_hf_dir, args.output_dir)
