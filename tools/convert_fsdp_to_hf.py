import argparse
import json
import os
import pickle
import re
import shutil
import time

import torch
import torch.distributed.checkpoint as dist_cp
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
from typing_extensions import override

from miles.utils.hf_utils.config import load_hf_config

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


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


def _read_origin_index_and_dtypes(origin_hf_dir: str) -> tuple[dict[str, str], dict[str, torch.dtype]]:
    """Read `(weight_map, key_to_dtype)` from `origin_hf_dir` safetensors headers without loading tensor data."""
    idx_path = os.path.join(origin_hf_dir, "model.safetensors.index.json")
    weight_map: dict[str, str] = {}
    if os.path.isfile(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        shard_files = sorted(set(weight_map.values()))
    elif os.path.isfile(os.path.join(origin_hf_dir, "model.safetensors")):
        shard_files = ["model.safetensors"]
    else:
        shard_files = []

    dtypes: dict[str, torch.dtype] = {}
    for shard in shard_files:
        shard_path = os.path.join(origin_hf_dir, shard)
        if not os.path.isfile(shard_path):
            continue
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                dt = _SAFETENSORS_DTYPE_MAP.get(f.get_slice(k).get_dtype())
                if dt is not None:
                    dtypes[k] = dt
    return weight_map, dtypes


def _resolve_fallback_dtype(config) -> torch.dtype | None:
    raw = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(raw)
    return None


def _shard_tensor_bytes(shard_path: str) -> tuple[list[str], int]:
    keys: list[str] = []
    total_bytes = 0
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            dt = _SAFETENSORS_DTYPE_MAP[sl.get_dtype()]
            numel = 1
            for dim in sl.get_shape():
                numel *= int(dim)
            total_bytes += numel * torch.empty((), dtype=dt).element_size()
            keys.append(k)
    return keys, total_bytes


def _append_preserved_sharded_weights(
    *,
    origin_hf_dir: str,
    output_dir: str,
    origin_weight_map: dict[str, str],
    sharded_prefixes: dict[str, list[tuple[int, str, str]]],
) -> None:
    """Copy frozen sharded weights (e.g. Qwen4's 128 PLE shards) intact into `output_dir` and renumber HF shards."""
    wanted_by_orig_shard: dict[str, list[str]] = {}
    for parts_meta in sharded_prefixes.values():
        for _, wk, ws in parts_meta:
            wanted_by_orig_shard.setdefault(ws, []).append(wk)

    all_keys_by_orig_shard: dict[str, set[str]] = {}
    for wk, ws in origin_weight_map.items():
        all_keys_by_orig_shard.setdefault(ws, set()).add(wk)

    # Collect the shards `save_pretrained` wrote (either sharded index or single model.safetensors).
    out_index = os.path.join(output_dir, "model.safetensors.index.json")
    existing_shards: list[str] = []
    if os.path.isfile(out_index):
        with open(out_index, encoding="utf-8") as f:
            wm = json.load(f).get("weight_map", {})
        existing_shards = sorted(set(wm.values()))
    elif os.path.isfile(os.path.join(output_dir, "model.safetensors")):
        existing_shards = ["model.safetensors"]

    staged_paths: list[str] = []
    for i, sname in enumerate(existing_shards):
        tmp_path = os.path.join(output_dir, f".stage_model_{i:05d}.safetensors")
        os.replace(os.path.join(output_dir, sname), tmp_path)
        staged_paths.append(tmp_path)

    for j, (orig_shard, wanted_keys) in enumerate(sorted(wanted_by_orig_shard.items())):
        tmp_path = os.path.join(output_dir, f".stage_sharded_{j:05d}.safetensors")
        src_path = os.path.join(origin_hf_dir, orig_shard)
        if set(wanted_keys) == all_keys_by_orig_shard.get(orig_shard, set()):
            # Pure frozen-shard file (e.g. Qwen4 shards 00001..00010): copy bytes directly with 0 RAM.
            shutil.copy2(src_path, tmp_path)
        else:
            subset: dict[str, torch.Tensor] = {}
            with safe_open(src_path, framework="pt", device="cpu") as f:
                for wk in sorted(wanted_keys):
                    subset[wk] = f.get_tensor(wk)
            save_file(subset, tmp_path, metadata={"format": "pt"})
            del subset
        staged_paths.append(tmp_path)

    total_shards = len(staged_paths)
    merged_weight_map: dict[str, str] = {}
    total_size = 0
    for idx, tmp_path in enumerate(staged_paths, start=1):
        final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        final_path = os.path.join(output_dir, final_name)
        os.replace(tmp_path, final_path)
        keys, nbytes = _shard_tensor_bytes(final_path)
        total_size += nbytes
        for k in keys:
            merged_weight_map[k] = final_name

    index_obj = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(merged_weight_map.items())),
    }
    with open(out_index, "w", encoding="utf-8") as f:
        json.dump(index_obj, f, indent=2)
    print(
        f"Preserved {sum(len(v) for v in wanted_by_orig_shard.values())} frozen shard tensors across "
        f"{total_shards} output shards ({total_size / (1024**3):.2f} GiB total)."
    )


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

    origin_weight_map, origin_dtypes = _read_origin_index_and_dtypes(origin_hf_dir)
    fallback_dtype = _resolve_fallback_dtype(config)

    # Backfill frozen host-resident weights from origin_hf_dir. Sharded frozen tables (e.g. Qwen4's
    # 128 PLE shards) are preserved in their original sharded layout rather than concatenated to 41 GB.
    missing_from_dcp = sorted(target_keys - set(model_state.keys()))
    sharded_prefixes: dict[str, list[tuple[int, str, str]]] = {}
    if missing_from_dcp:
        by_shard: dict[str, list[str]] = {}
        single_file = os.path.isfile(os.path.join(origin_hf_dir, "model.safetensors"))
        for k in missing_from_dcp:
            if k in origin_weight_map:
                by_shard.setdefault(origin_weight_map[k], []).append(k)
            elif not origin_weight_map and single_file:
                by_shard.setdefault("model.safetensors", []).append(k)
            elif k.endswith(".weight") and origin_weight_map:
                pref = k[: -len(".weight")] + ".shard_"
                shard_re = re.compile(re.escape(pref) + r"(\d+)\.weight$")
                matches = []
                for wk, ws in origin_weight_map.items():
                    m = shard_re.fullmatch(wk)
                    if m:
                        matches.append((int(m.group(1)), wk, ws))
                if matches:
                    matches.sort()
                    indices = [idx for idx, _, _ in matches]
                    if indices != list(range(len(matches))):
                        raise ValueError(f"Non-contiguous origin shards for {k}: {indices[:10]}")
                    sharded_prefixes[k] = matches

        n_backfilled = 0
        for shard, keys in by_shard.items():
            with safe_open(os.path.join(origin_hf_dir, shard), framework="pt", device="cpu") as f:
                avail = set(f.keys())
                for k in keys:
                    if k in avail:
                        model_state[k] = f.get_tensor(k)
                        n_backfilled += 1
        if n_backfilled or sharded_prefixes:
            print(
                f"Backfilled {n_backfilled} frozen key(s) and staged {len(sharded_prefixes)} sharded frozen "
                f"table(s) from {origin_hf_dir}: {missing_from_dcp[:10]}"
            )

    missing, unexpected = hf_model.load_state_dict(model_state, strict=False, assign=True)
    hf_model.tie_weights()
    unresolved = [k for k in missing if k not in sharded_prefixes]
    print(f"Missing keys ({len(unresolved)}): {unresolved[:20]}\nUnexpected keys ({len(unexpected)}): {unexpected[:20]}")

    # Build final export state_dict with exact per-key original checkpoint dtypes (preserving intentionally-fp32
    # parameters like linear_attn.A_log / dt_bias while downcasting trainable fp32 master weights to bf16/fp16).
    save_state: dict[str, torch.Tensor] = {}
    converted_by_ptr: dict[tuple[int, torch.dtype], torch.Tensor] = {}
    remaining_meta: list[str] = []
    for name, tensor in hf_model.state_dict().items():
        if name in sharded_prefixes:
            continue
        if tensor.device.type == "meta":
            remaining_meta.append(name)
            continue
        target_dt = origin_dtypes.get(name)
        if target_dt is None and fallback_dtype is not None and tensor.is_floating_point():
            target_dt = fallback_dtype
        if target_dt is not None and tensor.dtype != target_dt:
            key = (tensor.data_ptr(), target_dt)
            if key not in converted_by_ptr:
                converted_by_ptr[key] = tensor.to(target_dt)
            tensor = converted_by_ptr[key]
        save_state[name] = tensor

    if remaining_meta:
        raise RuntimeError(f"Cannot export checkpoint; parameter(s)/buffer(s) still on meta device: {remaining_meta[:20]}")

    os.makedirs(output_dir, exist_ok=True)
    hf_model.save_pretrained(output_dir, state_dict=save_state, safe_serialization=True, max_shard_size="5GB")
    if sharded_prefixes:
        _append_preserved_sharded_weights(
            origin_hf_dir=origin_hf_dir,
            output_dir=output_dir,
            origin_weight_map=origin_weight_map,
            sharded_prefixes=sharded_prefixes,
        )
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
