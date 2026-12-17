import base64
import inspect
import io
import logging
from urllib.parse import unquote, urlparse

from PIL import Image

from miles.utils.mask_utils import MultiTurnLossMaskGenerator
from miles.utils.processing_utils import extract_multimodal_train_inputs, load_processor, load_tokenizer

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)


TOKENIZER = None
PROCESSOR = None
MASK_GENERATOR = None
SAMPLE_PRINTED = False


def _has_media_parts(messages: list[dict]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image", "image_url", "video", "video_url"):
                return True
    return False


def _open_image(source: str | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if source.startswith("data:image/"):
        _, b64 = source.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    path = unquote(urlparse(source).path) if source.startswith("file://") else source
    with Image.open(path) as img:
        return img.convert("RGB")


def _prepare_messages_and_images(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    norm: list[dict] = []
    images: list[Image.Image] = []
    for msg in messages:
        item = dict(msg)
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[dict] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    images.append(_open_image(str(url)))
                    parts.append({"type": "image"})
                elif ptype == "image":
                    src = part.get("image") or part.get("url") or part.get("path")
                    if src is not None:
                        images.append(_open_image(src))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            item["content"] = parts
        norm.append(item)
    return norm, images


def _thinking_kwargs(
    enable_thinking: bool | None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> dict:
    kw: dict = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    if preserve_thinking is not None:
        kw["preserve_thinking"] = preserve_thinking
    return kw


def _qwen4_chat_encoder_cls(tokenizer):
    """Return `(Qwen4ChatEncoder, IGNORE_INDEX)` when `tokenizer` is Qwen4Tokenizer, else `(None, None)`."""
    if not hasattr(tokenizer, "tokenize_segment"):
        return None, None
    tok_mod = inspect.getmodule(type(tokenizer))
    enc_cls = getattr(tok_mod, "Qwen4ChatEncoder", None) if tok_mod is not None else None
    if enc_cls is None:
        return None, None
    enc_mod = inspect.getmodule(enc_cls)
    ignore_idx = getattr(enc_mod, "IGNORE_INDEX", -100) if enc_mod is not None else -100
    return enc_cls, ignore_idx


def _expand_mask_for_images(
    unexpanded_ids: list[int],
    unexpanded_mask: list[int],
    *,
    image_token_id: int,
    image_grid_thw,
    merge_size: int,
) -> list[int]:
    """Expand per-token loss mask in lockstep with `Qwen4VLProcessor` `<|image_pad|>` expansion."""
    counts = [int(row.prod().item()) // (merge_size * merge_size) for row in image_grid_thw]
    expanded: list[int] = []
    img_idx = 0
    for tid, m in zip(unexpanded_ids, unexpanded_mask, strict=True):
        if tid == image_token_id:
            if img_idx >= len(counts):
                raise ValueError(
                    f"more <|image_pad|> tokens than image_grid_thw entries ({len(counts)}) during SFT mask expansion"
                )
            expanded.extend([m] * counts[img_idx])
            img_idx += 1
        else:
            expanded.append(m)
    if img_idx != len(counts):
        raise ValueError(f"expanded {img_idx} <|image_pad|> tokens but image_grid_thw has {len(counts)} image(s)")
    return expanded


def _tokenize_qwen4_segment_native(
    norm_msgs: list[dict],
    images: list[Image.Image],
    *,
    tools: list[dict] | None,
    processor,
    tokenizer,
    kw: dict,
    enc_cls,
    ignore_idx: int,
) -> tuple[list[int], list[int], dict | None]:
    """Tokenize via Qwen4's segment encoder + anti-injection `input_ids` processor path with exact per-turn labels."""
    assistant_step_masks = [int(m.get("step_loss_mask", 1)) for m in norm_msgs if m.get("role") == "assistant"]
    encoder = enc_cls(tokenizer)
    segs = encoder.encode(norm_msgs, tools=tools or None, add_generation_prompt=False, **kw)

    asst_idx = -1
    for seg in segs:
        if seg.tag == "asst/role" and seg.text.startswith("<|im_start|>"):
            asst_idx += 1
        if 0 <= asst_idx < len(assistant_step_masks) and seg.trainable and assistant_step_masks[asst_idx] == 0:
            seg.trainable = False

    unexpanded_ids, labels = encoder.to_tokens_and_labels(segs)
    unexpanded_mask = [0 if lbl == ignore_idx else 1 for lbl in labels]

    if images:
        assert processor is not None, "multimodal SFT sample requires a loaded processor"
        proc_out = processor(input_ids=unexpanded_ids, images=images, return_tensors="pt")
        token_ids = proc_out["input_ids"][0].tolist()
        mm_train_inputs = extract_multimodal_train_inputs(proc_out)
        merge_size = int(getattr(processor.image_processor, "merge_size", 2))
        loss_mask = _expand_mask_for_images(
            unexpanded_ids,
            unexpanded_mask,
            image_token_id=int(processor.image_token_id),
            image_grid_thw=proc_out["image_grid_thw"],
            merge_size=merge_size,
        )
        assert len(loss_mask) == len(token_ids), (
            f"expanded SFT loss_mask length ({len(loss_mask)}) != token_ids length ({len(token_ids)})"
        )
    else:
        token_ids = unexpanded_ids
        loss_mask = unexpanded_mask
        mm_train_inputs = None

    return token_ids, loss_mask, mm_train_inputs


def _encode_messages_generic(
    msgs: list[dict],
    imgs: list[Image.Image],
    *,
    tools: list[dict] | None,
    processor,
    tokenizer,
    add_generation_prompt: bool,
    kw: dict,
) -> tuple[list[int], dict | None]:
    template_fn = processor.apply_chat_template if processor is not None else tokenizer.apply_chat_template
    rendered = template_fn(
        msgs,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **kw,
    )
    if imgs:
        assert processor is not None, "multimodal SFT sample requires a loaded processor"
        proc_out = processor(text=[rendered], images=imgs, add_special_tokens=False, return_tensors="pt")
        return proc_out["input_ids"][0].tolist(), extract_multimodal_train_inputs(proc_out)
    return tokenizer.encode(rendered, add_special_tokens=False), None


def _count_msg_images(msg: dict) -> int:
    content = msg.get("content")
    if not isinstance(content, list):
        return 0
    return sum(1 for p in content if isinstance(p, dict) and p.get("type") in ("image", "image_url"))


def _tokenize_multimodal_or_templated(
    messages: list[dict],
    *,
    tools: list[dict] | None,
    processor,
    tokenizer,
    enable_thinking: bool | None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> tuple[list[int], list[int], dict | None]:
    norm_msgs, images = _prepare_messages_and_images(messages)
    kw = _thinking_kwargs(enable_thinking, reasoning_effort, preserve_thinking)

    enc_cls, ignore_idx = _qwen4_chat_encoder_cls(tokenizer)
    if enc_cls is not None:
        return _tokenize_qwen4_segment_native(
            norm_msgs,
            images,
            tools=tools,
            processor=processor,
            tokenizer=tokenizer,
            kw=kw,
            enc_cls=enc_cls,
            ignore_idx=ignore_idx,
        )

    # Generic structural prefix-boundary path for non-Qwen4 VLMs: derives each assistant turn span
    # from cumulative message prefixes instead of scanning for `<|im_start|>`/`<|im_end|>` substrings.
    token_ids, mm_train_inputs = _encode_messages_generic(
        norm_msgs,
        images,
        tools=tools,
        processor=processor,
        tokenizer=tokenizer,
        add_generation_prompt=False,
        kw=kw,
    )
    loss_mask = [0] * len(token_ids)
    imgs_so_far = 0
    for idx, msg in enumerate(norm_msgs):
        n_msg_imgs = _count_msg_images(msg)
        if msg.get("role") == "assistant" and int(msg.get("step_loss_mask", 1)) != 0:
            pre_ids, _ = _encode_messages_generic(
                norm_msgs[:idx],
                images[:imgs_so_far],
                tools=tools,
                processor=processor,
                tokenizer=tokenizer,
                add_generation_prompt=True,
                kw=kw,
            )
            post_ids, _ = _encode_messages_generic(
                norm_msgs[: idx + 1],
                images[: imgs_so_far + n_msg_imgs],
                tools=tools,
                processor=processor,
                tokenizer=tokenizer,
                add_generation_prompt=False,
                kw=kw,
            )
            start, end = len(pre_ids), len(post_ids)
            if not (0 <= start < end <= len(token_ids)):
                raise ValueError(
                    f"failed to align assistant turn {idx}: span=[{start}, {end}) for total len={len(token_ids)}"
                )
            for j in range(start, end):
                loss_mask[j] = 1
        imgs_so_far += n_msg_imgs

    return token_ids, loss_mask, mm_train_inputs


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """Build SFT training samples (text-only or multimodal multi-turn) from the dataset buffer.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_buffer: the data buffer to store the generated samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        list[Sample]: a list of samples generated by the rollout
    """
    assert not evaluation
    assert args.rollout_global_dataset

    global TOKENIZER, PROCESSOR, MASK_GENERATOR, SAMPLE_PRINTED
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(
            args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
        )

    if PROCESSOR is None:
        PROCESSOR = load_processor(args.hf_checkpoint, trust_remote_code=True)
        if PROCESSOR is not None and args.chat_template_path:
            PROCESSOR.chat_template = TOKENIZER.chat_template

    if MASK_GENERATOR is None:
        MASK_GENERATOR = MultiTurnLossMaskGenerator(TOKENIZER, tokenizer_type=args.loss_mask_type)

    samples = data_buffer.get_samples(args.rollout_batch_size)

    for i, sample in enumerate(samples):
        (sample,) = sample
        messages = sample.prompt
        metadata = sample.metadata or {}
        tools = metadata.get("tools", None)
        enable_thinking = metadata.get("enable_thinking", None)
        reasoning_effort = metadata.get("reasoning_effort", None)
        preserve_thinking = metadata.get("preserve_thinking", None)

        if (
            _has_media_parts(messages)
            or enable_thinking is not None
            or reasoning_effort is not None
            or preserve_thinking is not None
        ):
            token_ids, loss_mask, mm_train_inputs = _tokenize_multimodal_or_templated(
                messages,
                tools=tools,
                processor=PROCESSOR,
                tokenizer=TOKENIZER,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
            sample.multimodal_train_inputs = mm_train_inputs
        else:
            token_ids, loss_mask = MASK_GENERATOR.get_loss_mask(messages, tools=tools)

        response_length = MASK_GENERATOR.get_response_lengths([loss_mask])[0]
        if response_length == 0:
            # Nothing in this sample is trained (e.g. every turn has step_loss_mask=0). Keep its last
            # token as a zero-weight response so the sample stays well-formed; `loss_mask[-0:]` would
            # keep the whole mask and fail the loss-mask length check.
            response_length = 1

        sample.tokens = token_ids
        sample.response_length = response_length
        sample.reward = 0
        sample.loss_mask = loss_mask[len(loss_mask) - response_length :]

        if i == 0 and not SAMPLE_PRINTED:
            n_supervised = sum(sample.loss_mask)
            logger.info(
                "sft_rollout::generate_rollout example data: tokens=%d response_length=%d supervised=%d has_mm=%s",
                len(token_ids),
                response_length,
                n_supervised,
                sample.multimodal_train_inputs is not None,
            )
            SAMPLE_PRINTED = True

    return samples
