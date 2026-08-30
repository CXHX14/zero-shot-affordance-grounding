"""Qwen generation and all-layer/all-head output-token attention extraction."""

from __future__ import annotations

import base64
from io import BytesIO
import gc
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import torch

from .cache import AttentionRecord
from .configuration import ExperimentConfig, FORMAL_PROMPT
from .dataset import Sample
from .heatmaps import score_tokens
from .models import ModelBundle


class AttentionExtractionError(RuntimeError):
    """Raised when Qwen attention cannot be mapped to the image grid safely."""


class TokagOutOfMemoryError(RuntimeError):
    """CUDA OOM with evidence needed for protocol-preserving diagnosis."""


def format_user_prompt(
    action: str, object_name: str, template: str = FORMAL_PROMPT
) -> str:
    return template.format(
        action=action,
        object_name=object_name.replace("_", " "),
    )


def find_visual_token_range(
    token_ids: Sequence[int], vision_start_id: int, vision_end_id: int
) -> tuple[int, int]:
    """Return the half-open visual content range, excluding both markers."""

    starts = [index for index, token_id in enumerate(token_ids) if token_id == vision_start_id]
    ends = [index for index, token_id in enumerate(token_ids) if token_id == vision_end_id]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise AttentionExtractionError(
            "expected exactly one ordered pair of vision markers"
        )
    return starts[0] + 1, ends[0]


def aggregate_output_token_attention(
    attentions: Sequence[torch.Tensor],
    token_ids: Sequence[int],
    input_length: int,
    vision_start_id: int,
    vision_end_id: int,
    image_grid_thw: Sequence[int],
    spatial_merge_size: int = 2,
) -> np.ndarray:
    """Sum output-token→visual-token attention over every layer and head."""

    if not attentions or any(layer is None for layer in attentions):
        raise AttentionExtractionError("model returned no attention tensors")
    ids = [int(token_id) for token_id in token_ids]
    if input_length < 0 or input_length >= len(ids):
        raise AttentionExtractionError("no generated output tokens after input_length")
    if spatial_merge_size <= 0:
        raise AttentionExtractionError("spatial_merge_size must be positive")
    grid = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1)
    if grid.size != 3:
        raise AttentionExtractionError("image_grid_thw must contain exactly t, h, w")
    grid_t, grid_h, grid_w = (int(value) for value in grid)
    if grid_t != 1:
        raise AttentionExtractionError(
            f"expected a single-image temporal grid, found grid_t={grid_t}"
        )
    if grid_h % spatial_merge_size or grid_w % spatial_merge_size:
        raise AttentionExtractionError(
            "vision grid is not divisible by spatial_merge_size"
        )
    llm_grid_h = grid_h // spatial_merge_size
    llm_grid_w = grid_w // spatial_merge_size

    visual_start, visual_end = find_visual_token_range(
        ids, vision_start_id, vision_end_id
    )
    visual_count = visual_end - visual_start
    expected_count = grid_t * llm_grid_h * llm_grid_w
    if visual_count != expected_count:
        raise AttentionExtractionError(
            f"visual token count {visual_count} does not match grid count {expected_count}"
        )

    output_count = len(ids) - input_length
    first_layer = attentions[0]
    if first_layer.ndim != 4:
        raise AttentionExtractionError("attention tensor must be [B, heads, Q, K]")
    accumulator = torch.zeros(
        (output_count, visual_count),
        dtype=torch.float32,
        device=first_layer.device,
    )
    for layer_index, layer in enumerate(attentions):
        if layer.ndim != 4 or layer.shape[0] != 1:
            raise AttentionExtractionError(
                f"layer {layer_index} attention shape must be [1, heads, Q, K]"
            )
        if layer.shape[2] < len(ids) or layer.shape[3] < visual_end:
            raise AttentionExtractionError(
                f"layer {layer_index} attention tensor is shorter than token indices"
            )
        token_to_visual = layer[
            0, :, input_length : len(ids), visual_start:visual_end
        ]
        accumulator += token_to_visual.float().sum(dim=0)

    maps = accumulator.reshape(output_count, llm_grid_h, llm_grid_w)
    result = maps.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise AttentionExtractionError("aggregated attention maps are invalid")
    return result


def _encode_resized_image(image_path: Any, resolution: tuple[int, int]) -> str:
    with Image.open(image_path) as source:
        resized = source.convert("RGB").resize(resolution)
        buffer = BytesIO()
        resized.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _clipseg_object_maps(
    image: Image.Image,
    object_name: str,
    target_size: tuple[int, int],
    bundle: ModelBundle,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    inputs = bundle.clipseg_processor(
        text=[object_name],
        images=[image],
        padding="max_length",
        return_tensors="pt",
    ).to(bundle.device)
    with torch.no_grad():
        outputs = bundle.clipseg(**inputs)
    probability = torch.sigmoid(outputs.logits)[0].detach().float().cpu().numpy()
    target_h, target_w = target_size
    probability = cv2.resize(
        probability, (target_w, target_h), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)
    if not np.isfinite(probability).all():
        raise AttentionExtractionError("CLIPSeg probability map is not finite")
    object_mask = (probability > threshold).astype(np.float32)
    return probability, object_mask


def infer_attention_record(
    sample: Sample,
    bundle: ModelBundle,
    config: ExperimentConfig,
    fingerprint: str,
) -> AttentionRecord:
    """Run one official TokAG Qwen inference and return a validated CPU record."""

    config.validate()
    device = bundle.device
    generated_ids = None
    outputs = None
    inputs = None
    try:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        object_prompt = sample.object_name.replace("_", " ")
        user_prompt = format_user_prompt(
            sample.action, sample.object_name, config.prompt_template
        )
        image_base64 = _encode_resized_image(
            sample.image_path, config.input_resolution
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": config.system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"data:image/jpeg;base64,{image_base64}"},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        inputs = bundle.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            generated_ids = bundle.qwen.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.do_sample,
                use_cache=config.use_cache,
            )
        input_length = int(inputs.input_ids.shape[1])
        if int(generated_ids.shape[1]) <= input_length:
            raise AttentionExtractionError("Qwen generated no output tokens")
        generated_sentence = bundle.processor.batch_decode(
            generated_ids[:, input_length:], skip_special_tokens=True
        )[0].strip()

        with torch.no_grad():
            outputs = bundle.qwen(
                input_ids=generated_ids,
                pixel_values=inputs.pixel_values,
                image_grid_thw=inputs.image_grid_thw,
                attention_mask=torch.ones_like(generated_ids),
                output_attentions=True,
                return_dict=True,
            )
        if outputs.attentions is None:
            raise AttentionExtractionError(
                "Qwen returned no attentions; eager attention is required"
            )
        ids = generated_ids[0].tolist()
        tokenizer = bundle.processor.tokenizer
        vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        grid_thw = inputs.image_grid_thw[0].detach().cpu().tolist()
        spatial_merge_size = int(
            getattr(bundle.qwen.config.vision_config, "spatial_merge_size", 2)
        )
        token_maps = aggregate_output_token_attention(
            attentions=outputs.attentions,
            token_ids=ids,
            input_length=input_length,
            vision_start_id=vision_start_id,
            vision_end_id=vision_end_id,
            image_grid_thw=grid_thw,
            spatial_merge_size=spatial_merge_size,
        )
        llm_grid = token_maps.shape[1:]
        with Image.open(sample.image_path) as source:
            original_image = source.convert("RGB")
            original_size = original_image.size
        object_probability, object_mask = _clipseg_object_maps(
            original_image,
            object_prompt,
            llm_grid,
            bundle,
            config.clipseg_threshold,
        )
        token_scores = score_tokens(token_maps, object_mask)
        output_ids = np.asarray(ids[input_length:], dtype=np.int64)
        token_texts = tuple(tokenizer.decode([int(token_id)]) for token_id in output_ids)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak_vram = int(torch.cuda.max_memory_allocated(device))
        record = AttentionRecord(
            sample_id=sample.sample_id,
            fingerprint=fingerprint,
            token_maps=token_maps,
            object_probability=object_probability,
            object_mask=object_mask,
            token_ids=output_ids,
            token_texts=token_texts,
            token_scores=token_scores,
            generated_sentence=generated_sentence,
            metadata={
                "action": sample.action,
                "object": sample.object_name,
                "filename": sample.filename,
                "prompt": user_prompt,
                "input_length": input_length,
                "total_length": len(ids),
                "image_grid_thw": [int(value) for value in grid_thw],
                "llm_grid_hw": [int(value) for value in llm_grid],
                "spatial_merge_size": spatial_merge_size,
                "original_size_wh": [int(value) for value in original_size],
                "inference_seconds": float(elapsed),
                "peak_vram_bytes": peak_vram,
                "empty_object_mask": bool(np.count_nonzero(object_mask) == 0),
            },
        )
        record.validate()
        return record
    except torch.cuda.OutOfMemoryError as exc:
        evidence = {
            "sample_id": sample.sample_id,
            "model": config.model_name,
            "dtype": config.dtype,
            "attention": config.attention_implementation,
            "resolution": config.input_resolution,
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
        raise TokagOutOfMemoryError(f"TokAG CUDA OOM evidence: {evidence}") from exc
    finally:
        outputs = None
        generated_ids = None
        inputs = None
        gc.collect()
        torch.cuda.empty_cache()
