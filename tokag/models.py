"""Single ownership point for Qwen3-VL and CLIPSeg model loading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .configuration import ExperimentConfig


class ModelValidationError(RuntimeError):
    """Raised when loaded models violate the formal runtime protocol."""


@dataclass(frozen=True)
class ModelBundle:
    qwen: Any
    processor: Any
    clipseg: Any
    clipseg_processor: Any
    device: torch.device


def _attention_implementation(model: Any) -> str | None:
    candidates = [
        getattr(model.config, "_attn_implementation", None),
        getattr(model.config, "attn_implementation", None),
    ]
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        candidates.extend(
            [
                getattr(text_config, "_attn_implementation", None),
                getattr(text_config, "attn_implementation", None),
            ]
        )
    return next((value for value in candidates if value is not None), None)


def validate_loaded_models(
    qwen: Any, clipseg: Any, config: ExperimentConfig
) -> None:
    """Assert device, dtype, and attention behavior after checkpoint loading."""

    config.validate()
    try:
        qwen_parameter = next(qwen.parameters())
        clipseg_parameter = next(clipseg.parameters())
    except StopIteration as exc:
        raise ModelValidationError("loaded model has no parameters") from exc
    if qwen_parameter.dtype != torch.bfloat16:
        raise ModelValidationError(
            f"Qwen must be bfloat16, found {qwen_parameter.dtype}"
        )
    if qwen_parameter.device.type != "cuda":
        raise ModelValidationError(
            f"Qwen must be on CUDA, found {qwen_parameter.device}"
        )
    implementation = _attention_implementation(qwen)
    if implementation != "eager":
        raise ModelValidationError(
            f"Qwen attention implementation must be eager, found {implementation}"
        )
    if clipseg_parameter.device.type != "cuda":
        raise ModelValidationError(
            f"CLIPSeg must be on CUDA, found {clipseg_parameter.device}"
        )


def load_models(config: ExperimentConfig) -> ModelBundle:
    """Load the formal Qwen3-VL and CLIPSeg checkpoints exactly once."""

    config.validate()
    if not torch.cuda.is_available():
        raise ModelValidationError("CUDA is required for formal TokAG inference")

    # Kept lazy so CPU-only tooling and tests do not import the heavyweight or
    # version-sensitive Transformers Qwen stack.
    from transformers import (
        AutoProcessor,
        CLIPSegForImageSegmentation,
        CLIPSegProcessor,
        Qwen3VLForConditionalGeneration,
    )
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation=config.attention_implementation,
        device_map="cuda",
    )
    processor = AutoProcessor.from_pretrained(config.model_name)
    device = torch.device("cuda")
    clipseg_processor = CLIPSegProcessor.from_pretrained(config.clipseg_checkpoint)
    clipseg = CLIPSegForImageSegmentation.from_pretrained(
        config.clipseg_checkpoint
    ).to(device)
    qwen.eval()
    clipseg.eval()
    validate_loaded_models(qwen, clipseg, config)
    return ModelBundle(
        qwen=qwen,
        processor=processor,
        clipseg=clipseg,
        clipseg_processor=clipseg_processor,
        device=device,
    )
