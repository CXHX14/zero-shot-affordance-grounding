"""Serializable experiment configuration with formal-protocol safeguards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


FORMAL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
FORMAL_CLIPSEG = "CIDAS/clipseg-rd64-refined"
FORMAL_PROMPT = (
    "When people perform {action} with {object_name}, which part of the "
    "{object_name} is used for '{action}'? answer in one sentence."
)
SUPPORTED_EVALUATION_METHODS = (
    "average_tokens",
    "first_token",
    "top5_tokens",
    "spatial_top1",
    "adjacent2",
    "adjacent3",
    "pats",
)
FORMAL_HICO_METHODS = ("spatial_top1", "adjacent2")


@dataclass(frozen=True)
class ExperimentConfig:
    """All inputs that define a TokAG inference/evaluation run."""

    dataset_root: str
    output_dir: str = "results/main"
    model_name: str = FORMAL_MODEL
    dtype: str = "bfloat16"
    attention_implementation: str = "eager"
    batch_size: int = 1
    input_resolution: tuple[int, int] = (1000, 1000)
    dataset_split: str = "unseen"
    evaluation_methods: tuple[str, ...] = SUPPORTED_EVALUATION_METHODS
    excluded_sample_ids: tuple[str, ...] = ()
    clipseg_checkpoint: str = FORMAL_CLIPSEG
    clipseg_threshold: float = 0.15
    system_prompt: str = "You are a helpful language and vision assistant."
    prompt_template: str = FORMAL_PROMPT
    max_new_tokens: int = 1024
    do_sample: bool = False
    use_cache: bool = True
    refinement_mode: str = "clipseg_probability_official"
    postprocess_power: float = 0.75
    gaussian_blur_ratio: float = 0.05
    diagnostic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "input_resolution", tuple(int(value) for value in self.input_resolution)
        )
        object.__setattr__(self, "evaluation_methods", tuple(self.evaluation_methods))
        object.__setattr__(self, "excluded_sample_ids", tuple(self.excluded_sample_ids))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["input_resolution"] = list(self.input_resolution)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentConfig":
        return cls(**dict(payload))

    def validate(self) -> None:
        if len(self.input_resolution) != 2 or any(
            value <= 0 for value in self.input_resolution
        ):
            raise ValueError("input_resolution must contain positive width and height")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 < self.clipseg_threshold < 1:
            raise ValueError("clipseg_threshold must be between 0 and 1")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.postprocess_power <= 0 or self.gaussian_blur_ratio < 0:
            raise ValueError("post-processing parameters are invalid")
        if not self.dataset_root:
            raise ValueError("dataset_root must not be empty")
        if not self.evaluation_methods:
            raise ValueError("evaluation_methods must not be empty")
        if len(set(self.evaluation_methods)) != len(self.evaluation_methods):
            raise ValueError("evaluation_methods must not contain duplicates")
        if len(set(self.excluded_sample_ids)) != len(self.excluded_sample_ids):
            raise ValueError("excluded_sample_ids must not contain duplicates")
        if any(Path(sample_id).is_absolute() or "\\" in sample_id for sample_id in self.excluded_sample_ids):
            raise ValueError("excluded_sample_ids must be relative POSIX sample IDs")
        unknown_methods = set(self.evaluation_methods) - set(SUPPORTED_EVALUATION_METHODS)
        if unknown_methods:
            raise ValueError(
                f"unsupported evaluation methods: {', '.join(sorted(unknown_methods))}"
            )
        if self.diagnostic:
            return

        formal_requirements = (
            (self.model_name == FORMAL_MODEL, "formal model must be Qwen3-VL-2B"),
            (self.dtype == "bfloat16", "formal dtype must be bfloat16"),
            (
                self.attention_implementation == "eager",
                "formal attention implementation must be eager",
            ),
            (self.batch_size == 1, "formal batch size must be 1"),
            (
                self.input_resolution == (1000, 1000),
                "formal input resolution must be 1000 x 1000",
            ),
            (
                self.dataset_split in {"unseen", "hico-iif"},
                "formal dataset split must be unseen or hico-iif",
            ),
            (
                self.clipseg_checkpoint == FORMAL_CLIPSEG,
                f"formal CLIPSeg checkpoint must be {FORMAL_CLIPSEG}",
            ),
            (
                self.clipseg_threshold == 0.15,
                "formal CLIPSeg threshold must be 0.15",
            ),
            (self.do_sample is False, "formal generation must use do_sample=false"),
            (self.use_cache is True, "formal generation must use_cache=true"),
        )
        for is_valid, message in formal_requirements:
            if not is_valid:
                raise ValueError(message)
        if (
            self.dataset_split == "hico-iif"
            and self.evaluation_methods != FORMAL_HICO_METHODS
        ):
            raise ValueError("formal HICO-IIF evaluation must contain only Top-1 and LTPA")


def config_fingerprint(config: ExperimentConfig, git_commit: str) -> str:
    """Hash the complete effective configuration and source revision."""

    inference_config = config.to_dict()
    # Storage location does not affect generated tokens, attention, masks, or
    # post-processing, so the same validated cache may be evaluated elsewhere.
    inference_config.pop("output_dir")
    inference_config.pop("evaluation_methods")
    payload = {"config": inference_config, "git_commit": git_commit}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(
    path: str | Path, overrides: Mapping[str, Any] | None = None
) -> ExperimentConfig:
    """Load, override, and validate an experiment JSON file."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("experiment config must contain a JSON object")
    if overrides:
        payload.update({key: value for key, value in overrides.items() if value is not None})
    config = ExperimentConfig.from_dict(payload)
    config.validate()
    return config
