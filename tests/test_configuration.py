import json
from pathlib import Path

import pytest

from tokag.configuration import (
    ExperimentConfig,
    config_fingerprint,
    load_config,
)


def test_formal_config_round_trip_preserves_fixed_protocol_settings(tmp_path):
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "AGD20K"),
        output_dir=str(tmp_path / "results"),
    )

    restored = ExperimentConfig.from_dict(config.to_dict())

    assert restored == config
    assert restored.model_name == "Qwen/Qwen3-VL-2B-Instruct"
    assert restored.dtype == "bfloat16"
    assert restored.attention_implementation == "eager"
    assert restored.input_resolution == (1000, 1000)
    assert restored.dataset_split == "unseen"
    assert restored.clipseg_checkpoint == "CIDAS/clipseg-rd64-refined"
    assert restored.clipseg_threshold == pytest.approx(0.15)
    restored.validate()


def test_config_fingerprint_changes_with_protocol_relevant_inputs(tmp_path):
    config = ExperimentConfig(dataset_root=str(tmp_path / "AGD20K"))
    altered = ExperimentConfig.from_dict(
        {**config.to_dict(), "prompt_template": config.prompt_template + " "}
    )

    original_hash = config_fingerprint(config, git_commit="abc123")

    assert len(original_hash) == 64
    assert original_hash == config_fingerprint(config, git_commit="abc123")
    assert original_hash != config_fingerprint(altered, git_commit="abc123")
    assert original_hash != config_fingerprint(config, git_commit="def456")


def test_config_fingerprint_ignores_output_location_but_not_dataset(tmp_path):
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "AGD20K"),
        output_dir=str(tmp_path / "run_a"),
    )
    different_output = ExperimentConfig.from_dict(
        {**config.to_dict(), "output_dir": str(tmp_path / "run_b")}
    )
    different_dataset = ExperimentConfig.from_dict(
        {**config.to_dict(), "dataset_root": str(tmp_path / "other_AGD20K")}
    )

    fingerprint = config_fingerprint(config, git_commit="abc123")

    assert fingerprint == config_fingerprint(different_output, git_commit="abc123")
    assert fingerprint != config_fingerprint(different_dataset, git_commit="abc123")


def test_config_fingerprint_ignores_evaluation_only_method_list(tmp_path):
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "dataset"), dataset_split="hico-iif"
    )
    two_methods = ExperimentConfig.from_dict(
        {
            **config.to_dict(),
            "evaluation_methods": ["spatial_top1", "adjacent2"],
        }
    )

    assert config_fingerprint(config, "abc123") == config_fingerprint(
        two_methods, "abc123"
    )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model_name": "Qwen/Qwen3-VL-32B-Instruct"}, "2B"),
        ({"dtype": "float32"}, "bfloat16"),
        ({"attention_implementation": "flash_attention_2"}, "eager"),
        ({"input_resolution": [448, 448]}, "1000"),
        ({"dataset_split": "seen"}, "unseen"),
    ],
)
def test_formal_config_rejects_silent_protocol_degradation(tmp_path, override, message):
    config = ExperimentConfig.from_dict(
        {
            **ExperimentConfig(dataset_root=str(tmp_path)).to_dict(),
            **override,
        }
    )

    with pytest.raises(ValueError, match=message):
        config.validate()


def test_diagnostic_config_allows_explicit_nonformal_settings(tmp_path):
    config = ExperimentConfig.from_dict(
        {
            **ExperimentConfig(dataset_root=str(tmp_path)).to_dict(),
            "input_resolution": [448, 448],
            "diagnostic": True,
        }
    )

    config.validate()


def test_load_config_applies_path_overrides_and_validates(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset_root": "/placeholder/AGD20K",
                "output_dir": "/placeholder/results",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(
        config_path,
        overrides={
            "dataset_root": str(tmp_path / "AGD20K"),
            "output_dir": str(tmp_path / "results"),
        },
    )

    assert config.dataset_root == str(tmp_path / "AGD20K")
    assert config.output_dir == str(tmp_path / "results")


def test_checked_in_formal_config_is_valid_json_and_formal():
    config = load_config(Path("configs/tokag_qwen3vl2b_unseen.json"))

    config.validate()
    assert config.diagnostic is False
def test_checked_in_hico_config_is_valid_and_keeps_frozen_protocol():
    config = load_config(Path("configs/tokag_qwen3vl2b_hico_iif.json"))

    config.validate()
    assert config.dataset_split == "hico-iif"
    assert config.prompt_template == ExperimentConfig(dataset_root="unused").prompt_template
    assert config.clipseg_threshold == pytest.approx(0.15)
    assert config.postprocess_power == pytest.approx(0.75)
    assert config.gaussian_blur_ratio == pytest.approx(0.05)
    assert config.evaluation_methods == ("spatial_top1", "adjacent2")
    assert config.excluded_sample_ids == (
        "hold/knife/knife_002741.jpg",
        "stick/knife/knife_002094.jpg",
    )
    assert config.diagnostic is False
