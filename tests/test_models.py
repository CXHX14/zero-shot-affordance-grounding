from types import SimpleNamespace

import pytest
import torch

from tokag.configuration import ExperimentConfig
from tokag.models import ModelValidationError, validate_loaded_models


class _FakeParameter:
    def __init__(self, dtype, device):
        self.dtype = dtype
        self.device = torch.device(device)


class _FakeModel:
    def __init__(self, dtype, device, attention_implementation=None):
        self._parameter = _FakeParameter(dtype, device)
        self.config = SimpleNamespace(
            _attn_implementation=attention_implementation,
            text_config=SimpleNamespace(
                _attn_implementation=attention_implementation
            ),
        )

    def parameters(self):
        return iter((self._parameter,))


def _formal_config(tmp_path):
    return ExperimentConfig(dataset_root=str(tmp_path))


def test_model_validation_accepts_cuda_bfloat16_qwen_and_cuda_clipseg(tmp_path):
    qwen = _FakeModel(torch.bfloat16, "cuda", attention_implementation="eager")
    clipseg = _FakeModel(torch.float32, "cuda")

    validate_loaded_models(qwen, clipseg, _formal_config(tmp_path))


@pytest.mark.parametrize(
    ("qwen_dtype", "qwen_device", "attention", "clipseg_device", "message"),
    [
        (torch.float32, "cuda", "eager", "cuda", "bfloat16"),
        (torch.bfloat16, "cpu", "eager", "cuda", "CUDA"),
        (torch.bfloat16, "cuda", "flash_attention_2", "cuda", "eager"),
        (torch.bfloat16, "cuda", "eager", "cpu", "CLIPSeg.*CUDA"),
    ],
)
def test_model_validation_rejects_silent_runtime_degradation(
    tmp_path, qwen_dtype, qwen_device, attention, clipseg_device, message
):
    qwen = _FakeModel(qwen_dtype, qwen_device, attention_implementation=attention)
    clipseg = _FakeModel(torch.float32, clipseg_device)

    with pytest.raises(ModelValidationError, match=message):
        validate_loaded_models(qwen, clipseg, _formal_config(tmp_path))
