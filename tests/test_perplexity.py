import os
from unittest.mock import patch

import pytest
import torch
from transformers import BatchEncoding

from evaluate import load


class _DummyTokenizer:
    pad_token = "<pad>"
    bos_token = "<bos>"
    bos_token_id = 1

    def __call__(self, texts, **kwargs):
        return BatchEncoding(
            {
                "input_ids": torch.tensor([[2, 3]] * len(texts)),
                "attention_mask": torch.tensor([[1, 1]] * len(texts)),
            }
        )


def _run_perplexity(module_path, input_key, model):
    module = load(module_path)
    with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model), patch(
        "transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()
    ):
        return module.compute(**{input_key: ["hello world"], "model_id": "dummy-model", "device": "cpu"})


@pytest.mark.parametrize(
    "module_path,input_key",
    [
        (os.path.join("metrics", "perplexity"), "predictions"),
        (os.path.join("measurements", "perplexity"), "data"),
    ],
)
@pytest.mark.parametrize("quantized_attr", ["is_loaded_in_4bit", "is_loaded_in_8bit", "hf_device_map"])
def test_perplexity_skips_to_for_quantized_or_device_mapped_models(module_path, input_key, quantized_attr):
    class QuantizedModel:
        def __init__(self):
            self.device = torch.device("cpu")
            if quantized_attr == "hf_device_map":
                self.hf_device_map = {"": 0}
            else:
                setattr(self, quantized_attr, True)

        def to(self, *args, **kwargs):
            raise ValueError(".to is not supported for 4-bit or 8-bit bitsandbytes models.")

        def __call__(self, input_ids, attention_mask=None):
            logits = torch.zeros((*input_ids.shape, 5), dtype=torch.float32)
            return type("Output", (), {"logits": logits})()

    result = _run_perplexity(module_path, input_key, QuantizedModel())
    assert "perplexities" in result and len(result["perplexities"]) == 1
    assert "mean_perplexity" in result


@pytest.mark.parametrize(
    "module_path,input_key",
    [
        (os.path.join("metrics", "perplexity"), "predictions"),
        (os.path.join("measurements", "perplexity"), "data"),
    ],
)
def test_perplexity_moves_non_quantized_model_to_device(module_path, input_key):
    to_calls = []

    class StandardModel:
        device = torch.device("cpu")

        def to(self, device):
            to_calls.append(device)
            return self

        def __call__(self, input_ids, attention_mask=None):
            logits = torch.zeros((*input_ids.shape, 5), dtype=torch.float32)
            return type("Output", (), {"logits": logits})()

    result = _run_perplexity(module_path, input_key, StandardModel())
    assert to_calls == ["cpu"]
    assert len(result["perplexities"]) == 1
