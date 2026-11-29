from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluate.evaluator import base
from evaluate.evaluator.text_classification import TextClassificationEvaluator


class TorchModel:
    pass


class TensorFlowModel:
    pass


@pytest.mark.parametrize("supplied_pipeline", [True, False])
def test_prepare_pipeline_without_transformers_tensorflow_class(monkeypatch, supplied_pipeline):
    monkeypatch.setattr(base, "TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(base, "transformers", SimpleNamespace(PreTrainedModel=TorchModel), raising=False)
    initialized = SimpleNamespace(task="text-classification")
    build_pipeline = Mock(return_value=initialized)
    monkeypatch.setattr(base, "pipeline", build_pipeline, raising=False)
    evaluator = TextClassificationEvaluator()

    model_or_pipeline = initialized if supplied_pipeline else None
    assert evaluator.prepare_pipeline(model_or_pipeline, device=-1) is initialized
    if supplied_pipeline:
        build_pipeline.assert_not_called()
    else:
        build_pipeline.assert_called_once_with("text-classification", device=-1)


def test_prepare_pipeline_dispatches_legacy_tensorflow_model(monkeypatch):
    monkeypatch.setattr(base, "TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(
        base,
        "transformers",
        SimpleNamespace(PreTrainedModel=TorchModel, TFPreTrainedModel=TensorFlowModel),
        raising=False,
    )
    initialized = SimpleNamespace(task="text-classification")
    build_pipeline = Mock(return_value=initialized)
    monkeypatch.setattr(base, "pipeline", build_pipeline, raising=False)
    evaluator = TextClassificationEvaluator()
    model = TensorFlowModel()

    assert evaluator.prepare_pipeline(model, device=-1) is initialized
    build_pipeline.assert_called_once_with(
        "text-classification", model=model, tokenizer=None, feature_extractor=None, device=-1
    )
