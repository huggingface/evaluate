from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_percentage_error

import evaluate


METRIC_PATH = str(Path(__file__).resolve().parents[1] / "metrics" / "mape")


@pytest.mark.parametrize("batched", [False, True])
def test_mape_preserves_small_relative_errors(batched):
    predictions = [100_000_000.0, 100_000_000.0]
    references = [100_000_001.0, 100_000_003.0]
    metric = evaluate.load(METRIC_PATH)
    expected = mean_absolute_percentage_error(references, predictions)
    if batched:
        for prediction, reference in zip(predictions, references):
            metric.add(prediction=prediction, reference=reference)
        result = metric.compute()
    else:
        result = metric.compute(predictions=predictions, references=references)
    assert result["mape"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_mape_accepts_finite_values_above_float32_range():
    predictions = [2e40, -9e39]
    references = [1e40, -1e40]
    expected = mean_absolute_percentage_error(references, predictions)
    metric = evaluate.load(METRIC_PATH)
    result = metric.compute(predictions=predictions, references=references)
    assert result["mape"] == pytest.approx(expected)


def test_mape_multilist_preserves_precision_with_sample_weights():
    predictions = [[100_000_000.0, 2.0], [100_000_000.0, -9.0]]
    references = [[100_000_001.0, 1.0], [100_000_003.0, -10.0]]
    sample_weight = [1.0, 3.0]
    expected = mean_absolute_percentage_error(
        references, predictions, sample_weight=sample_weight, multioutput="raw_values"
    )
    metric = evaluate.load(METRIC_PATH, "multilist")
    result = metric.compute(
        predictions=predictions, references=references, sample_weight=sample_weight, multioutput="raw_values"
    )
    np.testing.assert_allclose(result["mape"], expected, rtol=1e-12, atol=0)


def test_mape_retains_zero_reference_behavior():
    predictions = [1.0, -2.0, 5.0]
    references = [0.0, -2.0, 4.0]
    metric = evaluate.load(METRIC_PATH)
    expected = mean_absolute_percentage_error(references, predictions)
    assert metric.compute(predictions=predictions, references=references)["mape"] == pytest.approx(expected)
