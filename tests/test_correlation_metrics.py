from pathlib import Path

import pytest
from scipy.stats import pearsonr, spearmanr

import evaluate


@pytest.mark.parametrize(
    "metric_name, scipy_metric, pvalue_key",
    [("pearsonr", pearsonr, "p-value"), ("spearmanr", spearmanr, "spearmanr_pvalue")],
)
@pytest.mark.parametrize("batched", [False, True])
def test_correlation_preserves_double_precision(metric_name, scipy_metric, pvalue_key, batched, tmp_path):
    metric_path = Path(__file__).resolve().parents[1] / "metrics" / metric_name
    metric = evaluate.load(str(metric_path), cache_dir=str(tmp_path), keep_in_memory=True)

    # These differences are representable in float64 but disappear in float32.
    predictions = [0.500000001, 0.500000004, 0.500000002, 0.500000003]
    references = [1_000_000_001.0, 1_000_000_002.0, 1_000_000_003.0, 1_000_000_004.0]
    coefficient, pvalue = scipy_metric(references, predictions)

    if batched:
        metric.add_batch(predictions=predictions[:2], references=references[:2])
        metric.add_batch(predictions=predictions[2:], references=references[2:])
        result = metric.compute(return_pvalue=True)
    else:
        result = metric.compute(predictions=predictions, references=references, return_pvalue=True)

    assert result[metric_name] == pytest.approx(coefficient)
    assert result[pvalue_key] == pytest.approx(pvalue)
