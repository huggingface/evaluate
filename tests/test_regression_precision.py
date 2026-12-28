import numpy as np
import pytest

from metrics.mae.mae import Mae
from metrics.mse.mse import Mse


@pytest.mark.parametrize("metric_cls, key, expected", [(Mae, "mae", 2.0), (Mse, "mse", 5.0)])
def test_regression_preserves_small_errors_on_large_values(metric_cls, key, expected):
    # At this scale, converting to float32 rounds both references to the prediction.
    result = metric_cls().compute(
        predictions=[100_000_000.0, 100_000_000.0],
        references=[100_000_001.0, 100_000_003.0],
    )
    assert result[key] == expected


@pytest.mark.parametrize("metric_cls, key, expected", [(Mae, "mae", [2.0, 1.0]), (Mse, "mse", [5.0, 2.0])])
def test_multilist_preserves_small_errors_across_batches(metric_cls, key, expected):
    metric = metric_cls(config_name="multilist")
    metric.add_batch(predictions=[[100_000_001.0, 0.0]], references=[[100_000_000.0, 2.0]])
    metric.add_batch(predictions=[[100_000_003.0, 1.0]], references=[[100_000_000.0, 1.0]])
    result = metric.compute(multioutput="raw_values")
    np.testing.assert_allclose(result[key], expected)
