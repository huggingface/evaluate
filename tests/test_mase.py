import numpy as np
import pytest

from metrics.mase.mase import Mase


@pytest.mark.parametrize(
    "multioutput, expected", [("raw_values", [2, 0.5]), ("uniform_average", 1.25), ([1, 3], 0.875)]
)
def test_mase_scales_each_output_before_averaging(multioutput, expected):
    metric = Mase(config_name="multilist")
    result = metric.compute(
        training=[[0, 0], [1, 100], [2, 200]],
        references=[[0, 0], [0, 0]],
        predictions=[[1, 20], [3, 80]],
        multioutput=multioutput,
    )
    np.testing.assert_allclose(result["mase"], expected)


def test_mase_sample_weights_and_seasonal_baseline():
    result = Mase().compute(
        training=[0, 10, 2, 12], periodicity=2, references=[0, 0], predictions=[1, 5], sample_weight=[3, 1]
    )
    assert np.isscalar(result["mase"])
    assert result["mase"] == pytest.approx(1.0)


def test_mase_rejects_mismatched_training_outputs():
    with pytest.raises(ValueError, match="same number of outputs"):
        Mase(config_name="multilist").compute(training=[0, 1], references=[[0, 0]], predictions=[[1, 2]])
