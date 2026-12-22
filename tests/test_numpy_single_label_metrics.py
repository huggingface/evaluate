import pytest
import evaluate
from pathlib import Path


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("f1", 2 / 3), ("precision", 0.5), ("recall", 1.0)],
)
def test_single_selected_label_is_converted_from_one_element_array(metric, expected):
    loaded = evaluate.load(str(Path(__file__).parents[1] / "metrics" / metric), keep_in_memory=True)
    result = loaded.compute(predictions=[0, 1, 1], references=[0, 0, 1], average=None, labels=[1])
    assert result[metric] == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["f1", "precision", "recall"])
def test_binary_scalar_output_remains_supported(metric):
    loaded = evaluate.load(str(Path(__file__).parents[1] / "metrics" / metric), keep_in_memory=True)
    result = loaded.compute(predictions=[0, 1, 1], references=[0, 0, 1])
    assert isinstance(result[metric], float)
