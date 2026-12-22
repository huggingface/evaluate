import pytest
import evaluate


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("f1", 2 / 3), ("precision", 1.0), ("recall", 0.5)],
)
def test_single_selected_label_is_converted_from_one_element_array(metric, expected):
    loaded = evaluate.load(f"metrics/{metric}", keep_in_memory=True)
    result = loaded.compute(predictions=[0, 1, 1], references=[0, 0, 1], average=None, labels=[1])
    assert result[metric] == pytest.approx(expected)
