from pathlib import Path

import pytest

import evaluate


METRIC_PATH = str(Path(__file__).resolve().parents[1] / "metrics" / "matthews_correlation")


@pytest.mark.parametrize("average", [None, "macro"])
@pytest.mark.parametrize(
    "predictions, references",
    [
        ([[0, 1], [1, 0]], [[0], [1]]),
        ([[0], [1]], [[0, 1], [1, 0]]),
    ],
)
def test_multilabel_matthews_rejects_mismatched_label_counts(predictions, references, average):
    metric = evaluate.load(METRIC_PATH, config_name="multilabel")
    with pytest.raises(ValueError, match="same shape"):
        metric.compute(predictions=predictions, references=references, average=average)


def test_multilabel_matthews_matching_shapes():
    metric = evaluate.load(METRIC_PATH, config_name="multilabel")
    references = [[0, 1], [1, 0]]
    assert metric.compute(predictions=references, references=references)["matthews_correlation"] == [1.0, 1.0]
    assert metric.compute(predictions=references, references=references, average="macro")["matthews_correlation"] == 1.0
