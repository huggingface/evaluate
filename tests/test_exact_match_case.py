import pytest

import evaluate


@pytest.mark.parametrize(
    "prediction,reference,expected",
    [
        ("İA", "İB", 0.0),
        ("İA", "i\u0307a", 1.0),
        ("İA", "İA", 1.0),
        ("ABC", "abc", 1.0),
    ],
)
def test_exact_match_lowercase_independent_of_batch(prediction, reference, expected):
    metric = evaluate.load("./metrics/exact_match")

    def score(predictions, references):
        return metric.compute(predictions=predictions, references=references, ignore_case=True)["exact_match"]

    assert score([prediction], [reference]) == expected
    # The extra pair never matches, even when it widens only one input array.
    assert score([prediction, "long"], [reference, "x"]) == expected / 2
    assert score([prediction, "x"], [reference, "long"]) == expected / 2
