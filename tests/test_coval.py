import os

import pytest

from evaluate import load


@pytest.mark.parametrize("min_span, expected_f1", [(False, 0.5), (True, 1.0)])
def test_coval_min_span(min_span, expected_f1):
    metric = load(os.path.join("metrics", "coval"))
    references = [
        [
            "doc 0 0 Alice NNP (TOP(S(NP(NP*) - - - - * (1",
            "doc 0 1 from IN (PP* - - - - * -",
            "doc 0 2 Rome NNP (NP*))) - - - - * 1)",
            "doc 0 3 waved VBD (VP*))) - - - - * -",
        ],
        ["doc 0 0 She PRP (TOP(S(NP*) - - - - * (1)", "doc 0 1 left VBD (VP*))) - - - - * -"],
    ]
    # Both link "She" to Alice, but only the reference includes "from Rome" in the mention.
    predictions = [sentence.copy() for sentence in references]
    predictions[0][0] = "doc 0 0 Alice NNP (TOP(S(NP(NP*) - - - - * (1)"
    predictions[0][2] = "doc 0 2 Rome NNP (NP*))) - - - - * -"

    result = metric.compute(predictions=predictions, references=references, min_span=min_span)

    assert result["mentions/f1"] == expected_f1


def test_coval_min_span_requires_gold_parse():
    metric = load(os.path.join("metrics", "coval"))
    predictions = [["doc 0 0 Alice NNP (TOP(NP*)) - - - - * (1)"]]
    references = [["doc 0 0 Alice NNP - - - - - * (1)"]]

    with pytest.raises(NotImplementedError, match="gold parse annotation"):
        metric.compute(predictions=predictions, references=references, min_span=True)
