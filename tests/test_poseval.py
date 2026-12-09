from pathlib import Path

import pytest

import evaluate


POSEVAL_PATH = Path(__file__).resolve().parents[1] / "metrics" / "poseval"


def test_poseval_rejects_labels_shifted_across_sentences():
    metric = evaluate.load(str(POSEVAL_PATH))
    with pytest.raises(ValueError, match="Sentence 1 has mismatched label counts: 1 predicted and 2 reference"):
        metric.compute(predictions=[["DET"], ["NOUN", "VERB"]], references=[["DET", "NOUN"], ["VERB"]])


def test_poseval_scores_tokens_across_aligned_sentences():
    metric = evaluate.load(str(POSEVAL_PATH))
    report = metric.compute(
        predictions=[["DET", "NOUN"], [], ["NOUN"]],
        references=[["DET", "NOUN"], [], ["VERB"]],
        zero_division=0,
    )
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["NOUN"]["precision"] == 0.5
