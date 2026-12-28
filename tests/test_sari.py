import os

import pytest

from evaluate import load


def test_sari_rejects_missing_references():
    metric = load(os.path.join("metrics", "sari"))
    sentences = ["A red bus.", "A blue car."]

    with pytest.raises(ValueError, match="at least one reference"):
        metric.compute(sources=sentences, predictions=sentences, references=[[sentences[0]], []])


def test_sari_accepts_single_reference():
    metric = load(os.path.join("metrics", "sari"))
    sentences = ["A red bus."]

    result = metric.compute(sources=sentences, predictions=sentences, references=[sentences])

    assert result["sari"] == 100.0
