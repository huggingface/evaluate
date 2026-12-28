from pathlib import Path

import pytest

import evaluate


@pytest.mark.parametrize("multi_reference", [False, True])
def test_rouge_lsum_sentence_boundaries(monkeypatch, multi_reference):
    pytest.importorskip("rouge_score")
    nltk = pytest.importorskip("nltk")
    rouge = evaluate.load(str(Path(__file__).resolve().parents[1] / "metrics" / "rouge"))
    reference = "Fish swim. Birds fly."
    inputs = {
        "predictions": ["Birds fly. Fish swim."],
        "references": [[reference, "Other text."]] if multi_reference else [reference],
        "rouge_types": ["rougeL", "rougeLsum"],
        "use_aggregator": False,
    }
    # Exercise sentence splitting without downloading Punkt data in CI.
    monkeypatch.setattr(nltk, "sent_tokenize", nltk.tokenize.PunktSentenceTokenizer().tokenize)
    assert rouge.compute(**inputs) == {"rougeL": [0.5], "rougeLsum": [0.5]}
    assert rouge.compute(**inputs, split_summaries=True) == {"rougeL": [0.5], "rougeLsum": [1.0]}
