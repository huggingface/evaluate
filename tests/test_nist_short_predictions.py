from pathlib import Path

import pytest

import evaluate


@pytest.fixture
def nist(tmp_path):
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("misc/perluniprops")
    except LookupError:
        pytest.skip("NLTK perluniprops data is required")
    path = Path(__file__).resolve().parents[1] / "metrics" / "nist_mt"
    return evaluate.load(str(path), cache_dir=str(tmp_path), keep_in_memory=True)


def test_nist_short_predictions_use_available_ngram_orders(nist):
    values = {"predictions": ["sunny here"], "references": [["it is sunny here", "it is quite sunny here"]]}

    expected = nist.compute(**values, n=2)
    assert expected["nist_mt"] > 0
    assert nist.compute(**values) == expected


def test_nist_empty_predictions_have_zero_score(nist):
    assert nist.compute(predictions=["", "  "], references=["sunny here", "it is raining"]) == {"nist_mt": 0.0}
