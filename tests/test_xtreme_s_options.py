from pathlib import Path

import pytest

import evaluate


METRIC_PATH = Path(__file__).resolve().parents[1] / "metrics" / "xtreme_s"


def test_covost2_reuses_scoring_options(tmp_path):
    pytest.importorskip("sacrebleu")
    metric = evaluate.load(str(METRIC_PATH), "covost2", cache_dir=str(tmp_path), keep_in_memory=True)
    bleu_kwargs = {"lowercase": True, "use_effective_order": True}
    values = {"predictions": ["hello world"], "references": ["HELLO WORLD"], "bleu_kwargs": bleu_kwargs}

    first_score = metric.compute(**values)
    assert metric.compute(**values) == first_score
    assert first_score["bleu"] == pytest.approx(100)
    assert bleu_kwargs == {"lowercase": True, "use_effective_order": True}


def test_mls_reuses_batched_scoring_options(tmp_path):
    pytest.importorskip("jiwer")
    metric = evaluate.load(str(METRIC_PATH), "mls", cache_dir=str(tmp_path), keep_in_memory=True)
    wer_kwargs = {"concatenate_texts": True}

    values = {"predictions": ["it is sunny"], "references": ["it is sunny here"], "wer_kwargs": wer_kwargs}
    first_score = metric.compute(**values)
    assert metric.compute(**values) == first_score
    assert first_score["wer"] == pytest.approx(0.25)
    assert wer_kwargs == {"concatenate_texts": True}
