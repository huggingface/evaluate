from unittest.mock import patch

import pytest


@pytest.fixture
def metric_class():
    pytest.importorskip("bert_score")
    import torch

    from metrics.bertscore.bertscore import BERTScore

    # Keep the real BERTScorer's baseline loading and rescaling, without downloading a model.
    with patch("bert_score.scorer.get_model"), patch("bert_score.scorer.get_tokenizer"), patch(
        "bert_score.scorer.bert_cos_score_idf", return_value=torch.tensor([[0.75, 0.75, 0.75]])
    ):
        yield BERTScore


def score(metric, lang, baseline_path=None, rescale=True):
    return metric.compute(
        predictions=["a"],
        references=["b"],
        model_type="bert-base-multilingual-cased",
        num_layers=1,
        device="cpu",
        lang=lang,
        rescale_with_baseline=rescale,
        baseline_path=baseline_path,
    )


def test_same_model_different_baseline_languages(metric_class):
    metric = metric_class()
    english = score(metric, "en")
    french = score(metric, "fr")
    assert french == score(metric_class(), "fr")
    assert english["f1"] != french["f1"]


def test_switch_custom_baseline_files(metric_class, tmp_path):
    paths = [tmp_path / "first.csv", tmp_path / "second.csv"]
    for path, value in zip(paths, [0, 0.5]):
        path.write_text(f"layer,P,R,F\n0,0,0,0\n1,{value},{value},{value}\n")

    metric = metric_class()
    assert score(metric, "en", str(paths[0]))["f1"] == [0.75]
    assert score(metric, "en", str(paths[1]))["f1"] == [0.5]
    scorer = metric.cached_bertscorer
    assert score(metric, "en", str(paths[1]))["f1"] == [0.5]
    assert metric.cached_bertscorer is scorer


def test_language_change_without_rescaling_reuses_model(metric_class):
    metric = metric_class()
    score(metric, "en", rescale=False)
    scorer = metric.cached_bertscorer
    score(metric, "fr", rescale=False)
    assert metric.cached_bertscorer is scorer
