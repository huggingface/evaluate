from pathlib import Path

import pytest

import evaluate


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize(("probabilities", "best"), [((0.5, 0.5), 50.0), ((0.25, 0.75), 100.0)])
def test_best_threshold_reproduces_its_squad_v2_score(tmp_path, probabilities, best, order):
    definitions = [
        ("answerable", "Paris", {"text": ["Paris"], "answer_start": [0]}),
        ("unanswerable", "Lyon", {"text": [], "answer_start": []}),
    ]
    predictions = [
        {"id": definitions[i][0], "prediction_text": definitions[i][1], "no_answer_probability": probabilities[i]}
        for i in order
    ]
    references = [{"id": qid, "answers": answers} for qid, _, answers in definitions]
    metric_path = Path(__file__).resolve().parents[1] / "metrics" / "squad_v2"
    metric = evaluate.load(str(metric_path), cache_dir=str(tmp_path), keep_in_memory=True)

    result = metric.compute(predictions=predictions, references=references)

    for score in ("exact", "f1"):
        replay = metric.compute(
            predictions=predictions,
            references=references,
            no_answer_threshold=result[f"best_{score}_thresh"],
        )
        assert result[f"best_{score}"] == replay[score] == best


def test_best_threshold_can_abstain_at_zero_no_answer_probability(tmp_path):
    predictions = [{"id": "unanswerable", "prediction_text": "Lyon", "no_answer_probability": 0.0}]
    references = [{"id": "unanswerable", "answers": {"text": [], "answer_start": []}}]
    metric_path = Path(__file__).resolve().parents[1] / "metrics" / "squad_v2"
    metric = evaluate.load(str(metric_path), cache_dir=str(tmp_path), keep_in_memory=True)

    result = metric.compute(predictions=predictions, references=references)

    for score in ("exact", "f1"):
        replay = metric.compute(
            predictions=predictions,
            references=references,
            no_answer_threshold=result[f"best_{score}_thresh"],
        )
        assert result[f"best_{score}"] == replay[score] == 100.0
