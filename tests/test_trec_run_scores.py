from pathlib import Path

import pytest

import evaluate


@pytest.fixture
def metric(tmp_path):
    pytest.importorskip("trectools")
    path = Path(__file__).resolve().parents[1] / "metrics" / "trec_eval"
    return evaluate.load(str(path), cache_dir=str(tmp_path), keep_in_memory=True)


def score_two_documents(metric, negative_score, positive_score):
    run = {
        "query": [0, 0],
        "q0": ["Q0", "Q0"],
        "docid": ["z-negative", "a-positive"],
        "rank": [2, 1],
        "score": [negative_score, positive_score],
        "system": ["test", "test"],
    }
    qrel = {"query": [0, 0], "q0": ["0", "0"], "docid": ["z-negative", "a-positive"], "rel": [0, 1]}
    return metric.compute(predictions=[run], references=[qrel])


def test_trec_scores_ndcg_in_run_score_order(metric):
    result = score_two_documents(metric, 0.1, 0.9)
    assert result["NDCG@5"] == pytest.approx(1.0)
    assert result["recip_rank"] == pytest.approx(1.0)


def test_trec_distinguishes_close_scores_and_preserves_exact_ties(metric):
    near_tie = score_two_documents(metric, 0.5, 0.50000001)
    tie = score_two_documents(metric, 0.5, 0.5)
    assert near_tie["map"] == near_tie["recip_rank"] == pytest.approx(1.0)
    assert tie["map"] == tie["recip_rank"] == pytest.approx(0.5)
