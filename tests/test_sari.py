import pytest


@pytest.fixture(scope="module")
def sari():
    pytest.importorskip("sacrebleu")
    pytest.importorskip("sacremoses")
    from metrics.sari import sari

    return sari


def test_keep_and_delete_weight_repeated_ngrams_across_references(sari):
    # Four source copies of 'a' across two references, three expected, two kept.
    # The two deleted copies get no credit, while deleting 'b' gets full credit.
    scores = sari.SARIngram(["a", "a", "b"], ["a", "c"], [["a", "a", "c"], ["a", "c"]], 2)
    assert scores == pytest.approx((0.8, 0.5, 1.0))


def test_additions_are_scored_by_type(sari):
    scores = sari.SARIngram(["a", "b"], ["a", "c", "c", "d"], [["a", "c", "e"]], 1)
    assert scores == pytest.approx((1.0, 1.0, 0.5))


def test_empty_higher_order_ngrams_receive_full_credit(sari):
    assert sari.SARIngram([], [], [[], []], 2) == (1, 1, 1)
    assert sari.SARIsent("a", "a", ["a"]) == 1
