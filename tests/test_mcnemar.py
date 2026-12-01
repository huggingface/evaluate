import os

import pytest

import evaluate


@pytest.fixture(scope="module")
def mcnemar():
    return evaluate.load(os.path.join(os.path.dirname(__file__), "..", "comparisons", "mcnemar"))


def test_models_that_never_disagree(mcnemar):
    results = mcnemar.compute(references=[1, 0, 1], predictions1=[1, 0, 0], predictions2=[1, 0, 0])
    assert results == {"stat": 0.0, "p": 1.0}


def test_few_discordant_pairs_use_the_exact_test(mcnemar):
    # Model 1 is right on 3 examples model 2 gets wrong, and never the other way.
    # The exact two-sided binomial p is 2 * 0.5**3 = 0.25; the chi-square
    # approximation would give 0.083.
    references = [1, 1, 1, 0, 0]
    results = mcnemar.compute(references=references, predictions1=[1, 1, 1, 0, 0], predictions2=[0, 0, 0, 0, 0])
    assert results["stat"] == pytest.approx(3.0)
    assert results["p"] == pytest.approx(0.25)


def test_many_discordant_pairs_keep_the_chi_square_test(mcnemar):
    references = [1] * 40
    predictions1 = [1] * 30 + [0] * 10
    predictions2 = [0] * 30 + [1] * 10
    results = mcnemar.compute(references=references, predictions1=predictions1, predictions2=predictions2)
    assert results["stat"] == pytest.approx(10.0)
    assert results["p"] == pytest.approx(0.0015654022580025018)
