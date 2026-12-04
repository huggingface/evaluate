import os

import pytest

import evaluate


@pytest.fixture(scope="module")
def mcnemar():
    return evaluate.load(os.path.join(os.path.dirname(__file__), "..", "comparisons", "mcnemar"))


def test_models_that_never_disagree(mcnemar):
    results = mcnemar.compute(references=[1, 0, 1], predictions1=[1, 0, 0], predictions2=[1, 0, 0])
    assert results == {"stat": 0.0, "p": 1.0}


def test_models_that_never_disagree_with_the_exact_test(mcnemar):
    results = mcnemar.compute(references=[1, 0, 1], predictions1=[1, 0, 0], predictions2=[1, 0, 0], exact=True)
    assert results == {"stat": 0.0, "p": 1.0}


def test_default_keeps_the_chi_square_test(mcnemar):
    # The module's own example: one disagreement, chi-square p as before.
    results = mcnemar.compute(references=[1, 0, 1], predictions1=[1, 1, 1], predictions2=[1, 0, 1])
    assert results == {"stat": 1.0, "p": pytest.approx(0.31731050786291115)}
    assert type(results["p"]) is float


def test_exact_test_on_request(mcnemar):
    # Model 1 is right on 3 examples model 2 gets wrong, and never the other way.
    # The exact two-sided binomial p is 2 * 0.5**3 = 0.25; the chi-square
    # approximation gives 0.083.
    references = [1, 1, 1, 0, 0]
    predictions1 = [1, 1, 1, 0, 0]
    predictions2 = [0, 0, 0, 0, 0]
    exact = mcnemar.compute(references=references, predictions1=predictions1, predictions2=predictions2, exact=True)
    assert exact == {"stat": 0.0, "p": pytest.approx(0.25)}
    chi_square = mcnemar.compute(references=references, predictions1=predictions1, predictions2=predictions2)
    assert chi_square["stat"] == pytest.approx(3.0)
    assert chi_square["p"] == pytest.approx(0.08326451666355042)


def test_exact_test_has_no_jump_with_more_disagreements(mcnemar):
    # The exact p moves smoothly as disagreements are added (8/16 then 8/17),
    # matching statsmodels' mcnemar(exact=True).
    def run(b, c):
        references = [1] * (5 + b + c)
        predictions1 = [1] * 5 + [1] * b + [0] * c
        predictions2 = [1] * 5 + [0] * b + [1] * c
        return mcnemar.compute(references=references, predictions1=predictions1, predictions2=predictions2, exact=True)

    assert run(8, 16) == {"stat": 8.0, "p": pytest.approx(0.15158963203430176)}
    assert run(8, 17) == {"stat": 8.0, "p": pytest.approx(0.10775214433670044)}
