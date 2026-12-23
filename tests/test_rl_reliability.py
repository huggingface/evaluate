from unittest.mock import patch

import pytest


@pytest.mark.parametrize("kwargs, expected", [({}, 0.05), ({"alpha": 0.25}, 0.25)])
def test_online_cvar_alpha(kwargs, expected):
    pytest.importorskip("rl_reliability_metrics")
    from metrics.rl_reliability.rl_reliability import RLReliability, eval_metrics

    metric = RLReliability(config_name="online")
    with patch.object(eval_metrics.Evaluator, "compute_metrics", autospec=True) as compute:
        metric._compute(timesteps=[[1, 2, 3]], rewards=[[3, 1, 2]], **kwargs)

    evaluator = compute.call_args[0][0]
    alphas = {m.name: m.alpha for m in evaluator.metrics if "CVaR" in m.name}
    assert len(alphas) == 8
    assert all(alpha == expected for alpha in alphas.values()), alphas
