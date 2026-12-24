from pathlib import Path

import pytest

import evaluate


@pytest.mark.parametrize("offset", [0, 1_000_000])
def test_r_squared_preserves_small_residuals(offset):
    path = Path(__file__).resolve().parents[1] / "metrics" / "r_squared"
    metric = evaluate.load(str(path), keep_in_memory=True)
    score = metric.compute(
        predictions=[offset, offset + 0.01, offset + 0.01],
        references=[offset, offset + 0.01, offset + 0.02],
    )
    assert score == pytest.approx(0.5)
