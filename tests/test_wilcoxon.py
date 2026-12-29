from pathlib import Path

from scipy.stats import wilcoxon

import evaluate


def test_wilcoxon_preserves_small_paired_differences():
    comparison_dir = Path(__file__).resolve().parents[1] / "comparisons" / "wilcoxon"
    comparison = evaluate.load(str(comparison_dir))

    # The first three differences disappear if the inputs are stored as float32.
    predictions1 = [0.7, 0.8, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]
    predictions2 = [0.700000001, 0.800000002, 0.900000003] + [0.9] * 6

    result = comparison.compute(predictions1=predictions1, predictions2=predictions2)

    expected = wilcoxon(predictions1, predictions2)
    assert result == {"stat": expected.statistic, "p": expected.pvalue}
