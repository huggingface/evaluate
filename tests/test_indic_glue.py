from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from metrics.indic_glue import indic_glue


@pytest.mark.parametrize("size", [6, 11, 521])
def test_retrieval_uses_global_reference_indices(size):
    rng = np.random.default_rng(78)
    predictions = rng.normal(size=(size, 8))
    references = predictions.copy()
    references[::2] = references[::2][::-1]
    similarities = cdist(predictions - predictions.mean(axis=0), references - references.mean(axis=0), "cosine")
    nearest = similarities.argsort(axis=1)[:, :10]
    expected = (nearest == np.arange(size)[:, None]).any(axis=1).mean()

    with patch.object(indic_glue, "cdist", wraps=cdist) as distances:
        assert indic_glue.precision_at_10(predictions, references) == expected

    if size > 500:
        assert max(len(call.args[0]) for call in distances.call_args_list) < size
        assert all(len(call.args[1]) == size for call in distances.call_args_list)


def test_retrieval_ties_keep_the_full_sort_order():
    vectors = np.tile([[1.0, 0.0], [0.0, 1.0]], (300, 1))
    assert indic_glue.precision_at_10(vectors, vectors) == 20 / len(vectors)
