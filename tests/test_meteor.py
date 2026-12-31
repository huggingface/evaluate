# Copyright 2026 The HuggingFace Evaluate Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from packaging import version


MODULE_PATH = Path(__file__).parents[1] / "metrics" / "meteor" / "meteor.py"
spec = importlib.util.spec_from_file_location("evaluate_meteor_metric", MODULE_PATH)
meteor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meteor)


@pytest.mark.parametrize("nltk_version", ["3.6.3", "3.6.4"])
def test_legacy_multi_reference_uses_matching_raw_reference_group(nltk_version):
    predictions = ["red apple", "blue sky"]
    references = [
        ["green apple", "red apple"],
        ["blue sky", "clear sky"],
    ]
    calls = []

    def fake_score(refs, pred, alpha, beta, gamma):
        calls.append((refs, pred, alpha, beta, gamma))
        return 1.0

    with (
        patch.object(meteor, "NLTK_VERSION", version.Version(nltk_version)),
        patch.object(meteor.meteor_score, "meteor_score", side_effect=fake_score),
        patch.object(meteor.meteor_score, "single_meteor_score") as single_score,
    ):
        result = meteor.Meteor._compute(None, predictions, references, alpha=0.8, beta=2, gamma=0.4)

    assert result == {"meteor": 1.0}
    assert calls == [
        (references[0], predictions[0], 0.8, 2, 0.4),
        (references[1], predictions[1], 0.8, 2, 0.4),
    ]
    single_score.assert_not_called()


@pytest.mark.parametrize("nltk_version", ["3.6.3", "3.6.4"])
def test_legacy_single_reference_passes_raw_strings(nltk_version):
    predictions = ["red apple", "blue sky"]
    references = ["green apple", "clear sky"]
    calls = []

    def fake_score(ref, pred, alpha, beta, gamma):
        calls.append((ref, pred, alpha, beta, gamma))
        return 1.0

    with (
        patch.object(meteor, "NLTK_VERSION", version.Version(nltk_version)),
        patch.object(meteor.meteor_score, "meteor_score") as multi_score,
        patch.object(meteor.meteor_score, "single_meteor_score", side_effect=fake_score),
    ):
        result = meteor.Meteor._compute(None, predictions, references, alpha=0.8, beta=2, gamma=0.4)

    assert result == {"meteor": 1.0}
    assert calls == [
        (references[0], predictions[0], 0.8, 2, 0.4),
        (references[1], predictions[1], 0.8, 2, 0.4),
    ]
    multi_score.assert_not_called()
