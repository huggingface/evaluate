from unittest.mock import patch

from evaluate.evaluation_suite import EvaluationSuite, SubTask


class _FakeEvaluator:
    def __init__(self):
        self.calls = []

    def compute(self, **kwargs):
        self.calls.append(kwargs)
        return {"accuracy": 0.5}


def test_run_with_default_args_for_task():
    suite = EvaluationSuite(name="dummy")
    suite.suite = [SubTask(task_type="text-classification", data="dummy_data")]
    fake_evaluator = _FakeEvaluator()

    with patch("evaluate.evaluation_suite.evaluator", return_value=fake_evaluator):
        results = suite.run("my_model")

    assert results == [{"accuracy": 0.5, "task_name": "dummy_data", "data_preprocessor": None}]
    assert fake_evaluator.calls == [
        {
            "model_or_pipeline": "my_model",
            "data": "dummy_data",
            "subset": None,
            "split": None,
        }
    ]
