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


class _FakeDataset:
    def __init__(self, name):
        self.name = name

    def map(self, fn):
        return _FakeDataset(f"{self.name}-mapped")


def test_run_twice_with_preprocessor_keeps_task_data():
    suite = EvaluationSuite(name="dummy")
    task = SubTask(
        task_type="text-classification",
        data="dummy_data",
        data_preprocessor=lambda example: example,
    )
    suite.suite = [task]
    fake_evaluator = _FakeEvaluator()

    with patch(
        "evaluate.evaluation_suite.load_dataset", side_effect=lambda path, **kwargs: _FakeDataset(path)
    ) as load_dataset_mock:
        with patch("evaluate.evaluation_suite.evaluator", return_value=fake_evaluator):
            suite.run("my_model")
            suite.run("my_model")

    assert task.data == "dummy_data"
    assert [call.args[0] for call in load_dataset_mock.call_args_list] == ["dummy_data", "dummy_data"]
    assert [type(call["data"]).__name__ for call in fake_evaluator.calls] == ["_FakeDataset", "_FakeDataset"]
