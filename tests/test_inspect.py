from pathlib import Path

import pytest

import evaluate


@pytest.mark.parametrize("path", ["metrics/squad", "metrics/squad/squad.py"])
def test_inspect_local_module_with_relative_import(path, tmp_path, capsys):
    destination = tmp_path / "editable"
    evaluate.inspect_evaluation_module(path, str(destination))

    assert {p.name for p in destination.iterdir()} == {"squad.py", "compute_score.py"}
    for script in destination.iterdir():
        assert script.read_bytes() == (Path("metrics/squad") / script.name).read_bytes()

    main_script = str(destination / "squad.py")
    assert f"evaluate.load({main_script!r})" in capsys.readouterr().out
    metric = evaluate.load(main_script)
    assert metric.compute(
        predictions=[{"id": "1", "prediction_text": "Paris"}],
        references=[{"id": "1", "answers": {"text": ["Paris"], "answer_start": [0]}}],
    ) == {"exact_match": 100.0, "f1": 100.0}


@pytest.mark.parametrize("path", ["inspect_demo", "community/inspect_demo"])
def test_inspect_hub_module_without_executing_script(path, tmp_path, monkeypatch):
    script = tmp_path / "inspect_demo.py"
    script.write_text('raise RuntimeError("Inspection must not run this script")\n', encoding="utf-8")

    def download_loading_script(self, revision):
        assert self.name == ("evaluate-metric/inspect_demo" if path == "inspect_demo" else path)
        assert revision == "custom"
        return str(script)

    monkeypatch.setattr(
        evaluate.loading.HubEvaluationModuleFactory, "download_loading_script", download_loading_script
    )
    destination = tmp_path / "editable"
    destination.mkdir()
    evaluate.inspect_evaluation_module(path, str(destination), revision="custom")

    assert (destination / script.name).read_bytes() == script.read_bytes()


def test_inspect_copies_imported_package(tmp_path):
    package = tmp_path / "helpers"
    package.mkdir()
    (package / "__init__.py").write_text("value = 42\n", encoding="utf-8")
    (package / "__pycache__").mkdir()
    script = tmp_path / "example.py"
    script.write_text(f"from .helpers import value  # From: {package}\n", encoding="utf-8")

    destination = tmp_path / "editable"
    evaluate.inspect_evaluation_module(str(script), str(destination))

    assert (destination / "helpers" / "__init__.py").read_bytes() == (package / "__init__.py").read_bytes()
    assert not (destination / "helpers" / "__pycache__").exists()


def test_inspect_preserves_existing_edits(tmp_path):
    helper = tmp_path / "compute_score.py"
    helper.write_text("# local edits", encoding="utf-8")

    with pytest.raises(FileExistsError):
        evaluate.inspect_evaluation_module("metrics/squad", str(tmp_path))

    assert helper.read_text(encoding="utf-8") == "# local edits"
    assert not (tmp_path / "squad.py").exists()
