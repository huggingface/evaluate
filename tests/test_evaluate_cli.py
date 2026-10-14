import os
import sys
from unittest.mock import patch

import pytest


pytest.importorskip("cookiecutter")

from evaluate.commands import evaluate_cli  # noqa: E402


def fake_cookiecutter(template, directory, no_input, extra_context, output_dir, overwrite_if_exists):
    module_dir = os.path.join(output_dir, extra_context["module_name"].lower().replace(" ", "_"))
    os.makedirs(module_dir)
    with open(os.path.join(module_dir, "app.py"), "w") as f:
        f.write("# app\n")


def test_create_uploads_template(tmp_path, capsys):
    argv = ["evaluate-cli", "create", "My Metric", "--organization", "testorg", "--output_dir", str(tmp_path)]
    with patch.object(sys, "argv", argv), patch.object(evaluate_cli, "create_repo") as create_repo, patch.object(
        evaluate_cli, "cookiecutter", side_effect=fake_cookiecutter
    ), patch.object(evaluate_cli, "HfApi") as hf_api:
        evaluate_cli.main()

    create_repo.assert_called_once_with("testorg/my_metric", repo_type="space", space_sdk="gradio", private=False)
    hf_api.return_value.upload_folder.assert_called_once_with(
        repo_id="testorg/my_metric",
        repo_type="space",
        folder_path=tmp_path / "my_metric",
        commit_message="add module default template",
    )
    assert os.listdir(tmp_path / "my_metric") == ["app.py"]
    out = capsys.readouterr().out
    assert "git push" not in out
    assert f'folder_path="{(tmp_path / "my_metric").as_posix()}"' in out
