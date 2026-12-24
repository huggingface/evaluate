import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import evaluate


result_dict = {"metric": 1.0, "model_name": "x"}

SAVE_EXTRA_KEYS = ["_timestamp", "_git_commit_hash", "_evaluate_version", "_python_version", "_interpreter_path"]


class TestSave(TestCase):
    def setUp(self):
        self.save_path = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.save_path)

    def test_save_to_folder(self):
        file_path = evaluate.save(self.save_path, **result_dict)
        with open(file_path, "r") as f:
            loaded_result_dict = json.load(f)
        for key in SAVE_EXTRA_KEYS:
            _ = loaded_result_dict.pop(key)
        self.assertDictEqual(result_dict, loaded_result_dict)

    def test_save_to_folder_nested(self):
        file_path = evaluate.save(self.save_path / "sub_dir1/sub_dir2", **result_dict)
        with open(file_path, "r") as f:
            loaded_result_dict = json.load(f)
        for key in SAVE_EXTRA_KEYS:
            _ = loaded_result_dict.pop(key)
        self.assertDictEqual(result_dict, loaded_result_dict)

    def test_save_to_file(self):
        _ = evaluate.save(self.save_path / "test.json", **result_dict)
        with open(self.save_path / "test.json", "r") as f:
            loaded_result_dict = json.load(f)
        for key in SAVE_EXTRA_KEYS:
            _ = loaded_result_dict.pop(key)
        self.assertDictEqual(result_dict, loaded_result_dict)

    def test_same_second_saves_preserve_all_results(self):
        with patch("evaluate.saving.datetime") as clock:
            clock.now.return_value = datetime(2025, 1, 2, 3, 4, 5)
            paths = [evaluate.save(self.save_path, score=i) for i in range(3)]
        self.assertEqual(paths[0].name, "result-2025_01_02-03_04_05.json")
        self.assertEqual([json.loads(path.read_text())["score"] for path in paths], [0, 1, 2])

    def test_explicit_filename_still_overwrites(self):
        path = self.save_path / "latest.json"
        evaluate.save(path, score=1)
        self.assertEqual(evaluate.save(path, score=2), path)
        self.assertEqual(json.loads(path.read_text())["score"], 2)

    def test_failed_generated_save_leaves_no_partial_result(self):
        previous = evaluate.save(self.save_path, score=1)
        with self.assertRaises(TypeError):
            evaluate.save(self.save_path, score=object())
        self.assertEqual(list(self.save_path.iterdir()), [previous])
        self.assertEqual(json.loads(previous.read_text())["score"], 1)
