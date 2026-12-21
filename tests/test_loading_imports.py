from evaluate.loading import get_imports


def test_get_imports_ignores_ordinary_trailing_comments(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import os  # needed for path handling\n"
        "from json import loads  # noqa: F401\n"
        "import .local_utils  # helper module\n"
        "import sys# comment right after the name\n",
        encoding="utf-8",
    )
    assert get_imports(str(script)) == [
        ("library", "os", "os", None),
        ("library", "json", "json", None),
        ("internal", "local_utils", "local_utils", None),
        ("library", "sys", "sys", None),
    ]


def test_get_imports_still_reads_from_comments(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "from .nmt_bleu import compute_bleu  # From: https://example.com/nmt_bleu.py\n",
        encoding="utf-8",
    )
    assert get_imports(str(script)) == [
        ("external", "nmt_bleu", "https://example.com/nmt_bleu.py", None),
    ]
