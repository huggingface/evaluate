import os
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from evaluate.utils.file_utils import (
    OfflineModeIsEnabled,
    cached_path,
    ftp_get,
    ftp_head,
    hash_url_to_filename,
    http_get,
    http_head,
)


FILE_CONTENT = """\
    Text data.
    Second line of data."""


def _response(status, body=b"", headers=None):
    response = requests.Response()
    response.status_code = status
    response.raw = BytesIO(body)
    response.headers.update(headers or {})
    return response


@pytest.mark.parametrize("status", [403, 416, 503])
def test_cached_path_rejects_failed_get(tmp_path, status):
    failed_get = _response(status, b"error page")
    with patch("evaluate.utils.file_utils._request_with_retry", side_effect=[_response(200), failed_get]):
        with pytest.raises(requests.HTTPError) as error:
            cached_path("https://example.org/metric.py", cache_dir=tmp_path)

    assert error.value.response is failed_get
    assert failed_get.raw.closed
    assert not [path for path in tmp_path.iterdir() if path.suffix != ".lock"]


def test_cached_path_failed_refresh_preserves_cache(tmp_path):
    url = "https://example.org/metric.py"
    responses = [_response(200), _response(200, b"metric"), _response(200), _response(503, b"error page")]
    with patch("evaluate.utils.file_utils._request_with_retry", side_effect=responses):
        cached_path(url, cache_dir=tmp_path)
        with pytest.raises(requests.HTTPError):
            cached_path(url, cache_dir=tmp_path, force_download=True)

    assert Path(cached_path(url, cache_dir=tmp_path, local_files_only=True)).read_bytes() == b"metric"


@pytest.mark.parametrize("status, headers", [(503, {}), (416, {}), (416, {"Content-Range": "bytes */3"})])
def test_cached_path_failed_resume_preserves_partial_file(tmp_path, status, headers):
    url = "https://example.org/metric.py"
    partial = tmp_path / (hash_url_to_filename(url) + ".incomplete")
    partial.write_bytes(b"metric")
    responses = [_response(200), _response(status, b"error page", headers)]
    with patch("evaluate.utils.file_utils._request_with_retry", side_effect=responses):
        with pytest.raises(requests.HTTPError):
            cached_path(url, cache_dir=tmp_path, resume_download=True)

    assert partial.read_bytes() == b"metric"
    assert not (tmp_path / hash_url_to_filename(url)).exists()


@pytest.mark.parametrize(
    "status, content_range, body, expected",
    [(206, "bytes 6-8/9", b".py", b"metric.py"), (416, "bytes */6", b"", b"metric")],
)
def test_cached_path_successful_resume(tmp_path, status, content_range, body, expected):
    url = "https://example.org/metric.py"
    partial = tmp_path / (hash_url_to_filename(url) + ".incomplete")
    partial.write_bytes(b"metric")
    responses = [_response(200), _response(status, body, {"Content-Range": content_range})]
    with patch("evaluate.utils.file_utils._request_with_retry", side_effect=responses):
        path = cached_path(url, cache_dir=tmp_path, resume_download=True)

    assert Path(path).read_bytes() == expected
    assert not partial.exists()


def test_cached_path_local(text_file):
    # absolute path
    text_file = str(Path(text_file).resolve())
    assert cached_path(text_file) == text_file
    # relative path
    text_file = str(Path(__file__).resolve().relative_to(Path(os.getcwd())))
    assert cached_path(text_file) == text_file


def test_cached_path_missing_local(tmp_path):
    # absolute path
    missing_file = str(tmp_path.resolve() / "__missing_file__.txt")
    with pytest.raises(FileNotFoundError):
        cached_path(missing_file)
    # relative path
    missing_file = "./__missing_file__.txt"
    with pytest.raises(FileNotFoundError):
        cached_path(missing_file)


@patch("evaluate.config.HF_EVALUATE_OFFLINE", True)
def test_cached_path_offline():
    with pytest.raises(OfflineModeIsEnabled):
        cached_path("https://huggingface.co")


@patch("evaluate.config.HF_EVALUATE_OFFLINE", True)
def test_http_offline(tmp_path_factory):
    filename = tmp_path_factory.mktemp("data") / "file.html"
    with pytest.raises(OfflineModeIsEnabled):
        http_get("https://huggingface.co", temp_file=filename)
    with pytest.raises(OfflineModeIsEnabled):
        http_head("https://huggingface.co")


@patch("evaluate.config.HF_EVALUATE_OFFLINE", True)
def test_ftp_offline(tmp_path_factory):
    filename = tmp_path_factory.mktemp("data") / "file.html"
    with pytest.raises(OfflineModeIsEnabled):
        ftp_get("ftp://huggingface.co", temp_file=filename)
    with pytest.raises(OfflineModeIsEnabled):
        ftp_head("ftp://huggingface.co")
