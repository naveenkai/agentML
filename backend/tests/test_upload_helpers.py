"""Tests for upload filename/variable sanitization helpers."""

import pytest
from fastapi import HTTPException

from api.routes.upload import _sanitize_filename, _require_csv, _filename_to_var


def test_sanitize_strips_path_traversal():
    out = _sanitize_filename("../../../etc/passwd.csv")
    assert "/" not in out and "\\" not in out
    assert ".." not in out.replace(".csv", "")  # no traversal dots left as a path


def test_sanitize_strips_null_bytes():
    assert "\x00" not in _sanitize_filename("evil\x00.csv")


def test_sanitize_empty_becomes_default():
    assert _sanitize_filename("") == "upload.csv"
    assert _sanitize_filename(".csv") == "upload.csv"


def test_require_csv_accepts_csv_case_insensitive():
    assert _require_csv("data.csv") == "data.csv"
    assert _require_csv("DATA.CSV") == "DATA.CSV"


@pytest.mark.parametrize("bad", [None, "data.txt", "data", "data.csv.exe"])
def test_require_csv_rejects_non_csv(bad):
    with pytest.raises(HTTPException) as exc:
        _require_csv(bad)
    assert exc.value.status_code == 400


def test_filename_to_var_produces_identifier():
    assert _filename_to_var("Sales Data (2024).csv").isidentifier()
    assert _filename_to_var("brain_tumor.csv") == "brain_tumor"


def test_filename_to_var_dedupes():
    existing = ["sales"]
    var = _filename_to_var("sales.csv", existing)
    assert var not in existing and var.isidentifier()
