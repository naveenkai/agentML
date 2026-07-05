"""Tests for API schema validators — session IDs and the Ollama SSRF guard."""

import pytest

from api.schemas import validate_session_id, validate_ollama_url


def test_valid_session_id():
    sid = "12345678-1234-1234-1234-123456789abc"
    assert validate_session_id(sid) == sid


@pytest.mark.parametrize("bad", [
    "not-a-uuid",
    "12345678-1234-1234-1234",           # too short
    "ZZZZZZZZ-1234-1234-1234-123456789abc",  # non-hex
    "",
])
def test_invalid_session_id(bad):
    with pytest.raises(ValueError):
        validate_session_id(bad)


# ── SSRF guard ─────────────────────────────────────────────────────
@pytest.mark.parametrize("url", [
    "http://localhost:11434",
    "http://127.0.0.1:11434",
])
def test_ollama_loopback_allowed(url):
    assert validate_ollama_url(url) == url


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data",  # cloud metadata
    "http://10.0.0.5:11434",                     # RFC1918
    "http://192.168.1.50:11434",                 # RFC1918
])
def test_ollama_private_blocked(url):
    with pytest.raises(ValueError):
        validate_ollama_url(url)


@pytest.mark.parametrize("url", [
    "ftp://localhost",
    "file:///etc/passwd",
    "gopher://localhost",
])
def test_ollama_bad_scheme_blocked(url):
    with pytest.raises(ValueError):
        validate_ollama_url(url)
