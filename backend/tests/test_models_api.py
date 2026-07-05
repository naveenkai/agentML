"""Tests for the model recommendation + pull endpoint.

The pull endpoint is safety-sensitive: it must only ever pull a name from the
curated allowlist (no arbitrary/huge/typo'd images, no injection into the model
name). These tests pin that guarantee without touching a real Ollama.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.models import router, RECOMMENDED_MODELS, _RECOMMENDED_IDS


def _client():
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_recommended_models_shape():
    assert RECOMMENDED_MODELS, "must recommend at least one model"
    for m in RECOMMENDED_MODELS:
        assert {"id", "name", "size", "note"} <= set(m)
    assert _RECOMMENDED_IDS == {m["id"] for m in RECOMMENDED_MODELS}


def test_pull_rejects_non_allowlisted_name():
    # A name outside the allowlist must be rejected BEFORE any Ollama call.
    r = _client().post("/api/models/pull", json={"name": "arbitrary-evil:70b"})
    assert r.status_code == 400
    assert "recommended" in r.json()["detail"].lower()


def test_pull_rejects_injection_shaped_name():
    r = _client().post("/api/models/pull", json={"name": "llama3.2; rm -rf /"})
    assert r.status_code == 400


def test_available_models_exposes_recommendations():
    body = _client().get("/api/models/available").json()
    assert "recommended" in body and "needs_model" in body
    assert isinstance(body["needs_model"], bool)
