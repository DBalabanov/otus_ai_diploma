import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL", "RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)


def test_ready_with_defaults():
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        assert response.text == "ok"
        settings = app.state.settings
        assert str(settings.llm_base_url) == "http://host.docker.internal:11434/v1"
        assert settings.llm_model == "qwen3:8b"
        assert settings.retrieval == "bm25-guard"


def test_bm25_retrieval_from_env(monkeypatch):
    monkeypatch.setenv("RETRIEVAL", "bm25")
    with TestClient(app):
        assert app.state.settings.retrieval == "bm25"


def test_bm25_rewrite_retrieval_from_env(monkeypatch):
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    with TestClient(app):
        assert app.state.settings.retrieval == "bm25-rewrite"


def test_bm25_guard_retrieval_from_env(monkeypatch):
    monkeypatch.setenv("RETRIEVAL", "bm25-guard")
    with TestClient(app):
        assert app.state.settings.retrieval == "bm25-guard"


def test_settings_from_env(monkeypatch):
    url = "http://host.docker.internal:11500/v1"
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("RETRIEVAL", "simple")
    with TestClient(app):
        assert str(app.state.settings.llm_base_url) == url
        assert app.state.settings.llm_model == "test-model"
        assert app.state.settings.retrieval == "simple"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("RETRIEVAL", "unknown"),
        ("RETRIEVAL", ""),
        ("LLM_BASE_URL", "ftp://localhost/v1"),
        ("LLM_BASE_URL", "http://:11434/v1"),
        ("LLM_BASE_URL", "http:localhost"),
        ("LLM_MODEL", ""),
        ("LLM_MODEL", "   "),
    ],
)
def test_invalid_settings_abort_startup(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError, match=key), TestClient(app):
        pytest.fail("Приложение приняло неверные настройки")
