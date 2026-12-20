import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL", "RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


def test_index_returns_chat_page(client):
    response = client.get("/")

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith("text/html")
    assert "charset=utf-8" in content_type

    html = response.text
    assert '<html lang="ru">' in html
    for text in ("База знаний", "Очистить", "журнал", "только текущую вкладку"):
        assert text in html
    assert "Деморежим" not in html
    assert "не подключён" not in html
    for asset in ('href="/static/styles.css"', 'src="/static/app.js"'):
        assert asset in html


@pytest.mark.parametrize(
    ("path", "expected_type"),
    [
        ("/static/styles.css", "text/css"),
        ("/static/app.js", "text/javascript"),
    ],
)
def test_static_asset_content_types(client, path, expected_type):
    response = client.get(path)

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith(expected_type)
    assert "charset=utf-8" in content_type


def test_demo_example_is_removed(client):
    assert client.get("/static/demo.txt").status_code == 404
    html = client.get("/").text
    script = client.get("/static/app.js").text
    assert "demo.txt" not in html
    assert "demo.txt" not in script
    assert "пример/" not in html


def test_static_is_served_outside_project_directory(client, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    assert client.get("/").status_code == 200
    for path in ("/static/styles.css", "/static/app.js"):
        assert client.get(path).status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/static/main.py",
        "/static/config.py",
        "/static/%2e%2e/main.py",
        "/static/../main.py",
        "/static/%2e%2e/%2e%2e/pyproject.toml",
        "/docs/README.md",
        "/logs/queries.jsonl",
    ],
)
def test_application_files_are_not_exposed(client, path):
    response = client.get(path)

    assert response.status_code == 404


def test_ready_endpoint_is_preserved(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.text == "ok"


def test_page_has_no_external_resources(client):
    html = client.get("/").text

    assert "http://" not in html
    assert "https://" not in html
    assert "//cdn" not in html


def test_client_script_posts_only_current_question_to_ask(client):
    script = client.get("/static/app.js").text

    assert '"/ask"' in script
    assert "POST" in script
    assert "text/plain" in script
    assert "demo.txt" not in script
    assert "clipboard" not in script.lower()
    assert "innerHTML" not in script
    assert "localStorage" not in script
    assert "sessionStorage" not in script
    assert 'body: text' in script, "Отправляется только текст текущего вопроса"


def test_clear_button_and_restore_question_are_preserved(client):
    script = client.get("/static/app.js").text

    assert 'clearButton.addEventListener("click", clearChat)' in script
    assert "feed.replaceChildren()" in script
    assert "AbortController" in script
    assert "controller.abort()" in script
    assert "input.value = text" in script
    assert "current !== attempt" in script
    assert "textContent" in script
