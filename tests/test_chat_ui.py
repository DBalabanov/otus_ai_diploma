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
    for text in ("База знаний", "Деморежим", "Очистить", "не подключён"):
        assert text in html
    for asset in ('href="/static/styles.css"', 'src="/static/app.js"'):
        assert asset in html


@pytest.mark.parametrize(
    ("path", "expected_type"),
    [
        ("/static/styles.css", "text/css"),
        ("/static/demo.txt", "text/plain"),
    ],
)
def test_static_asset_content_types(client, path, expected_type):
    response = client.get(path)

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith(expected_type)
    assert "charset=utf-8" in content_type


def test_javascript_module_content_type(client):
    response = client.get("/static/app.js")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        ("text/javascript", "application/javascript")
    )


def test_demo_example_is_plain_text_utf8_with_sources(client):
    response = client.get("/static/demo.txt")

    assert response.status_code == 200
    text = response.content.decode("utf-8")
    assert "не подключён" in text.lower()

    body, separator, block = text.strip().rpartition("\n\n")
    assert separator == "\n\n"
    assert body.strip()

    lines = block.splitlines()
    assert lines[0] == "Источники:"
    paths = lines[1:]
    assert len(paths) == 2
    assert all(path.startswith("пример/") for path in paths)
    assert all(path.strip() == path and path for path in paths)


def test_static_is_served_outside_project_directory(client, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    assert client.get("/").status_code == 200
    for path in ("/static/styles.css", "/static/app.js", "/static/demo.txt"):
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


def test_ask_endpoint_is_absent(client):
    assert client.post("/ask", content="Вопрос").status_code == 404
    assert client.get("/ask").status_code == 404


def test_ready_endpoint_is_preserved(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.text == "ok"


def test_page_has_no_external_resources(client):
    html = client.get("/").text

    assert "http://" not in html
    assert "https://" not in html
    assert "//cdn" not in html


def test_client_script_requests_only_fixed_demo_example(client):
    script = client.get("/static/app.js").text

    assert '"/static/demo.txt"' in script
    assert "/ask" not in script
    assert "POST" not in script
    assert "clipboard" not in script.lower()
    assert "innerHTML" not in script
