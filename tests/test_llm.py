"""Офлайн-проверки клиента генерации и его места в жизненном цикле приложения."""

import asyncio
import json
import time
from collections.abc import Callable

import httpx2
import pytest
from fastapi.testclient import TestClient

from app.generation import client as llm
from app.generation.client import GenerationError, LLMClient
from app.main import app, lifespan

BASE_URL = "http://host.docker.internal:11500/v1"
MODEL = "qwen3:8b"
SYSTEM = "Отвечай по документам."
USER = "Сколько стоит доставка?"
ANSWER = "В документах нет ответа"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL", "RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)


def chat_completion(
    content: object = ANSWER, *, finish_reason: object = "stop", reasoning: bool = False
) -> httpx2.Response:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning"] = "рассуждения"
        message["reasoning_content"] = "рассуждения"
    return httpx2.Response(
        200,
        json={
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ]
        },
    )


def run_call(
    transport: httpx2.AsyncBaseTransport | Callable[[httpx2.Request], httpx2.Response],
    *,
    base_url: str = BASE_URL,
    system: str = SYSTEM,
    user: str = USER,
) -> str:
    """Один вызов клиента с подменённым транспортом, без внешних сервисов."""
    if not isinstance(transport, httpx2.AsyncBaseTransport):
        transport = httpx2.MockTransport(transport)
    client = LLMClient(base_url=base_url, model=MODEL, transport=transport)

    async def scenario() -> str:
        try:
            return await client.generate(system, user)
        finally:
            await client.aclose()

    return asyncio.run(scenario())


def test_startup_and_ready_do_not_call_model(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")

    with TestClient(app) as client:
        assert client.get("/ready").text == "ok"
        assert client.get("/").status_code == 200
        llm_client = app.state.llm
        assert isinstance(llm_client, LLMClient)
        assert not llm_client.is_closed

    assert llm_client.is_closed, "Клиент закрыт после остановки приложения"


def test_lifespan_closes_client_on_exception():
    async def scenario() -> LLMClient:
        with pytest.raises(RuntimeError, match="boom"):
            async with lifespan(app):
                raise RuntimeError("boom")
        return app.state.llm

    llm_client = asyncio.run(scenario())

    assert llm_client.is_closed, "Клиент закрыт и при исключении"


@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        (BASE_URL, f"{BASE_URL}/chat/completions"),
        (f"{BASE_URL}/", f"{BASE_URL}/chat/completions"),
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434/chat/completions"),
    ],
)
def test_one_call_sends_one_request(base_url, expected_url):
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return chat_completion()

    answer = run_call(handler, base_url=base_url)

    assert answer == ANSWER
    assert len(requests) == 1, "Ровно один запрос без повторов"
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == expected_url
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "stream": False,
        "temperature": 0,
        "max_tokens": 2048,
        "reasoning_effort": "none",
    }


def test_generate_accepts_explicit_max_tokens():
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return chat_completion()

    client = LLMClient(base_url=BASE_URL, model=MODEL, transport=httpx2.MockTransport(handler))

    async def scenario() -> str:
        try:
            return await client.generate(SYSTEM, USER, max_tokens=128)
        finally:
            await client.aclose()

    assert asyncio.run(scenario()) == ANSWER
    assert len(requests) == 1
    assert json.loads(requests[0].content)["max_tokens"] == 128


def test_answer_is_stripped_text_without_reasoning():
    answer = run_call(
        lambda request: chat_completion("  Ответ по документам.\n", reasoning=True)
    )

    assert answer == "Ответ по документам."


INVALID_RESPONSES = [
    pytest.param(httpx2.Response(500, json={}), id="status-500"),
    pytest.param(
        httpx2.Response(
            302, headers={"location": "http://127.0.0.1:11434/v1/chat/completions"}
        ),
        id="redirect",
    ),
    pytest.param(httpx2.Response(200, content=b"<html>"), id="invalid-json"),
    pytest.param(httpx2.Response(200, json=[]), id="not-object"),
    pytest.param(httpx2.Response(200, json={"choices": []}), id="empty-choices"),
    pytest.param(httpx2.Response(200, json={"choices": "нет"}), id="choices-not-list"),
    pytest.param(httpx2.Response(200, json={"choices": ["текст"]}), id="choice-text"),
    pytest.param(
        httpx2.Response(200, json={"choices": [{"finish_reason": "stop"}]}),
        id="no-message",
    ),
    pytest.param(
        httpx2.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": "текст"}]}
        ),
        id="message-not-object",
    ),
    pytest.param(chat_completion("Почти ответ", finish_reason="length"), id="length"),
    pytest.param(chat_completion(finish_reason=None), id="no-finish-reason"),
    pytest.param(chat_completion(None), id="content-null"),
    pytest.param(chat_completion(42), id="content-number"),
    pytest.param(chat_completion("   "), id="content-blank"),
]


@pytest.mark.parametrize("response", INVALID_RESPONSES)
def test_invalid_response_is_generation_error(response):
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    with pytest.raises(GenerationError) as error:
        run_call(handler)

    assert len(requests) == 1, "Повторного обращения нет"
    message = str(error.value)
    for leak in ("Почти ответ", USER, SYSTEM, "11500"):
        assert leak not in message, "В ошибку не попадают запрос и текст ответа"


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError("отказ connection to 127.0.0.1:11500"),
        httpx2.ReadTimeout("таймаут чтения"),
        httpx2.RemoteProtocolError("оборванный ответ"),
    ],
)
def test_transport_failure_is_generation_error(failure):
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        raise failure

    with pytest.raises(GenerationError) as error:
        run_call(handler)

    assert len(requests) == 1, "Повторного обращения нет"
    message = str(error.value)
    for leak in ("127.0.0.1", "11500", "отказ", "таймаут", USER):
        assert leak not in message, "В ошибку не попадают детали соединения"


def test_total_deadline_covers_whole_call(monkeypatch):
    monkeypatch.setattr(llm, "GENERATION_TIMEOUT_SECONDS", 0.05)
    requests: list[httpx2.Request] = []

    class SlowTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx2.Request
        ) -> httpx2.Response:
            requests.append(request)
            await asyncio.sleep(30)
            raise AssertionError("Ответ не должен вернуться")  # pragma: no cover

    started = time.monotonic()
    with pytest.raises(GenerationError):
        run_call(SlowTransport())
    elapsed = time.monotonic() - started

    assert elapsed < 5, "Общий лимит времени не ждёт 270 секунд"
    assert len(requests) == 1, "Повторного обращения нет"


def test_default_deadline_is_270_seconds():
    assert llm.GENERATION_TIMEOUT_SECONDS == 270


def test_external_cancellation_is_not_generation_error():
    started = asyncio.Event()

    class BlockingTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx2.Request
        ) -> httpx2.Response:
            started.set()
            await asyncio.sleep(30)
            raise AssertionError("Ответ не должен вернуться")  # pragma: no cover

    client = LLMClient(base_url=BASE_URL, model=MODEL, transport=BlockingTransport())

    async def scenario() -> None:
        task = asyncio.create_task(client.generate(SYSTEM, USER))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await client.aclose()

    asyncio.run(scenario())
