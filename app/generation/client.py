"""Клиент генерации: один вопрос — один запрос к Ollama через OpenAI API."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2

# Общий лимит вызова оставляет 30 секунд из 300 на остальные этапы.
GENERATION_TIMEOUT_SECONDS = 270.0
MAX_TOKENS = 2048
REASONING_EFFORT = "none"
ANSWERS_PATH = "chat/completions"

TIMEOUT_ERROR = "Генерация прервана по общему лимиту времени"
TRANSPORT_ERROR = "Не удалось получить ответ модели"
STATUS_ERROR = "Модель вернула статус, отличный от 200"
JSON_ERROR = "Ответ модели не является корректным JSON"
STRUCTURE_ERROR = "Ответ модели не содержит ожидаемой структуры"
FINISH_ERROR = "Модель не завершила ответ"
CONTENT_ERROR = "Модель вернула пустой или нестроковый текст"


class GenerationError(RuntimeError):
    """Единая ошибка генерации: завершённого текста нет."""


class LLMClient:
    """HTTP-клиент генерации на время жизни приложения.

    Клиент не обращается к модели при создании и закрытии: сетевой обмен
    происходит только внутри `generate`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        self._url = f"{base_url.rstrip('/')}/{ANSWERS_PATH}"
        self._client = httpx2.AsyncClient(
            timeout=GENERATION_TIMEOUT_SECONDS,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    @property
    def is_closed(self) -> bool:
        return self._client.is_closed

    async def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = MAX_TOKENS,
    ) -> str:
        """Вернуть текст ответа модели без краевых пробелов или GenerationError."""
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": REASONING_EFFORT,
        }
        try:
            async with asyncio.timeout(GENERATION_TIMEOUT_SECONDS):
                response = await self._client.post(self._url, json=payload)
        except TimeoutError:
            raise GenerationError(TIMEOUT_ERROR) from None
        except httpx2.HTTPError:
            raise GenerationError(TRANSPORT_ERROR) from None
        return _answer_text(response)

    async def aclose(self) -> None:
        await self._client.aclose()


def _answer_text(response: httpx2.Response) -> str:
    if response.status_code != 200:
        raise GenerationError(STATUS_ERROR)
    try:
        data = response.json()
    except ValueError:
        raise GenerationError(JSON_ERROR) from None

    choice = _first_choice(data)
    if choice.get("finish_reason") != "stop":
        raise GenerationError(FINISH_ERROR)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise GenerationError(STRUCTURE_ERROR)
    content = message.get("content")
    if not isinstance(content, str):
        raise GenerationError(CONTENT_ERROR)
    text = content.strip()
    if not text:
        raise GenerationError(CONTENT_ERROR)
    return text


def _first_choice(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise GenerationError(STRUCTURE_ERROR)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise GenerationError(STRUCTURE_ERROR)
    choice = choices[0]
    if not isinstance(choice, dict):
        raise GenerationError(STRUCTURE_ERROR)
    return choice
