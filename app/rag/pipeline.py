"""Путь одного вопроса: разбор, поиск, контекст, генерация и проверка ответа."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.config import Retrieval
from app.generation.client import GenerationError, LLMClient
from app.indexing.build import Fragment
from app.rag.answer import REFUSAL_TEXT, InvalidAnswerError, format_answer
from app.rag.prompt import (
    QUESTION_MAX_BYTES,
    SYSTEM_PROMPT,
    build_user_message,
    select_fragments,
)
from app.rag.query import (
    SHORT_QUESTION_MAX_BYTES,
    email_windows,
    extract_requests,
    fit_question_texts,
    select_fallback_question,
    split_sentences,
    truncate_utf8,
    utf8_length,
)
from app.rag.search import FoundFragment, search

# Общий лимит до 300 секунд с запасом на запись журнала и отправку ответа.
ASK_TIME_LIMIT_SECONDS = 300.0
JOURNAL_RESPONSE_RESERVE_SECONDS = 5.0
PROCESSING_TIMEOUT_SECONDS = (
    ASK_TIME_LIMIT_SECONDS - JOURNAL_RESPONSE_RESERVE_SECONDS
)

GENERATION_ERROR_TEXT = "Не удалось получить ответ модели"
INVALID_ANSWER_TEXT = "Модель вернула ответ в неверном формате"
TIMEOUT_TEXT = "Превышено время обработки запроса"


@dataclass
class PreparedQuestion:
    queries: list[str]
    found: list[FoundFragment]
    user_message: str | None
    fragments: list[FoundFragment]


@dataclass
class AskOutcome:
    status_code: int
    body: str
    queries: list[str]
    found: list[FoundFragment]

    def journal_entry(self, question: str) -> dict[str, Any]:
        return {
            "question": question,
            "queries": self.queries,
            "found": [
                {
                    "file": fragment.file,
                    "start": fragment.start,
                    "text": fragment.text,
                    "score": fragment.score,
                    "context_id": fragment.context_id,
                }
                for fragment in self.found
            ],
            "answer": self.body,
        }


def prepare_question(
    text: str,
    index: Sequence[Fragment],
    retrieval: Retrieval = "simple",
) -> PreparedQuestion:
    """Подготовить поисковые запросы, выдачу и текст для модели."""
    if utf8_length(text) <= SHORT_QUESTION_MAX_BYTES:
        queries = [text]
        model_question = text
        fallback = False
    else:
        sentences = split_sentences(text)
        requests = extract_requests(sentences)
        if requests:
            queries = requests
            model_question = fit_question_texts(requests, QUESTION_MAX_BYTES)
            fallback = False
        else:
            queries = email_windows(text) or [text]
            model_question = ""
            fallback = True

    found = search(index, queries, retrieval)
    if not found:
        return PreparedQuestion(queries, found, None, [])

    if fallback:
        selected = select_fragments(
            found, reserve_question_bytes=QUESTION_MAX_BYTES
        )
        if not selected:
            return PreparedQuestion(queries, found, None, [])
        combined = "\n".join(fragment.text for fragment in selected)
        model_question = select_fallback_question(text, combined)
        if not model_question:
            model_question = truncate_utf8(text, QUESTION_MAX_BYTES)
    else:
        selected = select_fragments(found, question=model_question)
        if not selected:
            return PreparedQuestion(queries, found, None, [])

    message = build_user_message(model_question, selected)
    return PreparedQuestion(queries, found, message, selected)


async def answer_question(
    question: str,
    index: Sequence[Fragment],
    llm: LLMClient,
    retrieval: Retrieval = "simple",
) -> AskOutcome:
    """Обработать принятый вопрос и вернуть статус, тело и данные журнала."""
    text = question.strip()
    timeout_seconds = PROCESSING_TIMEOUT_SECONDS
    started = time.monotonic()
    prepared = PreparedQuestion([], [], None, [])
    try:
        async with asyncio.timeout(timeout_seconds):
            prepared = prepare_question(text, index, retrieval)
            if time.monotonic() - started >= timeout_seconds:
                return AskOutcome(
                    504, TIMEOUT_TEXT, prepared.queries, prepared.found
                )
            if prepared.user_message is None:
                return AskOutcome(
                    200, REFUSAL_TEXT, prepared.queries, prepared.found
                )
            raw_answer = await llm.generate(SYSTEM_PROMPT, prepared.user_message)
            body = format_answer(raw_answer, prepared.fragments)
            return AskOutcome(200, body, prepared.queries, prepared.found)
    except TimeoutError:
        return AskOutcome(
            504, TIMEOUT_TEXT, prepared.queries, prepared.found
        )
    except GenerationError:
        return AskOutcome(
            502, GENERATION_ERROR_TEXT, prepared.queries, prepared.found
        )
    except InvalidAnswerError:
        return AskOutcome(
            502, INVALID_ANSWER_TEXT, prepared.queries, prepared.found
        )
