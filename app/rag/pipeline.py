"""Путь одного вопроса: разбор, поиск, контекст, генерация и проверка ответа."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from app.config import DEFAULT_RETRIEVAL, Retrieval
from app.generation.client import (
    GENERATION_TIMEOUT_SECONDS,
    GenerationError,
    LLMClient,
)
from app.indexing.build import Fragment
from app.rag.answer import REFUSAL_TEXT, InvalidAnswerError, format_answer
from app.rag.prompt import (
    QUESTION_MAX_BYTES,
    REWRITE_SYSTEM_PROMPT,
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
from app.rag.rewrite import apply_guard, merge_rrf, validate_rewrite
from app.rag.search import FoundFragment, search, token_set

# Общий лимит до 300 секунд с запасом на запись журнала и отправку ответа.
ASK_TIME_LIMIT_SECONDS = 300.0
JOURNAL_RESPONSE_RESERVE_SECONDS = 5.0
PROCESSING_TIMEOUT_SECONDS = (
    ASK_TIME_LIMIT_SECONDS - JOURNAL_RESPONSE_RESERVE_SECONDS
)

GENERATION_ERROR_TEXT = "Не удалось получить ответ модели"
INVALID_ANSWER_TEXT = "Модель вернула ответ в неверном формате"
TIMEOUT_TEXT = "Превышено время обработки запроса"

REWRITE_MAX_TOKENS = 128
REWRITE_TIMEOUT_SECONDS = 15.0
LOGGER = logging.getLogger("uvicorn.error")
FALLBACK_LOG_MESSAGE = "Возврат к BM25: %s"
FALLBACK_REASON_VALIDATION = "отклонение строки валидатором"
FALLBACK_REASON_GENERATION = "ошибка генерации"
FALLBACK_REASON_TIME_SKIP = "нехватка времени: пропуск"
FALLBACK_REASON_TIME_TIMEOUT = "нехватка времени: локальный таймаут"


@dataclass
class PreparedQuestion:
    queries: list[str]
    found: list[FoundFragment]
    user_message: str | None
    fragments: list[FoundFragment]


@dataclass
class ParsedQuestion:
    queries: list[str]
    model_question: str
    fallback: bool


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


def parse_question(text: str) -> ParsedQuestion:
    """Выбрать исходные запросы и вопрос для ответа по длине сообщения."""
    if utf8_length(text) <= SHORT_QUESTION_MAX_BYTES:
        return ParsedQuestion([text], text, False)
    sentences = split_sentences(text)
    requests = extract_requests(sentences)
    if requests:
        return ParsedQuestion(
            requests,
            fit_question_texts(requests, QUESTION_MAX_BYTES),
            False,
        )
    return ParsedQuestion(email_windows(text) or [text], "", True)


def finalize_question(
    text: str,
    parsed: ParsedQuestion,
    found: list[FoundFragment],
    queries: list[str] | None = None,
) -> PreparedQuestion:
    """Отобрать контекст по окончательной выдаче и собрать сообщение модели."""
    final_queries = parsed.queries if queries is None else queries
    if not found:
        return PreparedQuestion(final_queries, found, None, [])

    if parsed.fallback:
        selected = select_fragments(
            found, reserve_question_bytes=QUESTION_MAX_BYTES
        )
        if not selected:
            return PreparedQuestion(final_queries, found, None, [])
        combined = "\n".join(fragment.text for fragment in selected)
        model_question = select_fallback_question(text, combined)
        if not model_question:
            model_question = truncate_utf8(text, QUESTION_MAX_BYTES)
    else:
        selected = select_fragments(found, question=parsed.model_question)
        if not selected:
            return PreparedQuestion(final_queries, found, None, [])
        model_question = parsed.model_question

    message = build_user_message(model_question, selected)
    return PreparedQuestion(final_queries, found, message, selected)


def _preliminary_selection(
    found: Sequence[FoundFragment],
) -> list[FoundFragment]:
    """Отобрать фрагменты для вопроса без просьб, не назначая номера контекста."""
    copies = [replace(fragment, context_id=None) for fragment in found]
    return select_fragments(copies, reserve_question_bytes=QUESTION_MAX_BYTES)


def _without_context_ids(
    found: Sequence[FoundFragment],
) -> list[FoundFragment]:
    return [replace(fragment, context_id=None) for fragment in found]


def _selected_keys(
    parsed: ParsedQuestion, found: Sequence[FoundFragment]
) -> set[tuple[str, int]]:
    """Определить, какие фрагменты отбирает обычный контекст."""
    copies = _without_context_ids(found)
    if parsed.fallback:
        selected = select_fragments(
            copies, reserve_question_bytes=QUESTION_MAX_BYTES
        )
    else:
        selected = select_fragments(copies, question=parsed.model_question)
    return {(fragment.file, fragment.start) for fragment in selected}


def prepare_question(
    text: str,
    index: Sequence[Fragment],
    retrieval: Retrieval = "simple",
) -> PreparedQuestion:
    """Подготовить поисковые запросы, выдачу и текст для модели."""
    if retrieval in ("bm25-rewrite", "bm25-guard"):
        raise ValueError(f"Режим {retrieval} готовится асинхронно")
    parsed = parse_question(text)
    found = search(index, parsed.queries, retrieval)
    return finalize_question(text, parsed, found)


def rewrite_budget_seconds(remaining_seconds: float) -> float:
    """Сколько секунд выделить подсказке при заданном остатке общего срока."""
    return max(
        0.0,
        min(
            REWRITE_TIMEOUT_SECONDS,
            remaining_seconds - GENERATION_TIMEOUT_SECONDS,
        ),
    )


def _total_expired(started: float, timeout_seconds: float) -> bool:
    return time.monotonic() - started >= timeout_seconds


async def _prepare_rewrite_question(
    text: str,
    index: Sequence[Fragment],
    llm: LLMClient,
    progress: PreparedQuestion,
    started: float,
    timeout_seconds: float,
    *,
    guard: bool = False,
) -> PreparedQuestion:
    parsed = parse_question(text)
    queries = parsed.queries
    found = search(index, queries, "bm25")
    progress.queries = queries
    progress.found = found

    if parsed.fallback:
        selected = _preliminary_selection(found)
        combined = "\n".join(fragment.text for fragment in selected)
        rewrite_question = select_fallback_question(text, combined)
    else:
        rewrite_question = parsed.model_question

    has_terms = bool(token_set(rewrite_question)) or any(
        bool(token_set(query)) for query in queries
    )
    if not has_terms:
        return finalize_question(text, parsed, found, queries)

    now = time.monotonic()
    remaining = timeout_seconds - (now - started)
    if remaining <= 0:
        return PreparedQuestion(queries, found, None, [])
    budget = rewrite_budget_seconds(remaining)
    if budget <= 0:
        LOGGER.warning(FALLBACK_LOG_MESSAGE, FALLBACK_REASON_TIME_SKIP)
        return finalize_question(text, parsed, found, queries)

    deadline = now + budget
    try:
        async with asyncio.timeout(budget):
            raw = await llm.generate(
                REWRITE_SYSTEM_PROMPT,
                rewrite_question,
                max_tokens=REWRITE_MAX_TOKENS,
            )
    except TimeoutError:
        if _total_expired(started, timeout_seconds):
            return PreparedQuestion(queries, found, None, [])
        LOGGER.warning(FALLBACK_LOG_MESSAGE, FALLBACK_REASON_TIME_TIMEOUT)
        return finalize_question(text, parsed, found, queries)
    except GenerationError:
        if _total_expired(started, timeout_seconds):
            return PreparedQuestion(queries, found, None, [])
        LOGGER.warning(FALLBACK_LOG_MESSAGE, FALLBACK_REASON_GENERATION)
        return finalize_question(text, parsed, found, queries)

    now = time.monotonic()
    if now - started >= timeout_seconds:
        return PreparedQuestion(queries, found, None, [])
    if now >= deadline:
        LOGGER.warning(FALLBACK_LOG_MESSAGE, FALLBACK_REASON_TIME_TIMEOUT)
        return finalize_question(text, parsed, found, queries)

    rewrite = validate_rewrite(raw, queries)
    if _total_expired(started, timeout_seconds):
        return PreparedQuestion(queries, found, None, [])
    if rewrite is None:
        LOGGER.warning(FALLBACK_LOG_MESSAGE, FALLBACK_REASON_VALIDATION)
    else:
        original_found = found
        queries = [*queries, rewrite]
        second_found = search(index, [rewrite], "bm25")
        found = merge_rrf(original_found, second_found, index)
        if guard:
            found = apply_guard(
                found,
                original_found,
                second_found,
                index,
                parsed.queries,
                rewrite,
                _selected_keys(parsed, found),
            )

    return finalize_question(text, parsed, found, queries)


def _timeout_outcome(
    prepared: PreparedQuestion, generation_started: bool
) -> AskOutcome:
    found = (
        prepared.found
        if generation_started
        else _without_context_ids(prepared.found)
    )
    return AskOutcome(504, TIMEOUT_TEXT, prepared.queries, found)


async def answer_question(
    question: str,
    index: Sequence[Fragment],
    llm: LLMClient,
    retrieval: Retrieval = DEFAULT_RETRIEVAL,
) -> AskOutcome:
    """Обработать принятый вопрос и вернуть статус, тело и данные журнала."""
    text = question.strip()
    timeout_seconds = PROCESSING_TIMEOUT_SECONDS
    started = time.monotonic()
    prepared = PreparedQuestion([], [], None, [])
    generation_started = False
    try:
        async with asyncio.timeout(timeout_seconds):
            if retrieval in ("bm25-rewrite", "bm25-guard"):
                prepared = await _prepare_rewrite_question(
                    text,
                    index,
                    llm,
                    prepared,
                    started,
                    timeout_seconds,
                    guard=retrieval == "bm25-guard",
                )
            else:
                prepared = prepare_question(text, index, retrieval)
            if _total_expired(started, timeout_seconds):
                return _timeout_outcome(prepared, generation_started)
            if prepared.user_message is None:
                return AskOutcome(
                    200, REFUSAL_TEXT, prepared.queries, prepared.found
                )
            generation_started = True
            raw_answer = await llm.generate(SYSTEM_PROMPT, prepared.user_message)
            body = format_answer(raw_answer, prepared.fragments)
            if _total_expired(started, timeout_seconds):
                return _timeout_outcome(prepared, generation_started)
            return AskOutcome(200, body, prepared.queries, prepared.found)
    except TimeoutError:
        return _timeout_outcome(prepared, generation_started)
    except GenerationError:
        if _total_expired(started, timeout_seconds):
            return _timeout_outcome(prepared, generation_started)
        return AskOutcome(
            502, GENERATION_ERROR_TEXT, prepared.queries, prepared.found
        )
    except InvalidAnswerError:
        if _total_expired(started, timeout_seconds):
            return _timeout_outcome(prepared, generation_started)
        return AskOutcome(
            502, INVALID_ANSWER_TEXT, prepared.queries, prepared.found
        )
