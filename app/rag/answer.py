"""Проверка ответа модели и замена ссылок путями из индекса."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.rag.search import FoundFragment

REFUSAL_TEXT = "В документах нет ответа"
SOURCES_TITLE = "Источники:"
SOURCES_LINE_RE = re.compile(r"Источники:(?: +\[[1-9][0-9]*\])+")
NUMBER_RE = re.compile(r"\[([1-9][0-9]*)\]")


class InvalidAnswerError(RuntimeError):
    """Формат ответа модели нарушен или ссылка указывает на отсутствующий номер."""


def format_answer(answer: str, fragments: Sequence[FoundFragment]) -> str:
    """Проверить ответ модели и вернуть текст для клиента."""
    text = answer.strip()
    if text == REFUSAL_TEXT:
        return REFUSAL_TEXT

    lines = text.splitlines()
    if not lines:
        raise InvalidAnswerError()
    body_lines = lines[:-1]
    last_line = lines[-1]

    if any(line.strip().startswith(SOURCES_TITLE) for line in body_lines):
        raise InvalidAnswerError()
    if SOURCES_LINE_RE.fullmatch(last_line) is None:
        raise InvalidAnswerError()

    try:
        numbers = [int(value) for value in NUMBER_RE.findall(last_line)]
    except ValueError:
        raise InvalidAnswerError() from None
    by_number = {
        fragment.context_id: fragment
        for fragment in fragments
        if fragment.context_id is not None
    }
    paths: list[str] = []
    for number in numbers:
        fragment = by_number.get(number)
        if fragment is None:
            raise InvalidAnswerError()
        if fragment.file not in paths:
            paths.append(fragment.file)

    body = "\n".join(body_lines).strip()
    if not body:
        raise InvalidAnswerError()
    if body == REFUSAL_TEXT:
        return REFUSAL_TEXT
    return f"{body}\n\n{SOURCES_TITLE}\n" + "\n".join(paths)
