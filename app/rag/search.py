"""Простой поиск по совпадениям слов в тексте фрагментов."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from app.indexing.build import Fragment

# Группы букв и цифр: дефис, подчёркивание и пунктуация разделяют слова.
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class FoundFragment:
    """Фрагмент выдачи: исходный текст, оценка и номер в запросе к модели."""

    file: str
    start: int
    text: str
    score: int
    context_id: int | None = None


def normalize(text: str) -> str:
    """Нормализовать текст для сравнения слов: NFKC, нижний регистр, ё → е."""
    return unicodedata.normalize("NFKC", text).lower().replace("ё", "е")


def tokenize(text: str) -> list[str]:
    """Выделить непрерывные группы букв и цифр в нормализованном тексте."""
    return TOKEN_RE.findall(normalize(text))


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def search(
    index: Sequence[Fragment], queries: Sequence[str]
) -> list[FoundFragment]:
    """Найти фрагменты по нескольким запросам.

    Оценка фрагмента — число разных общих групп слов с одним запросом; при
    нескольких запросах берётся максимум. Возвращаются все положительные
    результаты по убыванию оценки, при равенстве — в порядке индекса.
    """
    if not index or not queries:
        return []
    query_tokens = [token_set(query) for query in queries]
    query_tokens = [tokens for tokens in query_tokens if tokens]
    if not query_tokens:
        return []

    fragment_tokens = [token_set(fragment.text) for fragment in index]
    merged: dict[tuple[str, int], tuple[int, int, Fragment]] = {}
    for position, fragment in enumerate(index):
        tokens = fragment_tokens[position]
        score = max(len(query & tokens) for query in query_tokens)
        if score <= 0:
            continue
        key = (fragment.file, fragment.start)
        previous = merged.get(key)
        if previous is None:
            merged[key] = (score, position, fragment)
        elif score > previous[0]:
            merged[key] = (score, previous[1], previous[2])

    ordered = sorted(merged.values(), key=lambda item: (-item[0], item[1]))
    return [
        FoundFragment(
            file=fragment.file,
            start=fragment.start,
            text=fragment.text,
            score=score,
        )
        for score, _, fragment in ordered
    ]
