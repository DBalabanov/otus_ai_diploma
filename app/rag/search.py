"""Поиск по совпадениям слов и ранжирование BM25 по текстам фрагментов."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from app.config import Retrieval
from app.indexing.build import Fragment

# Группы букв и цифр: дефис, подчёркивание и пунктуация разделяют слова.
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Параметры BM25, согласованные для всех вопросов.
BM25_K1 = 1.2
BM25_B = 0.75


@dataclass
class FoundFragment:
    """Фрагмент выдачи: исходный текст, оценка и номер в запросе к модели."""

    file: str
    start: int
    text: str
    score: int | float
    context_id: int | None = None


def normalize(text: str) -> str:
    """Нормализовать текст для сравнения слов: NFKC, нижний регистр, ё → е."""
    return unicodedata.normalize("NFKC", text).lower().replace("ё", "е")


def tokenize(text: str) -> list[str]:
    """Выделить непрерывные группы букв и цифр в нормализованном тексте."""
    return TOKEN_RE.findall(normalize(text))


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def _simple_scores(
    index: Sequence[Fragment], query_terms: Sequence[set[str]]
) -> list[int]:
    fragment_tokens = [token_set(fragment.text) for fragment in index]
    return [
        max(len(terms & fragment_tokens[position]) for terms in query_terms)
        for position in range(len(index))
    ]


def _bm25_scores(
    index: Sequence[Fragment], query_terms: Sequence[set[str]]
) -> list[float]:
    """Посчитать оценки BM25 по статистике, общей для запросов вопроса."""
    frequencies: list[Counter[str]] = []
    document_frequencies: Counter[str] = Counter()
    lengths: list[int] = []
    for fragment in index:
        counts = Counter(tokenize(fragment.text))
        frequencies.append(counts)
        lengths.append(counts.total())
        document_frequencies.update(counts.keys())

    total = len(index)
    average_length = sum(lengths) / total if total else 0.0
    if not average_length:
        return [0.0] * total

    relevant_terms = set().union(*query_terms)
    idf = {
        term: math.log1p(
            (total - document_frequencies[term] + 0.5)
            / (document_frequencies[term] + 0.5)
        )
        for term in relevant_terms
        if term in document_frequencies
    }
    length_norms = [
        BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
        for length in lengths
    ]

    scores: list[float] = []
    for position, counts in enumerate(frequencies):
        length_norm = length_norms[position]
        best = 0.0
        for terms in query_terms:
            matched = sorted(terms & counts.keys())
            contributions = [
                idf[term]
                * counts[term]
                * (BM25_K1 + 1)
                / (counts[term] + length_norm)
                for term in matched
            ]
            best = max(best, math.fsum(contributions))
        scores.append(best)
    return scores


def search(
    index: Sequence[Fragment],
    queries: Sequence[str],
    retrieval: Retrieval = "simple",
) -> list[FoundFragment]:
    """Найти фрагменты по нескольким запросам.

    Для `simple` оценка — число разных общих групп слов с одним запросом.
    Для `bm25` и `bm25-chunks` оценка считается по статистике индекса,
    общей для всех запросов одного вопроса. При нескольких запросах берётся максимум.
    Возвращаются все положительные результаты по убыванию оценки, при
    равенстве — в порядке индекса.
    """
    if not index or not queries:
        return []
    query_terms = [token_set(query) for query in queries]
    query_terms = [terms for terms in query_terms if terms]
    if not query_terms:
        return []
    scores: Sequence[int | float]
    if retrieval == "simple":
        scores = _simple_scores(index, query_terms)
    elif retrieval in ("bm25", "bm25-chunks"):
        scores = _bm25_scores(index, query_terms)
    else:
        raise ValueError(f"Неизвестный режим поиска: {retrieval}")

    merged: dict[tuple[str, int], tuple[int | float, int, Fragment]] = {}
    for position, fragment in enumerate(index):
        score = scores[position]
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
