"""Проверка переформулировки и объединение двух выдач по местам (RRF)."""

from __future__ import annotations

from collections.abc import Sequence

from app.indexing.build import Fragment
from app.rag.search import FoundFragment, token_set

REWRITE_MAX_BYTES = 512
RRF_K = 60


def validate_rewrite(raw: str, queries: Sequence[str]) -> str | None:
    """Вернуть очищенную строку переформулировки или None, если её пропускать."""
    candidate = raw.strip()
    try:
        encoded = candidate.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(encoded) > REWRITE_MAX_BYTES:
        return None
    if len(candidate.splitlines()) > 1:
        return None
    terms = token_set(candidate)
    if not terms:
        return None
    if any(terms == token_set(query) for query in queries):
        return None
    return candidate


def merge_rrf(
    first: Sequence[FoundFragment],
    second: Sequence[FoundFragment],
    index: Sequence[Fragment],
) -> list[FoundFragment]:
    """Объединить две выдачи по (file, start) с суммой 1 / (60 + место)."""
    scores: dict[tuple[str, int], float] = {}
    for ranked in (first, second):
        for rank, item in enumerate(ranked, start=1):
            key = (item.file, item.start)
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)

    merged: list[FoundFragment] = []
    for fragment in index:
        score = scores.pop((fragment.file, fragment.start), None)
        if score is None:
            continue
        merged.append(
            FoundFragment(
                file=fragment.file,
                start=fragment.start,
                text=fragment.text,
                score=score,
            )
        )
    merged.sort(key=lambda item: -item.score)
    return merged
