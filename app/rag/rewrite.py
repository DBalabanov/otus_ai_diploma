"""Проверка переформулировки и объединение двух выдач по местам (RRF)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace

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


def _idf_weights(index: Sequence[Fragment], terms: set[str]) -> dict[str, float]:
    """Посчитать IDF терминов по индексу, включая отсутствующие с df = 0."""
    total = len(index)
    frequencies: Counter[str] = Counter()
    for fragment in index:
        frequencies.update(token_set(fragment.text) & terms)
    return {
        term: math.log1p(
            (total - frequencies[term] + 0.5) / (frequencies[term] + 0.5)
        )
        for term in terms
    }


def _max_coverage(
    fragment: FoundFragment,
    query_terms: Sequence[set[str]],
    idf: dict[str, float],
) -> float:
    """Максимальная доля веса запроса, найденная в тексте фрагмента."""
    fragment_terms = token_set(fragment.text)
    best = 0.0
    for terms in query_terms:
        if not terms:
            continue
        total = math.fsum(idf[term] for term in sorted(terms))
        if not total:
            continue
        matched = math.fsum(
            idf[term] for term in sorted(terms & fragment_terms)
        )
        share = matched / total
        best = max(best, share)
    return best


def apply_guard(
    merged: Sequence[FoundFragment],
    first: Sequence[FoundFragment],
    second: Sequence[FoundFragment],
    index: Sequence[Fragment],
    original_queries: Sequence[str],
    rewrite: str,
    selected: Collection[tuple[str, int]],
) -> list[FoundFragment]:
    """Поднять потерянного лидера с покрытием строго выше половины."""
    unchanged = list(merged)
    if not merged or not first or not second:
        return unchanged

    first_key = (first[0].file, first[0].start)
    second_key = (second[0].file, second[0].start)
    if first_key == second_key:
        return unchanged
    if first_key in selected or second_key in selected:
        return unchanged

    original_term_sets = [token_set(query) for query in original_queries]
    rewrite_term_sets = [token_set(rewrite)]
    relevant_terms = set().union(*original_term_sets, *rewrite_term_sets)
    if not relevant_terms:
        return unchanged

    idf = _idf_weights(index, relevant_terms)
    first_share = _max_coverage(first[0], original_term_sets, idf)
    second_share = _max_coverage(second[0], rewrite_term_sets, idf)
    if first_share >= second_share:
        winner_key = first_key
        best_share = first_share
    else:
        winner_key = second_key
        best_share = second_share
    if best_share <= 0.5:
        return unchanged

    winner = next(
        (item for item in merged if (item.file, item.start) == winner_key),
        None,
    )
    if winner is None:
        return unchanged
    promoted = replace(winner, score=winner.score + 1, context_id=None)
    rest = [
        item for item in merged if (item.file, item.start) != winner_key
    ]
    return [promoted, *rest]
