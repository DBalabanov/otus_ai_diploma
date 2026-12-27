"""Офлайн-проверки ранжирования BM25 — 007-bm25."""

from __future__ import annotations

from collections import Counter

import pytest

import app.rag.search as search_module
from app.indexing.build import Fragment
from app.rag.search import search


def test_bm25_precomputed_scores_and_rarity_order():
    index = [
        Fragment("a-archive.md", 0, "архив"),
        Fragment("b-archive.md", 0, "архив"),
        Fragment("c-comet.md", 0, "комета"),
    ]

    found = search(index, ["архив комета"], retrieval="bm25")

    assert [(item.file, item.start) for item in found] == [
        ("c-comet.md", 0),
        ("a-archive.md", 0),
        ("b-archive.md", 0),
    ]
    assert [item.score for item in found] == pytest.approx(
        [0.9808292530117263, 0.47000362924573563, 0.47000362924573563],
        rel=1e-9,
    )
    assert all(item.context_id is None for item in found)


def test_bm25_saturates_tf_and_ignores_repeated_query_terms():
    index = [
        Fragment("many.md", 0, "слово слово слово слово"),
        Fragment("one.md", 0, "слово шум шум шум"),
    ]

    found = search(index, ["слово"], retrieval="bm25")
    repeated = search(index, ["слово СЛОВО слово"], retrieval="bm25")

    assert [item.file for item in found] == ["many.md", "one.md"]
    assert [item.score for item in found] == pytest.approx(
        [0.3085441730359232, 0.1823215567939546], rel=1e-9
    )
    assert found[0].score < 4 * found[1].score, "Вклад tf растёт с насыщением"
    assert [item.score for item in repeated] == pytest.approx(
        [item.score for item in found]
    )


def test_bm25_normalizes_by_fragment_length():
    index = [
        Fragment("short.md", 0, "слово"),
        Fragment("long.md", 0, "слово шум шум шум шум"),
    ]

    found = search(index, ["слово"], retrieval="bm25")

    assert [item.file for item in found] == ["short.md", "long.md"]
    assert [item.score for item in found] == pytest.approx(
        [0.2506921405916876, 0.14325265176667865], rel=1e-9
    )


def test_bm25_reuses_tokenization_and_ignores_file_paths():
    index = [
        Fragment("unique.md", 0, "Ёлка-ёж_123"),
        Fragment("other.md", 0, "совсем другой текст"),
    ]

    found = search(index, ["ЕЛКА ЕЖ 123"], retrieval="bm25")

    assert [item.file for item in found] == ["unique.md"]
    assert [item.score for item in found] == pytest.approx(
        [2.0794415416798357], rel=1e-9
    )
    assert search(index, ["unique посторонний"], retrieval="bm25") == []


def test_bm25_handles_empty_and_tokenless_inputs_without_division():
    fragment = Fragment("a.md", 0, "архив")
    assert search([], ["архив"], retrieval="bm25") == []
    assert search([fragment], [], retrieval="bm25") == []
    assert search([fragment], ["!!! ??? ..."], retrieval="bm25") == []
    assert search([fragment], ["комета"], retrieval="bm25") == []

    punctuation = [
        Fragment("punct.md", 0, "!!! ??? ..."),
        Fragment("empty.md", 0, ""),
    ]
    assert search(punctuation, ["архив"], retrieval="bm25") == []
    assert search(punctuation, ["архив комета"], retrieval="bm25") == []
    assert search(punctuation, ["!!! ???"], retrieval="bm25") == []


def test_bm25_term_in_single_fragment_and_in_all_fragments_stays_positive():
    single = search(
        [Fragment("only.md", 0, "архив")], ["архив"], retrieval="bm25"
    )
    every = search(
        [Fragment("a.md", 0, "архив"), Fragment("b.md", 0, "архив")],
        ["архив"],
        retrieval="bm25",
    )

    assert len(single) == 1
    assert single[0].score == pytest.approx(0.28768207245178085, rel=1e-9)
    assert [item.file for item in every] == ["a.md", "b.md"]
    assert [item.score for item in every] == pytest.approx(
        [0.1823215567939546, 0.1823215567939546], rel=1e-9
    )
    assert all(item.score > 0 for item in [*single, *every])


def test_bm25_counts_tokenless_fragments_in_index_statistics():
    index = [
        Fragment("a.md", 0, "архив"),
        Fragment("punct.md", 0, "!!! ???"),
        Fragment("c.md", 0, "комета"),
    ]

    found = search(index, ["архив"], retrieval="bm25")

    assert [item.file for item in found] == ["a.md"]
    assert [item.score for item in found] == pytest.approx(
        [0.8142733421229427], rel=1e-9
    )


def test_bm25_multiple_queries_max_merge_ties_and_single_statistics(
    monkeypatch,
):
    index = [
        Fragment("a.md", 0, "альфа"),
        Fragment("a.md", 0, "альфа"),
        Fragment("b.md", 0, "бета гамма"),
        Fragment("c.md", 0, "альфа бета"),
        Fragment("d.md", 0, "дельта"),
    ]
    fragment_texts = {fragment.text for fragment in index}
    per_question = Counter(fragment.text for fragment in index)
    tokenized: list[str] = []
    original = search_module.tokenize

    def counting_tokenize(text):
        tokenized.append(text)
        return original(text)

    monkeypatch.setattr(search_module, "tokenize", counting_tokenize)

    found = search(index, ["АЛЬФА", "БЕТА ГАММА", "!!?"], retrieval="bm25")

    assert Counter(
        text for text in tokenized if text in fragment_texts
    ) == per_question, "Каждый фрагмент разбирается один раз на вопрос"
    assert [(item.file, item.start) for item in found] == [
        ("b.md", 0),
        ("c.md", 0),
        ("a.md", 0),
    ]
    assert [item.score for item in found] == pytest.approx(
        [1.9243730230108498, 0.7448739533287326, 0.6103342728884841],
        rel=1e-9,
    )
    assert len(found) == len({(item.file, item.start) for item in found})

    repeated = search(index, ["АЛЬФА", "БЕТА ГАММА", "!!?"], retrieval="bm25")
    assert Counter(
        text for text in tokenized if text in fragment_texts
    ) == per_question + per_question, "Повторный вызов не использует кэш"
    assert [item.score for item in repeated] == pytest.approx(
        [item.score for item in found]
    )

    changed_index = [
        Fragment("a.md", 0, "альфа"),
        Fragment("b.md", 0, "альфа"),
    ]
    tokenized.clear()
    changed = search(changed_index, ["АЛЬФА"], retrieval="bm25")
    assert Counter(
        text for text in tokenized if text in fragment_texts
    ) == Counter(fragment.text for fragment in changed_index)
    assert [item.file for item in changed] == ["a.md", "b.md"]
    assert [item.score for item in changed] == pytest.approx(
        [0.1823215567939546, 0.1823215567939546], rel=1e-9
    )


def test_bm25_tie_keeps_index_order():
    index = [
        Fragment("a.md", 0, "архив"),
        Fragment("b.md", 0, "архив"),
        Fragment("c.md", 0, "архив"),
    ]

    found = search(index, ["архив"], retrieval="bm25")

    assert [item.file for item in found] == ["a.md", "b.md", "c.md"]
    assert [item.score for item in found] == pytest.approx(
        [0.13353139262452257, 0.13353139262452257, 0.13353139262452257],
        rel=1e-9,
    )


def test_bm25_sum_is_independent_of_query_term_order():
    index = [
        Fragment("a.md", 0, "альфа бета гамма"),
        Fragment("b.md", 0, "дельта"),
    ]

    first = search(index, ["альфа бета гамма"], retrieval="bm25")
    reordered = search(index, ["гамма бета альфа"], retrieval="bm25")
    repeated = search(index, ["бета альфа гамма альфа"], retrieval="bm25")

    assert [item.score for item in first] == [item.score for item in reordered]
    assert [item.score for item in first] == [item.score for item in repeated]


def test_bm25_chunks_matches_bm25_on_same_fragments():
    index = [
        Fragment("a.md", 0, "архив кошка кошка"),
        Fragment("a.md", 1000, "архив"),
        Fragment("b.md", 0, "комета обсерватория"),
        Fragment("c.md", 0, "ёжик"),
    ]
    queries = ["архив кошка", "комета", "ЕЖИК обсерватория", "!!?"]

    bm25 = search(index, queries, retrieval="bm25")
    chunks = search(index, queries, retrieval="bm25-chunks")

    assert bm25
    assert chunks == bm25


def test_bm25_chunks_counts_fragment_statistics_once(monkeypatch):
    index = [
        Fragment("a.md", 0, "архив кошка"),
        Fragment("b.md", 0, "архив комета"),
    ]
    fragment_texts = {fragment.text for fragment in index}
    tokenized: list[str] = []
    original = search_module.tokenize

    def counting_tokenize(text):
        tokenized.append(text)
        return original(text)

    monkeypatch.setattr(search_module, "tokenize", counting_tokenize)

    found = search(index, ["архив", "комета"], retrieval="bm25-chunks")

    assert Counter(
        text for text in tokenized if text in fragment_texts
    ) == Counter(fragment.text for fragment in index)
    assert [item.file for item in found] == ["b.md", "a.md"]
