"""Офлайн-проверки переформулировки и объединения выдач — 009-bm25-rewrite."""

from __future__ import annotations

import pytest

from app.indexing.build import Fragment
from app.rag.rewrite import merge_rrf, validate_rewrite
from app.rag.search import FoundFragment


def test_validate_rewrite_boundaries_and_rejections():
    assert validate_rewrite("  новая строка  ", ["вопрос"]) == "новая строка"
    assert validate_rewrite("одна строка\n", ["вопрос"]) == "одна строка"

    assert validate_rewrite("строка\nвторая", ["вопрос"]) is None
    assert validate_rewrite("!!! ???", ["вопрос"]) is None
    assert validate_rewrite("АРХИВ", ["архив"]) is None
    assert validate_rewrite("два слова", ["вопрос", "ДВА СЛОВА"]) is None

    exact = "я" * 256
    assert len(exact.encode("utf-8")) == 512
    assert validate_rewrite(exact, ["вопрос"]) == exact
    over = exact + "a"
    assert len(over.encode("utf-8")) == 513
    assert validate_rewrite(over, ["вопрос"]) is None


def test_merge_rrf_precomputed_scores_merges_and_reads_text_from_index():
    index = [
        Fragment("a.md", 0, "текст a0"),
        Fragment("b.md", 0, "текст b0"),
        Fragment("a.md", 100, "текст a100"),
        Fragment("c.md", 0, "текст c0"),
    ]
    first = [
        FoundFragment("a.md", 0, "чужой текст", 10),
        FoundFragment("a.md", 100, "чужой текст", 9),
        FoundFragment("b.md", 0, "чужой текст", 8),
    ]
    second = [
        FoundFragment("c.md", 0, "чужой текст", 7),
        FoundFragment("a.md", 0, "чужой текст", 6),
        FoundFragment("a.md", 100, "чужой текст", 5),
    ]

    merged = merge_rrf(first, second, index)

    assert [
        (item.file, item.start, item.text) for item in merged
    ] == [
        ("a.md", 0, "текст a0"),
        ("a.md", 100, "текст a100"),
        ("c.md", 0, "текст c0"),
        ("b.md", 0, "текст b0"),
    ]
    assert [item.score for item in merged] == pytest.approx(
        [
            0.03252247488101534,
            0.03200204813108039,
            0.01639344262295082,
            0.015873015873015872,
        ],
        rel=1e-12,
    )
    assert all(item.context_id is None for item in merged)
    assert len(merged) == len({(item.file, item.start) for item in merged})


def test_merge_rrf_cross_ranks_tie_resolves_by_index_order():
    index = [
        Fragment("b.md", 0, "бета"),
        Fragment("a.md", 0, "альфа"),
    ]
    first = [
        FoundFragment("a.md", 0, "альфа", 2),
        FoundFragment("b.md", 0, "бета", 1),
    ]
    second = [
        FoundFragment("b.md", 0, "бета", 3),
        FoundFragment("a.md", 0, "альфа", 2),
    ]

    merged = merge_rrf(first, second, index)

    assert [item.file for item in merged] == ["b.md", "a.md"]
    assert merged[0].score == merged[1].score
    assert merged[0].score == pytest.approx(0.03252247488101534, rel=1e-12)


def test_merge_rrf_empty_lists_and_results_beyond_five():
    index = [Fragment(f"f{position}.md", 0, f"текст {position}") for position in range(7)]
    first = [
        FoundFragment(f"f{position}.md", 0, "старый текст", 10 - position)
        for position in range(7)
    ]

    assert merge_rrf([], [], index) == []

    merged_first = merge_rrf(first, [], index)
    merged_second = merge_rrf([], first, index)
    expected_files = [f"f{position}.md" for position in range(7)]
    expected_scores = [1 / (60 + rank) for rank in range(1, 8)]

    for merged in (merged_first, merged_second):
        assert [item.file for item in merged] == expected_files
        assert [item.score for item in merged] == pytest.approx(
            expected_scores, rel=1e-12
        )
        assert [item.text for item in merged] == [
            f"текст {position}" for position in range(7)
        ]
