"""Офлайн-проверки защиты лидера после RRF — 011-bm25-guard."""

from __future__ import annotations

import pytest

from app.indexing.build import Fragment
from app.rag.rewrite import apply_guard, merge_rrf
from app.rag.search import FoundFragment

INDEX = [
    Fragment("alpha.md", 0, "альфа"),
    Fragment("beta.md", 0, "бета"),
    Fragment("common1.md", 0, "общий"),
    Fragment("common2.md", 0, "общий"),
]


def _found(index: list[Fragment], names: list[str]) -> list[FoundFragment]:
    texts = {fragment.file: fragment.text for fragment in index}
    return [
        FoundFragment(name, 0, texts[name], len(names) - position)
        for position, name in enumerate(names)
    ]


def _guard(
    index: list[Fragment],
    first_names: list[str],
    second_names: list[str],
    original_queries: list[str],
    rewrite: str,
    selected: set[str] | None = None,
) -> tuple[list[FoundFragment], list[FoundFragment]]:
    first = _found(index, first_names)
    second = _found(index, second_names)
    merged = merge_rrf(first, second, index)
    result = apply_guard(
        merged,
        first,
        second,
        index,
        original_queries,
        rewrite,
        {(name, 0) for name in (selected or set())},
    )
    return merged, result


def test_guard_promotes_original_on_tie_and_preserves_other_scores():
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md", "common2.md"],
        ["beta.md", "common1.md", "common2.md"],
        ["альфа общий"],
        "бета общий",
    )

    assert [item.file for item in merged] == [
        "common1.md",
        "common2.md",
        "alpha.md",
        "beta.md",
    ]
    assert [item.file for item in result] == [
        "alpha.md",
        "common1.md",
        "common2.md",
        "beta.md",
    ]
    assert result[0].score == pytest.approx(merged[2].score + 1, rel=1e-12)
    assert [(item.file, item.score) for item in result[1:]] == [
        ("common1.md", merged[0].score),
        ("common2.md", merged[1].score),
        ("beta.md", merged[3].score),
    ]
    assert len(result) == len({(item.file, item.start) for item in result})
    assert all(item.context_id is None for item in result)


def test_guard_promotes_rewrite_leader_when_strictly_better():
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md", "common2.md"],
        ["beta.md", "common1.md", "common2.md"],
        ["альфа общий"],
        "бета",
    )

    assert [item.file for item in result] == [
        "beta.md",
        "common1.md",
        "common2.md",
        "alpha.md",
    ]
    assert result[0].score == pytest.approx(merged[3].score + 1, rel=1e-12)
    assert [item.score for item in result[1:]] == [
        merged[0].score,
        merged[1].score,
        merged[2].score,
    ]


@pytest.mark.parametrize(
    ("original_queries", "rewrite"),
    [
        (["альфа бета"], "бета альфа"),
        (["АЛЬФА альфа Альфа БЕТА"], "бета бета альфа"),
    ],
)
def test_guard_requires_strictly_more_than_half_and_counts_unique_terms(
    original_queries, rewrite
):
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md", "common2.md"],
        ["beta.md", "common1.md", "common2.md"],
        original_queries,
        rewrite,
    )

    assert result == merged


@pytest.mark.parametrize(
    ("original_queries", "rewrite"),
    [
        (["альфа отсутствующее"], "бета отсутствующее"),
        (["!!! ???"], "!!!"),
        ([""], ""),
    ],
)
def test_guard_counts_absent_terms_and_empty_queries_as_zero(
    original_queries, rewrite
):
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md", "common2.md"],
        ["beta.md", "common1.md", "common2.md"],
        original_queries,
        rewrite,
    )

    assert result == merged


def test_guard_uses_max_coverage_over_separate_original_queries():
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md", "common2.md"],
        ["beta.md", "common1.md", "common2.md"],
        ["альфа", "бета общий отсутствующее"],
        "бета",
    )

    assert result[0].file == "alpha.md"
    assert result[0].score == pytest.approx(merged[2].score + 1, rel=1e-12)


def test_guard_no_change_for_same_or_selected_leaders_and_empty_lists():
    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md"],
        ["alpha.md", "beta.md"],
        ["альфа"],
        "альфа",
    )
    assert result == merged

    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md"],
        ["beta.md", "common1.md"],
        ["альфа"],
        "бета",
        selected={"alpha.md"},
    )
    assert result == merged

    merged, result = _guard(
        INDEX,
        ["alpha.md", "common1.md"],
        ["beta.md", "common1.md"],
        ["альфа"],
        "бета",
        selected={"beta.md"},
    )
    assert result == merged

    for first_names, second_names in (
        ([], ["beta.md"]),
        (["alpha.md"], []),
        ([], []),
    ):
        merged, result = _guard(
            INDEX, first_names, second_names, ["альфа"], "бета"
        )
        assert result == merged
