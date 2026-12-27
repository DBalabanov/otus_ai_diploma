"""Офлайн-проверки структурной нарезки bm25-chunks — 008-bm25-chunks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.indexing.build import CHUNK_SIZE, Fragment, build_index


def make_corpus(root: Path, documents: dict[str, str]) -> Path:
    for name, content in documents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
    root.mkdir(parents=True, exist_ok=True)
    return root


def grouped(fragments: list[Fragment]) -> dict[str, list[Fragment]]:
    result: dict[str, list[Fragment]] = {}
    for fragment in fragments:
        result.setdefault(fragment.file, []).append(fragment)
    return result


def restored(fragments: list[Fragment]) -> str:
    assert fragments, "Список фрагментов не пуст"
    merged = fragments[0].text
    for fragment in fragments[1:]:
        tail = merged[fragment.start :]
        assert fragment.text.startswith(tail), "Перекрытие совпадает с текстом"
        merged += fragment.text[len(tail) :]
    return merged


def assert_document(fragments: list[Fragment], documents: dict[str, str]) -> None:
    by_file = grouped(fragments)
    assert set(by_file) == set(documents)
    for name, content in documents.items():
        items = by_file[name]
        starts = [fragment.start for fragment in items]
        assert starts == sorted(starts)
        assert len(starts) == len(set(starts)), "Позиции строго возрастают"
        assert all(fragment.text for fragment in items)
        assert all(len(fragment.text) <= CHUNK_SIZE for fragment in items)
        assert restored(items) == content
        assert restored(items).encode("utf-8") == content.encode("utf-8")


def spans(fragments: list[Fragment]) -> list[tuple[int, int]]:
    return [
        (fragment.start, fragment.start + len(fragment.text)) for fragment in fragments
    ]


@pytest.mark.parametrize("terminator", ["\n", "\r", "\r\n"])
def test_csv_lines_are_units_and_old_modes_keep_windows(tmp_path, terminator):
    first = "а" * (700 - len(terminator)) + terminator
    second = "б" * (600 - len(terminator)) + terminator
    third = "в" * (300 - len(terminator)) + terminator
    text = first + second + third
    assert [len(first), len(second), len(third)] == [700, 600, 300]
    corpus = make_corpus(tmp_path / "docs", {"table.csv": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, first),
        (700, second + third),
    ]
    assert_document(fragments, {"table.csv": text})
    old = [(0, text[:1200]), (1000, text[1000:1600])]
    for mode in ("simple", "bm25"):
        previous = build_index(corpus, retrieval=mode)
        assert [(fragment.start, fragment.text) for fragment in previous] == old
    assert build_index(corpus) == build_index(corpus, retrieval="simple")


def test_markdown_sections_stay_whole_and_pack_together(tmp_path):
    section_a = "# Первый\n" + "а" * 890 + "\n"
    section_b = "### Второй\n" + "б" * 480 + "\n"
    section_c = "###### Третий\n" + "в" * 280 + "\n"
    text = section_a + section_b + section_c
    assert len(section_a) <= CHUNK_SIZE
    assert len(section_a) + len(section_b) > CHUNK_SIZE
    assert len(section_b) + len(section_c) <= CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"guide.md": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, section_a),
        (len(section_a), section_b + section_c),
    ]
    assert fragments[1].text.startswith("### Второй"), "Заголовок не оторван"
    assert_document(fragments, {"guide.md": text})


def test_markdown_preamble_is_separate_block(tmp_path):
    preamble = "Преамбула без заголовка\n" + "п" * 700 + "\n"
    section = "# Раздел\n" + "р" * 480 + "\n"
    text = preamble + section
    assert len(preamble) <= CHUNK_SIZE
    assert len(preamble) + len(section) > CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"guide.md": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, preamble),
        (len(preamble), section),
    ]
    assert_document(fragments, {"guide.md": text})


def test_malformed_yaml_marker_bounds_element_despite_open_bracket(tmp_path):
    preamble = "ключ: значение\n" + "п" * 1084 + "\n"
    first_line = "- [незакрыто\n"
    nested = "  - вложенный маркер\n"
    continuation = "  продолжение: " + "т" * 300 + "\n"
    element = first_line + nested + continuation
    text = preamble + element
    assert len(preamble) + len(first_line) <= CHUNK_SIZE
    assert len(element) <= CHUNK_SIZE
    assert len(preamble) + len(element) > CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"broken.yaml": text})
    txt_corpus = make_corpus(tmp_path / "txt_docs", {"broken.txt": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")
    plain_fragments = build_index(txt_corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, preamble),
        (len(preamble), element),
    ]
    assert fragments[1].text.startswith("- [незакрыто")
    assert spans(plain_fragments) != spans(fragments), "Правило YAML меняет границы"
    assert_document(fragments, {"broken.yaml": text})


def test_yaml_marks_only_minimum_indent_items(tmp_path):
    item_one = (
        "- имя: один\n"
        + "  описание: "
        + "а" * 600
        + "\n"
        + "  вложенное:\n"
        + "    - вложенный\n"
        + "    - ещё вложенный\n"
    )
    item_two = "- имя: два\n" + "  описание: " + "б" * 600 + "\n"
    text = item_one + item_two
    assert len(item_one) + len(item_two) > CHUNK_SIZE
    assert len(item_one) <= CHUNK_SIZE
    assert len(item_two) <= CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"list.yaml": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, item_one),
        (len(item_one), item_two),
    ]
    assert_document(fragments, {"list.yaml": text})


def test_json_object_marks_only_fields_at_first_indent(tmp_path):
    header = "{\n"
    first = '  "первый": "' + "а" * 680 + '",\n'
    second_open = '  "второй": {\n'
    nested = '    "вложенный": "' + "б" * 560 + '",\n'
    nested_other = '    "ещё": "' + "в" * 40 + '"\n'
    second_close = "  },\n"
    third = '  "третий": "' + "г" * 200 + '"\n'
    closing = "}\n"
    prefix = header + first
    second = second_open + nested + nested_other + second_close
    last = third + closing
    text = prefix + second + last
    assert len(prefix) + len(second) > CHUNK_SIZE
    assert len(second) + len(last) <= CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"data.json": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, prefix),
        (len(prefix), second + last),
    ]
    assert fragments[1].text.startswith('  "второй"')
    assert_document(fragments, {"data.json": text})


def test_json_invalid_value_still_uses_recognizable_fields(tmp_path):
    first = '  "первый": "' + "а" * 700 + '",\n'
    second = '  "второй": [незакрыто\n' + "    " + "б" * 500 + "\n"
    text = "{\n" + first + second
    assert len("{\n" + first) + len(second) > CHUNK_SIZE
    assert len("{\n" + first) <= CHUNK_SIZE
    assert len(second) <= CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"broken.json": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, "{\n" + first),
        (len("{\n" + first), second),
    ]
    assert fragments[1].text.startswith('  "второй":')
    assert_document(fragments, {"broken.json": text})


def test_json_root_array_matches_txt_and_rejects_nested_keys(tmp_path):
    text = (
        json.dumps(
            [{"a": "а" * 700, "b": ["б" * 600]}],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    key_line = '    "b": [\n'
    value_start = text.index('      "б')
    assert text.index(key_line) < value_start
    corpus = make_corpus(tmp_path / "docs", {"array.json": text, "array.txt": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")
    by_file = grouped(fragments)

    assert spans(by_file["array.json"]) == spans(by_file["array.txt"])
    assert [fragment.text for fragment in by_file["array.json"]] == [
        fragment.text for fragment in by_file["array.txt"]
    ]
    assert by_file["array.json"][0].text.endswith(key_line)
    assert by_file["array.json"][1].start == value_start
    assert by_file["array.json"][1].start != text.index(key_line)
    assert_document(fragments, {"array.json": text, "array.txt": text})


def test_txt_paragraphs_keep_separators_and_pack_greedily(tmp_path):
    first_body = "а" * 690
    second_body = "б" * 590
    third_body = "в" * 290
    first = first_body + "\n\n"
    second = second_body + "\n \t\n"
    third = third_body + "\n"
    text = first + second + third
    assert len(first) + len(second) > CHUNK_SIZE
    assert len(second) + len(third) <= CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"notes.txt": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, first),
        (len(first), second + third),
    ]
    assert fragments[0].text.endswith("\n\n"), "Разделители остаются слева"
    assert fragments[1].text.startswith(second_body + "\n \t\n")
    assert_document(fragments, {"notes.txt": text})


def test_missing_markers_fall_back_to_txt_paragraphs(tmp_path):
    first = "первый абзац " + "а" * 600 + "\n\n"
    second = "второй абзац " + "б" * 600 + "\n"
    text = first + second
    documents = {
        "doc.md": text,
        "doc.yaml": text,
        "doc.json": text,
        "doc.txt": text,
    }
    corpus = make_corpus(tmp_path / "docs", documents)

    fragments = build_index(corpus, retrieval="bm25-chunks")
    by_file = grouped(fragments)

    for name in ("doc.md", "doc.yaml", "doc.json"):
        assert spans(by_file[name]) == spans(by_file["doc.txt"])
    assert spans(by_file["doc.txt"]) == [
        (0, len(first)),
        (len(first), len(text)),
    ]
    assert_document(fragments, documents)


def test_overlong_single_line_uses_exact_windows(tmp_path):
    text = "л" * 2201
    corpus = make_corpus(tmp_path / "docs", {"line.txt": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, text[0:1200]),
        (1000, text[1000:2200]),
        (2000, text[2000:2201]),
    ]
    assert_document(fragments, {"line.txt": text})


def test_overlong_line_in_middle_does_not_capture_neighbors(tmp_path):
    head = "начало\n"
    long_line = "л" * 2200 + "\n"
    tail = "хвост\n"
    text = head + long_line + tail
    line_start = len(head)
    assert len(long_line) == 2201
    corpus = make_corpus(tmp_path / "docs", {"table.csv": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, head),
        (line_start, long_line[0:1200]),
        (line_start + 1000, long_line[1000:2200]),
        (line_start + 2000, long_line[2000:2201]),
        (line_start + len(long_line), tail),
    ]
    assert_document(fragments, {"table.csv": text})


def test_long_blocks_split_to_paragraphs_and_then_lines(tmp_path):
    heading = "# Раздел\n"
    first_line = "а" * 700 + "\n"
    second_line = "б" * 700 + "\n"
    paragraph_text = heading + first_line + "\n" + second_line
    line_text = heading + first_line + second_line
    corpus = make_corpus(
        tmp_path / "docs",
        {"paragraphs.md": paragraph_text, "lines.md": line_text},
    )

    fragments = build_index(corpus, retrieval="bm25-chunks")
    by_file = grouped(fragments)

    paragraph_first = heading + first_line + "\n"
    assert [
        (fragment.start, fragment.text) for fragment in by_file["paragraphs.md"]
    ] == [
        (0, paragraph_first),
        (len(paragraph_first), second_line),
    ]
    assert [(fragment.start, fragment.text) for fragment in by_file["lines.md"]] == [
        (0, heading + first_line),
        (len(heading + first_line), second_line),
    ]
    assert_document(
        fragments,
        {"paragraphs.md": paragraph_text, "lines.md": line_text},
    )


def test_crlf_and_uppercase_markdown_keep_original_bytes(tmp_path):
    first = "# Первый\r\n" + "а" * 800 + "\r\n"
    second = "## Второй\r\n" + "б" * 400 + "\r\n"
    text = first + second
    assert len(first) <= CHUNK_SIZE
    assert len(first) + len(second) > CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"GUIDE.MD": text})

    fragments = build_index(corpus, retrieval="bm25-chunks")

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (0, first),
        (len(first), second),
    ]
    assert "\r\n" in fragments[0].text
    assert fragments[1].text.startswith("## Второй\r\n")
    assert_document(fragments, {"GUIDE.MD": text})


@pytest.mark.parametrize("suffix", [".md", ".txt", ".csv", ".yaml", ".json"])
def test_suffix_case_is_ignored(tmp_path, suffix):
    text = "я" * 1300
    lower = make_corpus(tmp_path / "lower", {f"doc{suffix.lower()}": text})
    upper = make_corpus(tmp_path / "upper", {f"doc{suffix.upper()}": text})

    lower_fragments = build_index(lower, retrieval="bm25-chunks")
    upper_fragments = build_index(upper, retrieval="bm25-chunks")

    assert spans(lower_fragments) == spans(upper_fragments)
    assert [fragment.text for fragment in lower_fragments] == [
        fragment.text for fragment in upper_fragments
    ]


def test_short_documents_edges_and_exact_limit_are_verbatim(tmp_path):
    edges = {
        "a.md": "  # не заголовок\r\n\r\nтекст  \nбез перевода",
        "b.yaml": "- [незакрыто\n  продолжение  \n\n",
        "c.json": '[\n  {"ключ": "значение"}  \n',
        "d.csv": "# комментарий  \nкод,значение\n1,2",
        "e.txt": "  первый\tабзац  \n\n  второй\n",
    }
    limit_text = "# " + "ж" * 1198
    assert len(limit_text) == CHUNK_SIZE
    documents = {**edges, "limit.md": limit_text, "blank.txt": " \t\n  "}
    corpus = make_corpus(tmp_path / "docs", documents)

    fragments = build_index(corpus, retrieval="bm25-chunks")
    by_file = grouped(fragments)

    expected = {**edges, "limit.md": limit_text}
    assert set(by_file) == set(expected)
    for name, content in expected.items():
        assert [(fragment.start, fragment.text) for fragment in by_file[name]] == [
            (0, content)
        ]
    assert_document(fragments, expected)


def test_structured_index_is_reproducible(tmp_path):
    lines = "".join(f"{index:03d}," + "а" * 300 + "\n" for index in range(5))
    markdown = "# A\n" + "б" * 900 + "\n# B\n" + "в" * 500 + "\n"
    corpus = make_corpus(tmp_path / "docs", {"table.csv": lines, "guide.md": markdown})

    first = build_index(corpus, retrieval="bm25-chunks")
    second = build_index(corpus, retrieval="bm25-chunks")

    assert first == second
    assert_document(first, {"table.csv": lines, "guide.md": markdown})
