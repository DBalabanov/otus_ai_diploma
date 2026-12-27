"""Структурная нарезка документов для режима bm25-chunks.

Текст не нормализуется: блоки, абзацы и строки задаются только смещениями
в исходном документе. Правила распознавания синтаксис не проверяют.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

CHUNK_SIZE = 1200
CHUNK_STEP = 1000

_MARKDOWN_HEADING_RE = re.compile(r"#{1,6}[ \t]")
_JSON_KEY_RE = re.compile(r'"(?:[^"\\]|\\.)*"[ \t]*:')
_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n]")

Span = tuple[int, int]


def windows(text: str) -> Iterator[tuple[int, str]]:
    """Нарезать текст окнами от начала: без лишнего хвоста и пустых срезов."""
    start = 0
    while True:
        yield start, text[start : start + CHUNK_SIZE]
        if start + CHUNK_SIZE >= len(text):
            return
        start += CHUNK_STEP


def structured_windows(relative_path: str, text: str) -> Iterator[tuple[int, str]]:
    """Вернуть дословные фрагменты по правилам формата и укладки."""
    suffix = Path(relative_path).suffix.lower()
    blocks = _blocks(suffix, text)
    fragment_start: int | None = None
    fragment_end = 0
    for unit_start, unit_end, overlong in _units(text, blocks):
        if overlong:
            if fragment_start is not None:
                yield fragment_start, text[fragment_start:fragment_end]
                fragment_start = None
            line = text[unit_start:unit_end]
            for offset, chunk in windows(line):
                yield unit_start + offset, chunk
            continue
        if fragment_start is None:
            fragment_start, fragment_end = unit_start, unit_end
        elif unit_end - fragment_start <= CHUNK_SIZE:
            fragment_end = unit_end
        else:
            yield fragment_start, text[fragment_start:fragment_end]
            fragment_start, fragment_end = unit_start, unit_end
    if fragment_start is not None:
        yield fragment_start, text[fragment_start:fragment_end]


def _units(text: str, blocks: list[Span]) -> Iterator[tuple[int, int, bool]]:
    for block_start, block_end in blocks:
        block_length = block_end - block_start
        if block_length <= CHUNK_SIZE:
            yield block_start, block_end, False
            continue
        block_text = text[block_start:block_end]
        for para_start, para_end in _txt_blocks(block_text):
            para_length = para_end - para_start
            if para_length <= CHUNK_SIZE:
                yield (
                    block_start + para_start,
                    block_start + para_end,
                    False,
                )
                continue
            para_text = block_text[para_start:para_end]
            for line_start, line_end in _lines(para_text):
                unit_start = block_start + para_start + line_start
                unit_end = block_start + para_start + line_end
                yield unit_start, unit_end, line_end - line_start > CHUNK_SIZE


def _blocks(suffix: str, text: str) -> list[Span]:
    lines = _lines(text)
    if suffix == ".csv":
        return lines
    if suffix == ".md":
        marks = _markdown_marks(text, lines)
    elif suffix == ".yaml":
        marks = _yaml_marks(text, lines)
    elif suffix == ".json":
        marks = _json_marks(text, lines)
    else:
        marks = []
    if not marks:
        return _txt_blocks(text)
    return _marked_blocks(text, marks)


def _marked_blocks(text: str, marks: list[int]) -> list[Span]:
    blocks: list[Span] = []
    if marks[0] > 0:
        blocks.append((0, marks[0]))
    for index, start in enumerate(marks):
        end = marks[index + 1] if index + 1 < len(marks) else len(text)
        blocks.append((start, end))
    return blocks


def _txt_blocks(text: str) -> list[Span]:
    blocks: list[Span] = []
    block_start = 0
    separator_seen = False
    for start, end in _lines(text):
        body = _body(text[start:end])
        if not body.strip():
            separator_seen = True
            continue
        if separator_seen and start > block_start:
            blocks.append((block_start, start))
            block_start = start
        separator_seen = False
    blocks.append((block_start, len(text)))
    return blocks


def _lines(text: str) -> list[Span]:
    lines: list[Span] = []
    start = 0
    for match in _LINE_BREAK_RE.finditer(text):
        end = match.end()
        lines.append((start, end))
        start = end
    if start < len(text):
        lines.append((start, len(text)))
    return lines


def _body(line: str) -> str:
    return line.removesuffix("\n").removesuffix("\r")


def _markdown_marks(text: str, lines: list[Span]) -> list[int]:
    marks: list[int] = []
    for start, end in lines:
        if _MARKDOWN_HEADING_RE.match(_body(text[start:end])):
            marks.append(start)
    return marks


def _yaml_marks(text: str, lines: list[Span]) -> list[int]:
    candidates: list[tuple[int, int]] = []
    for start, end in lines:
        body = _body(text[start:end])
        indent = len(body) - len(body.lstrip(" \t"))
        rest = body[indent:]
        if rest.startswith("-") and (len(rest) == 1 or rest[1].isspace()):
            candidates.append((start, indent))
    if not candidates:
        return []
    min_indent = min(indent for _, indent in candidates)
    return [start for start, indent in candidates if indent == min_indent]


def _json_marks(text: str, lines: list[Span]) -> list[int]:
    first_indent: int | None = None
    root_seen = False
    for start, end in lines:
        body = _body(text[start:end])
        if not body.strip(" \t"):
            continue
        if not root_seen:
            if body.strip(" \t") != "{":
                return []
            root_seen = True
            continue
        first_indent = _json_key_indent(body)
        if first_indent is None:
            return []
        break
    if first_indent is None:
        return []
    marks: list[int] = []
    for start, end in lines:
        body = _body(text[start:end])
        if _json_key_indent(body) == first_indent:
            marks.append(start)
    return marks


def _json_key_indent(body: str) -> int | None:
    indent = len(body) - len(body.lstrip(" \t"))
    if _JSON_KEY_RE.match(body[indent:]):
        return indent
    return None
