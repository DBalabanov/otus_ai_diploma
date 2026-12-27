"""Загрузка корпуса и нарезка документов окнами или по структуре текста.

Индекс — снимок в памяти процесса: файлы читаются целиком при каждом запуске,
текст не нормализуется, фрагменты хранятся вместе с путём от корня корпуса.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from operator import itemgetter
from os import scandir
from pathlib import Path
from typing import get_args

from app.config import Retrieval
from app.indexing import chunks

CHUNK_SIZE = chunks.CHUNK_SIZE
CHUNK_STEP = chunks.CHUNK_STEP

# Журнал uvicorn уже настроен обработчиком в контейнере, поэтому строка об
# индексации видна в `docker compose logs app` при штатных настройках.
LOGGER = logging.getLogger("uvicorn.error")

# Корпус находится рядом с пакетом приложения и не зависит от текущего каталога.
CORPUS_DIR = Path(__file__).resolve().parent.parent.parent / "docs"

SUPPORTED_SUFFIXES = frozenset({".md", ".txt", ".csv", ".json", ".yaml"})

ROOT_MISSING_ERROR = "Корень индексации отсутствует"
ROOT_ERROR = "Корень индексации должен быть обычным каталогом, не ссылкой"
TRAVERSAL_ERROR = "Не удалось обойти каталог"
READ_ERROR = "Не удалось прочитать файл"
DECODE_ERROR = "Файл не является текстом UTF-8"
EMPTY_INDEX_ERROR = "В корпусе не осталось ни одного документа"


class IndexingError(RuntimeError):
    """Индекс не построен: частичный индекс не обслуживается."""


@dataclass(frozen=True)
class Fragment:
    """Дословный срез документа: путь от корня, позиция первого символа и текст."""

    file: str
    start: int
    text: str


def build_index(root: Path, retrieval: Retrieval = "simple") -> list[Fragment]:
    """Прочитать корпус и вернуть фрагменты по пути и позиции.

    Кроме режима `bm25-chunks`, используется прежняя нарезка окнами.
    Любая ошибка обхода, чтения или декодирования, как и пустой результат,
    прерывает построение через IndexingError с указанием пути.
    """
    if retrieval not in get_args(Retrieval):
        raise ValueError(f"Неизвестный режим поиска: {retrieval}")
    started = time.monotonic()
    root = Path(root)
    _check_root(root)

    fragments: list[Fragment] = []
    documents = 0
    for relative_path, path in _document_paths(root):
        text = _read_text(path)
        if not text.strip():
            continue
        documents += 1
        pieces = (
            chunks.structured_windows(relative_path, text)
            if retrieval == "bm25-chunks"
            else chunks.windows(text)
        )
        fragments.extend(
            Fragment(relative_path, start, fragment_text)
            for start, fragment_text in pieces
        )

    if not fragments:
        raise IndexingError(f"{EMPTY_INDEX_ERROR}: {root}")

    elapsed_ms = (time.monotonic() - started) * 1000
    LOGGER.info(
        "Индексация корпуса завершена: корень %s, документов %d, фрагментов %d,"
        " время %.3f мс",
        root,
        documents,
        len(fragments),
        elapsed_ms,
    )
    return fragments


def _check_root(root: Path) -> None:
    if not root.exists():
        raise IndexingError(f"{ROOT_MISSING_ERROR}: {root}")
    if root.is_symlink() or not root.is_dir():
        raise IndexingError(f"{ROOT_ERROR}: {root}")


def _document_paths(root: Path) -> list[tuple[str, Path]]:
    """Собрать обычные файлы поддерживаемых расширений, пропуская ссылки и спецфайлы."""
    found: list[tuple[str, Path]] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with scandir(directory) as entries:
                children = sorted(entry.name for entry in entries)
        except OSError as error:
            raise IndexingError(
                f"{TRAVERSAL_ERROR}: {directory} ({_detail(error)})"
            ) from None
        for name in children:
            path = directory / name
            if path.is_symlink():
                continue
            if path.is_dir():
                pending.append(path)
            elif path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                found.append((path.relative_to(root).as_posix(), path))
    found.sort(key=itemgetter(0))
    return found


def _read_text(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise IndexingError(f"{READ_ERROR}: {path} ({_detail(error)})") from None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise IndexingError(f"{DECODE_ERROR}: {path}") from None


def _detail(error: OSError) -> str:
    return error.strerror or str(error)
