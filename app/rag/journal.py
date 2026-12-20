"""Запись принятых вопросов в локальный журнал JSONL."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JOURNAL_PATH = PROJECT_ROOT / "logs" / "queries.jsonl"

_LOCK = threading.Lock()
# Эти символы не экранируются json.dumps, но разрывают строку в str.splitlines().
_LINE_SEPARATORS = {
    "\u0085": "\\u0085",
    "\u2028": "\\u2028",
    "\u2029": "\\u2029",
}


def serialize_entry(entry: dict[str, Any]) -> str:
    """Сериализовать запись в одну строку, читаемую через splitlines()."""
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    for char, escaped in _LINE_SEPARATORS.items():
        line = line.replace(char, escaped)
    return line


def write_entry(entry: dict[str, Any], path: Path | None = None) -> None:
    """Дописать строку в конец журнала, не смешивая одновременные записи."""
    target = Path(path) if path is not None else JOURNAL_PATH
    line = serialize_entry(entry)
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"{line}\n")
            file.flush()
