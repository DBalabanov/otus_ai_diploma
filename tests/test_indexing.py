"""Офлайн-проверки загрузки корпуса, нарезки и индексации при запуске."""

import logging
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main
from app.indexing import build
from app.indexing.build import (
    CHUNK_SIZE,
    CHUNK_STEP,
    CORPUS_DIR,
    EMPTY_INDEX_ERROR,
    ROOT_ERROR,
    Fragment,
    IndexingError,
    build_index,
)

FORMAT_DOCUMENTS = {
    "README.md": "# Институт\n\nКурсы и правила приёма.\n",
    "notes.txt": "Стоимость обучения — 5 000 ₽ за семестр.\r\nВторой абзац.\n",
    "table.csv": "# комментарий перед шапкой\nкод,название\n1,Информатика\n",
    "data.json": '{\n  "кафедра": {"название": "ИВТ", "курсы": [1, 2]}\n}\n',
    "config.yaml": "# комментарий\nкафедра:\n  название: ИВТ\n",
    "UPPER.MD": "Заглавное расширение\n",
    "sub/deep/inside.yaml": "ключ: значение\n",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Не наследовать настройки модели и поиска из окружения хоста."""
    for key in ("LLM_BASE_URL", "LLM_MODEL", "RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)


def make_corpus(root: Path, documents: dict[str, str | bytes]) -> Path:
    """Создать корпус на временном каталоге без изменения текста документов."""
    for name, content in documents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="")
    root.mkdir(parents=True, exist_ok=True)
    return root


def texts_of(fragments: list[Fragment]) -> dict[str, list[Fragment]]:
    grouped: dict[str, list[Fragment]] = {}
    for fragment in fragments:
        grouped.setdefault(fragment.file, []).append(fragment)
    return grouped


def documents_of(fragments: list[Fragment]) -> dict[str, str]:
    """Текст каждого документа из фрагментов, если он уместился в одно окно."""
    return {fragment.file: fragment.text for fragment in fragments}


def merged_text(fragments: list[Fragment]) -> str:
    """Склеить фрагменты одного документа, сняв перекрытия, и проверить стыки."""
    merged = fragments[0].text
    for fragment in fragments[1:]:
        tail = merged[fragment.start :]
        assert fragment.text.startswith(tail), "Перекрытие совпадает с предыдущим"
        merged += fragment.text[len(tail) :]
    return merged


def test_default_corpus_is_project_docs_regardless_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert CORPUS_DIR == Path(__file__).resolve().parent.parent / "docs"
    assert CORPUS_DIR.is_dir(), "Корень корпуса найден из каталога пакета"


def test_reads_all_formats_verbatim(tmp_path):
    corpus = make_corpus(tmp_path / "docs", FORMAT_DOCUMENTS)

    grouped = texts_of(build_index(corpus))

    assert set(grouped) == set(FORMAT_DOCUMENTS), "Пути от корня без docs/ и ./"
    for name, text in FORMAT_DOCUMENTS.items():
        fragments = grouped[name]
        assert len(fragments) == 1, "Короткий документ даёт один фрагмент"
        assert fragments[0].start == 0
        assert fragments[0].text == text, "Текст не переписан при чтении"


def test_same_name_documents_keep_both_paths_and_posix_order(tmp_path):
    documents = {
        "b.md": "второй",
        "Z.md": "заглавное имя",
        "a.md": "первый",
        "a/2.md": "внутри a",
        "a/1.md": "внутри a",
        "one/index.md": "документ один",
        "two/index.md": "документ два",
    }
    # Файлы создаются в порядке, не совпадающем с будущей сортировкой.
    corpus = make_corpus(tmp_path / "docs", documents)

    first = build_index(corpus)
    second = build_index(corpus)

    expected = [
        "Z.md",
        "a.md",
        "a/1.md",
        "a/2.md",
        "b.md",
        "one/index.md",
        "two/index.md",
    ]
    assert [fragment.file for fragment in first] == expected
    assert first == second, "Порядок и тексты совпадают при повторной сборке"
    grouped = texts_of(first)
    assert grouped["one/index.md"][0].text == "документ один"
    assert grouped["two/index.md"][0].text == "документ два"


WINDOWS = [
    pytest.param(1, [(0, 1)], id="size-1"),
    pytest.param(1_199, [(0, 1_199)], id="size-1199"),
    pytest.param(1_200, [(0, 1_200)], id="size-1200"),
    pytest.param(1_201, [(0, 1_200), (1_000, 1_201)], id="size-1201"),
    pytest.param(2_200, [(0, 1_200), (1_000, 2_200)], id="size-2200"),
    pytest.param(2_201, [(0, 1_200), (1_000, 2_200), (2_000, 2_201)], id="size-2201"),
    pytest.param(
        3_201,
        [(0, 1_200), (1_000, 2_200), (2_000, 3_200), (3_000, 3_201)],
        id="size-3201",
    ),
]


@pytest.mark.parametrize(("size", "windows"), WINDOWS)
def test_window_boundaries_are_exact(tmp_path, size, windows):
    text = "".join(chr(0x430 + index % 32) for index in range(size))
    corpus = make_corpus(tmp_path / "docs", {"doc.md": text})

    fragments = build_index(corpus)

    assert [(fragment.start, fragment.text) for fragment in fragments] == [
        (start, text[start:end]) for start, end in windows
    ]
    assert merged_text(fragments) == text, "Документ восстанавливается без потерь"


def test_crlf_edges_and_long_document_are_preserved(tmp_path):
    text = "  строка с отступом\r\nстрока без отступа\n" * 80 + "  хвост  "
    assert len(text) > CHUNK_SIZE
    corpus = make_corpus(tmp_path / "docs", {"long.txt": text})

    fragments = build_index(corpus)

    assert [fragment.start for fragment in fragments] == list(
        range(0, len(text), CHUNK_STEP)
    )
    assert merged_text(fragments) == text
    assert "\r\n" in fragments[0].text, "Переводы строк не приводятся к LF"
    assert "  хвост  " in fragments[-1].text, "Краевые пробелы сохраняются"


def test_whitespace_only_and_unknown_files_are_skipped(tmp_path):
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "empty.md": "",
            "blank.txt": "   \n\t\r\n  ",
            "keep.md": "  значимый текст  ",
            "notes.rst": "неизвестное расширение",
            "image.png": "не текст",
            "noext": "без расширения",
        },
    )

    fragments = build_index(corpus)

    assert [fragment.file for fragment in fragments] == ["keep.md"]
    assert fragments[0].text == "  значимый текст  ", "Пустые документы не мешают"


def test_symlinks_and_special_files_are_skipped(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("Специальные файлы проверяются только в POSIX")
    corpus = make_corpus(tmp_path / "docs", {"real/actual.md": "настоящий документ"})
    target = corpus / "real" / "actual.md"
    (corpus / "link.md").symlink_to(target)
    (corpus / "linkdir").symlink_to(corpus / "real", target_is_directory=True)
    os.mkfifo(corpus / "pipe.md")

    fragments = build_index(corpus)

    assert [(fragment.file, fragment.text) for fragment in fragments] == [
        ("real/actual.md", "настоящий документ")
    ], "Ссылки и спецфайлы пропущены без чтения"


@pytest.mark.parametrize("kind", ["missing", "file", "symlink"])
def test_root_must_be_regular_directory(tmp_path, kind):
    corpus = make_corpus(tmp_path / "docs", {"note.md": "документ"})
    if kind == "missing":
        root = tmp_path / "absent"
    elif kind == "file":
        root = tmp_path / "docs" / "note.md"
    else:
        root = tmp_path / "docs_link"
        root.symlink_to(corpus, target_is_directory=True)

    with pytest.raises(IndexingError) as error:
        build_index(root)

    message = str(error.value)
    assert str(root) in message, "В причине есть путь корня"
    assert "документ" not in message, "Содержимое документов не попадает в ошибку"
    if kind == "missing":
        assert "отсутствует" in message
    else:
        assert ROOT_ERROR in message


def test_empty_corpus_points_to_root(tmp_path):
    empty = make_corpus(tmp_path / "docs", {})
    whitespace = make_corpus(tmp_path / "blank_docs", {"blank.md": "  \n\t"})

    for root in (empty, whitespace):
        with pytest.raises(IndexingError) as error:
            build_index(root)
        assert EMPTY_INDEX_ERROR in str(error.value)
        assert str(root) in str(error.value), "При пустом индексе указан корень"


def test_invalid_utf8_stops_indexing_with_path(tmp_path):
    corpus = make_corpus(
        tmp_path / "docs", {"good.md": "годный текст", "bad.txt": b"\xff\xfe\x00"}
    )

    with pytest.raises(IndexingError) as error:
        build_index(corpus)

    message = str(error.value)
    assert str(corpus / "bad.txt") in message
    assert "UTF-8" in message
    assert "годный текст" not in message, "Текст других документов не выводится"


def test_read_error_stops_indexing_with_path(tmp_path, monkeypatch):
    corpus = make_corpus(tmp_path / "docs", {"good.md": "годный текст", "bad.md": "x"})
    broken = corpus / "bad.md"
    original = Path.read_bytes

    def read_bytes(path: Path) -> bytes:
        if path == broken:
            raise PermissionError(13, "Permission denied")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)

    with pytest.raises(IndexingError) as error:
        build_index(corpus)

    message = str(error.value)
    assert str(broken) in message
    assert "годный текст" not in message


def test_traversal_error_stops_indexing_with_path(tmp_path, monkeypatch):
    corpus = make_corpus(tmp_path / "docs", {"good.md": "годный текст"})
    blocked = corpus / "closed"
    blocked.mkdir()
    real_scandir = build.scandir

    def scandir(path):
        if Path(path) == blocked:
            raise PermissionError(13, "Permission denied")
        return real_scandir(path)

    monkeypatch.setattr(build, "scandir", scandir)

    with pytest.raises(IndexingError) as error:
        build_index(corpus)

    message = str(error.value)
    assert str(blocked) in message
    assert "годный текст" not in message


def test_startup_builds_index_and_serves_ready(tmp_path, monkeypatch, caplog):
    corpus = make_corpus(
        tmp_path / "docs", {"guide.md": "первый документ", "long.txt": "я" * 1_201}
    )
    monkeypatch.setattr(main, "CORPUS_DIR", corpus)

    with caplog.at_level(logging.INFO), TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"

    assert [fragment.file for fragment in main.app.state.index] == [
        "guide.md",
        "long.txt",
        "long.txt",
    ]
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error" and "Индексация" in record.getMessage()
    ]
    assert len(messages) == 1, "Строка индексации выводится один раз"
    message = messages[0]
    assert "документов 2" in message
    assert "фрагментов 3" in message
    assert "мс" in message, "Время построения указано с точностью до миллисекунд"


def test_bm25_chunks_startup_builds_structural_index_and_updates(
    tmp_path, monkeypatch, caplog
):
    first = "а" * 699 + "\n"
    second = "б" * 599 + "\n"
    third = "в" * 299 + "\n"
    text = first + second + third
    corpus = make_corpus(tmp_path / "docs", {"table.csv": text})
    monkeypatch.setattr(main, "CORPUS_DIR", corpus)
    monkeypatch.setenv("RETRIEVAL", "bm25-chunks")

    with caplog.at_level(logging.INFO), TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"

    assert [(fragment.start, fragment.text) for fragment in main.app.state.index] == [
        (0, first),
        (700, second + third),
    ]
    assert main.app.state.index == build_index(
        corpus, retrieval="bm25-chunks"
    )
    assert main.app.state.index != build_index(corpus, retrieval="bm25")
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error" and "Индексация" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "документов 1" in messages[0]
    assert "фрагментов 2" in messages[0]

    (corpus / "table.csv").write_text(
        "новая версия\n", encoding="utf-8", newline=""
    )
    with TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"

    assert documents_of(main.app.state.index) == {
        "table.csv": "новая версия\n"
    }


def test_simple_and_bm25_keep_window_index_like_default(tmp_path):
    text = "  строка с отступом\r\nстрока без отступа\n" * 80 + "  хвост  "
    corpus = make_corpus(tmp_path / "docs", {"long.txt": text})

    default = build_index(corpus)
    simple = build_index(corpus, retrieval="simple")
    bm25 = build_index(corpus, retrieval="bm25")

    assert default == simple == bm25
    assert [fragment.start for fragment in default] == list(
        range(0, len(text), CHUNK_STEP)
    )
    assert build_index(corpus, retrieval="bm25-chunks") != default


def test_repeated_startup_sees_edits_additions_and_deletions(tmp_path, monkeypatch):
    corpus = make_corpus(
        tmp_path / "docs", {"keep.md": "старая версия", "drop.md": "удаляемый документ"}
    )
    monkeypatch.setattr(main, "CORPUS_DIR", corpus)

    with TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"
    assert documents_of(main.app.state.index) == {
        "drop.md": "удаляемый документ",
        "keep.md": "старая версия",
    }

    (corpus / "keep.md").write_text("новая версия", encoding="utf-8", newline="")
    (corpus / "added.md").write_text("добавленный документ", encoding="utf-8")
    with TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"
    assert documents_of(main.app.state.index) == {
        "added.md": "добавленный документ",
        "drop.md": "удаляемый документ",
        "keep.md": "новая версия",
    }, "Видны только актуальные тексты"

    (corpus / "drop.md").unlink()
    with TestClient(main.app) as client:
        assert client.get("/ready").text == "ok"
    assert documents_of(main.app.state.index) == {
        "added.md": "добавленный документ",
        "keep.md": "новая версия",
    }, "После удаления файла его фрагментов нет"


def test_failed_startup_does_not_serve_or_create_client(tmp_path, monkeypatch):
    corpus = make_corpus(
        tmp_path / "docs", {"good.md": "годный текст", "bad.md": b"\xff\xfe\x00"}
    )
    monkeypatch.setattr(main, "CORPUS_DIR", corpus)
    created: list[dict[str, str]] = []
    monkeypatch.setattr(main, "LLMClient", lambda **kwargs: created.append(kwargs))
    broken_app = FastAPI(lifespan=main.lifespan)

    with pytest.raises(IndexingError) as error, TestClient(broken_app) as client:
        pytest.fail(f"Запрос обслужен при ошибке индексации: {client}")

    assert str(corpus / "bad.md") in str(error.value)
    assert not hasattr(broken_app.state, "index"), "Частичный индекс не предоставлен"
    assert created == [], "Клиент модели не создан до готовности индекса"
