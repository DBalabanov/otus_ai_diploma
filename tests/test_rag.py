"""Офлайн-проверки поиска, письма, контекста, ответа и журнала 005-simple-rag."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from app import main
from app.generation.client import MAX_TOKENS, GenerationError, LLMClient
from app.indexing.build import Fragment
from app.rag import journal, pipeline
from app.rag.answer import REFUSAL_TEXT, InvalidAnswerError, format_answer
from app.rag.journal import serialize_entry, write_entry
from app.rag.pipeline import (
    GENERATION_ERROR_TEXT,
    INVALID_ANSWER_TEXT,
    TIMEOUT_TEXT,
    answer_question,
    prepare_question,
)
from app.rag.prompt import (
    MAX_CONTEXT_BYTES,
    QUESTION_MAX_BYTES,
    REWRITE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_user_message,
    select_fragments,
)
from app.rag.query import (
    email_windows,
    extract_requests,
    fit_question_texts,
    select_fallback_question,
    split_sentences,
)
from app.rag.search import FoundFragment, search, token_set

QUESTION = "Где живёт кошка Абсцисса?"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    for key in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RETRIEVAL", "simple")
    monkeypatch.setattr(
        journal, "JOURNAL_PATH", tmp_path / "logs" / "queries.jsonl"
    )


class FakeLLM:
    def __init__(self, answer=REFUSAL_TEXT, error=None):
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str]] = []
        self.max_tokens: list[int] = []
        self.closed = False

    async def generate(
        self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
    ) -> str:
        self.calls.append((system, user))
        self.max_tokens.append(max_tokens)
        if self.error is not None:
            raise self.error
        if callable(self.answer):
            return self.answer(system, user)
        return self.answer

    async def aclose(self) -> None:
        self.closed = True


def fallback_messages(caplog) -> list[str]:
    prefix = pipeline.FALLBACK_LOG_MESSAGE.split("%s", 1)[0]
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error"
        and record.getMessage().startswith(prefix)
    ]


def fallback_message(reason: str) -> str:
    return pipeline.FALLBACK_LOG_MESSAGE % reason


ANSWER_TEXT = "Ответ.\nИсточники: [1]"


def chat_response(
    content: str = ANSWER_TEXT,
    finish_reason: str = "stop",
) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ]
        },
    )


class FakeClock:
    def __init__(self, now: float = 0.0):
        self.now = now

    def monotonic(self) -> float:
        return self.now


def rewrite_fake(
    rewrite: str, answer: str = "Ответ.\nИсточники: [1]"
) -> FakeLLM:
    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            return rewrite
        return answer

    return FakeLLM(respond)


def question_from_prompt(user: str) -> str:
    return user.split("Вопрос:\n", 1)[1].split("\n\nФрагменты:\n", 1)[0]


def long_email_without_requests(
    sentence: str = "Красный блокнот лежит на столе.",
) -> str:
    filler = [
        f"Нейтральное предложение номер {number} про погоду и природу."
        for number in range(60)
    ]
    email = "\n".join([*filler[:30], sentence, *filler[30:]])
    assert len(email.encode("utf-8")) > 2048
    assert extract_requests(split_sentences(email)) == []
    return email


def make_corpus(root: Path, documents: dict[str, str]) -> Path:
    for name, content in documents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    root.mkdir(parents=True, exist_ok=True)
    return root


@contextmanager
def running_client(
    monkeypatch, fake: FakeLLM, corpus_dir: Path | None = None
):
    if corpus_dir is not None:
        monkeypatch.setattr(main, "CORPUS_DIR", corpus_dir)
    monkeypatch.setattr(main, "LLMClient", lambda **kwargs: fake)
    with TestClient(main.app) as client:
        yield client


@contextmanager
def running_index_client(monkeypatch, fake: FakeLLM, index):
    monkeypatch.setattr(main, "build_index", lambda root: index)
    with running_client(monkeypatch, fake) as client:
        yield client


def guard_padded(word: str, size: int) -> str:
    prefix = f"{word} "
    return prefix + "x" * (size - len(prefix.encode("utf-8")))


def guard_index(size: int = 4_500, bridges: int = 2) -> list[Fragment]:
    fragments = [
        Fragment("alpha.md", 0, guard_padded("альфа", size)),
        Fragment("beta.md", 0, guard_padded("бета", size)),
    ]
    fragments.extend(
        Fragment(
            f"common{number}.md",
            0,
            guard_padded("общий", size),
        )
        for number in range(1, bridges + 1)
    )
    return fragments


def post_question(
    client: TestClient,
    text: str = QUESTION,
    content_type: str = "text/plain; charset=utf-8",
):
    return client.post(
        "/ask", content=text.encode("utf-8"), headers={"Content-Type": content_type}
    )


def read_journal(path: Path | None = None) -> list[dict]:
    target = path or journal.JOURNAL_PATH
    if not target.exists():
        return []
    lines = target.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def total_bytes(system: str, user: str) -> int:
    return len(system.encode("utf-8")) + len(user.encode("utf-8"))


# --- Поиск ---


def test_search_normalization_distinct_groups_and_numbers():
    index = [
        Fragment("a.md", 0, "кот кот кот"),
        Fragment("b.md", 0, "Кот и Ёжик"),
        Fragment("c.md", 0, "котик"),
        Fragment("d.md", 0, "кот-ёжик_пёс"),
        Fragment("e.md", 0, "Цена 20-000, код 7_9"),
        Fragment("уникальное/слово.md", 0, "совсем другой текст"),
    ]

    found = search(index, ["КОТ ЕЖИК"])

    assert [(item.file, item.score) for item in found] == [
        ("b.md", 2),
        ("d.md", 2),
        ("a.md", 1),
    ]
    assert all(item.context_id is None for item in found)

    numbers = search(index, ["20 000 7 9"])
    assert [(item.file, item.score) for item in numbers] == [("e.md", 4)]

    path_query = search(index, ["уникальное слово"])
    assert path_query == []


def test_search_multiple_queries_max_merge_and_index_ties():
    index = [
        Fragment("a.md", 0, "альфа"),
        Fragment("a.md", 0, "альфа"),  # тот же (file, start) объединяется
        Fragment("b.md", 0, "бета гамма"),
        Fragment("c.md", 0, "альфа бета"),
        Fragment("d.md", 0, "дельта"),
    ]

    found = search(index, ["альфа", "бета гамма", "!!?"])

    assert [(item.file, item.start, item.score) for item in found] == [
        ("b.md", 0, 2),
        ("a.md", 0, 1),
        ("c.md", 0, 1),
    ], "Максимум по запросам, объединение и порядок индекса при равенстве"


def test_search_does_not_score_occurrences_or_partial_words():
    index = [
        Fragment("many.md", 0, "слово слово слово слово"),
        Fragment("one.md", 0, "слово"),
        Fragment("part.md", 0, "словоформа"),
    ]

    found = search(index, ["слово"])

    assert [(item.file, item.score) for item in found] == [
        ("many.md", 1),
        ("one.md", 1),
    ], "Повторы не повышают оценку, часть слова не совпадает"


# --- Короткий вопрос и письмо ---


def test_short_question_boundary_2048_bytes_with_cyrillic():
    text = "я" * 1024
    assert len(text.encode("utf-8")) == 2048
    index = [Fragment("doc.md", 0, text)]

    prepared = prepare_question(text, index)

    assert prepared.queries == [text]
    assert prepared.user_message is not None
    assert text in prepared.user_message
    assert total_bytes(SYSTEM_PROMPT, prepared.user_message) <= MAX_CONTEXT_BYTES
    assert [fragment.context_id for fragment in prepared.found] == [1]


def test_2049_bytes_goes_to_email_path():
    text = "a" * 2049
    assert len(text.encode("utf-8")) == 2049
    index = [Fragment("doc.md", 0, "a" * 1600)]

    prepared = prepare_question(text, index)

    assert prepared.queries == email_windows(text)
    assert len(prepared.queries) > 1
    assert prepared.queries != [text]
    assert prepared.user_message is not None
    assert total_bytes(SYSTEM_PROMPT, prepared.user_message) <= MAX_CONTEXT_BYTES


def build_long_email(prefix: str, question: str, suffix: str) -> str:
    text = f"{prefix} {question} {suffix}".strip()
    assert len(text.encode("utf-8")) > 2048
    return text


@pytest.mark.parametrize("position", ["start", "middle", "end", "boundary"])
def test_long_email_question_in_four_positions_reaches_search_and_model(position):
    parts = ["Пустое предложение без нужных слов." for _ in range(60)]
    filler = " ".join(parts)
    if position == "start":
        email = build_long_email("", QUESTION, filler)
    elif position == "end":
        email = build_long_email(filler, QUESTION, "")
    elif position == "middle":
        email = build_long_email(" ".join(parts[:30]), QUESTION, " ".join(parts[30:]))
    else:
        prefix = "а" * 1590 + "."
        email = build_long_email(prefix, QUESTION, filler)
    index = [
        Fragment(
            "doc.md",
            0,
            "Кошка Абсцисса живёт в обсерватории Касательная на высоте 2870 плинтов.",
        )
    ]

    prepared = prepare_question(email, index)

    assert prepared.queries.count(QUESTION) == 1, "Вопрос целиком и без дублей"
    assert prepared.queries == [QUESTION]
    assert prepared.user_message is not None
    assert QUESTION in prepared.user_message
    assert total_bytes(SYSTEM_PROMPT, prepared.user_message) <= MAX_CONTEXT_BYTES


def test_requests_whole_words_and_case_insensitive():
    filler = "Нейтральное предложение для объёма письма. " * 60
    email = (
        filler
        + "\nРасскажите о погоде."
        + "\nСКАЖИТЕ, где кошка."
        + "\nПрошу указать высоту."
        + "\nПодскажите название обсерватории."
        + "\nУточните дату."
        + "\nНазовите автора."
        + "\n"
        + filler
    )
    requests = extract_requests(split_sentences(email))

    assert "Расскажите о погоде." not in requests
    assert "СКАЖИТЕ, где кошка." in requests
    assert "Прошу указать высоту." in requests
    assert "Подскажите название обсерватории." in requests
    assert "Уточните дату." in requests
    assert "Назовите автора." in requests
    assert len(requests) == 5


def test_multiple_requests_are_searched_and_kept_in_order():
    filler = "Нейтральное предложение для объёма письма. " * 60
    first = "Прошу найти кошку."
    second = "Назовите высоту обсерватории."
    email = filler + first + " " + second + filler
    index = [
        Fragment("cat.md", 0, "кошку найти Абсцисса"),
        Fragment("height.md", 0, "высоту обсерватории 2870 плинтов"),
    ]

    prepared = prepare_question(email, index)

    assert prepared.queries == [first, second]
    assert prepared.user_message is not None
    assert prepared.user_message.index(first) < prepared.user_message.index(second)
    assert total_bytes(SYSTEM_PROMPT, prepared.user_message) <= MAX_CONTEXT_BYTES
    assert [fragment.file for fragment in prepared.found] == [
        "cat.md",
        "height.md",
    ]


def test_repeated_question_sentence_is_not_duplicated():
    filler = "Нейтральное предложение для объёма письма. " * 60
    email = filler + QUESTION + " " + filler + " " + QUESTION + " " + filler

    prepared = prepare_question(email, [Fragment("doc.md", 0, "кошка Абсцисса")])

    assert prepared.queries == [QUESTION]
    assert prepared.user_message is not None
    assert prepared.user_message.count(QUESTION) == 1


def test_fallback_without_request_searches_all_windows_and_selects_sentences():
    sentences = [
        "Красный блокнот лежит на столе.",
        "Синий блокнот лежит в шкафу.",
    ]
    filler = [
        f"Нейтральное предложение номер {number} про погоду и природу." for number in range(60)
    ]
    email = "\n".join([filler[0], sentences[0], *filler[1:30], sentences[1], *filler[30:]])
    email += "\n" + sentences[0]  # повтор одинакового предложения
    assert len(email.encode("utf-8")) > 2048
    index = [
        Fragment("notes.md", 0, "красный блокнот лежит на столе"),
        Fragment("other.md", 0, "синий шкафу"),
    ]

    prepared = prepare_question(email, index)

    assert prepared.queries == email_windows(email)
    assert len(prepared.queries) > 1, "Поиск охватывает все окна"
    assert not any("?" in query for query in prepared.queries)
    assert prepared.user_message is not None
    question_text = prepared.user_message.split("Вопрос:\n", 1)[1].split(
        "\n\nФрагменты:\n", 1
    )[0]
    assert sentences[0] in question_text
    assert sentences[1] in question_text
    assert question_text.count(sentences[0]) == 1
    assert question_text.index(sentences[0]) < question_text.index(sentences[1])
    assert len(question_text.encode("utf-8")) <= QUESTION_MAX_BYTES
    assert total_bytes(SYSTEM_PROMPT, prepared.user_message) <= MAX_CONTEXT_BYTES
    assert [fragment.file for fragment in prepared.found] == [
        "notes.md",
        "other.md",
    ]
    assert prepared.found[0].context_id == 1
    assert prepared.found[1].context_id == 2


def test_fallback_reserves_2048_bytes_for_question_in_context():
    many = [
        FoundFragment(f"f{index}.md", 0, "я" * 1000, 10 - index)
        for index in range(10)
    ]
    selected = select_fragments(
        many, reserve_question_bytes=QUESTION_MAX_BYTES
    )
    base = (
        len(SYSTEM_PROMPT.encode())
        + len("Вопрос:\n".encode())
        + QUESTION_MAX_BYTES
        + len("\n\nФрагменты:\n".encode())
    )
    used = (
        base
        + sum(
            len(f"[{number}] {fragment.text}".encode())
            for number, fragment in enumerate(selected, 1)
        )
        + max(0, len(selected) - 1) * len(b"\n\n")
    )
    assert used <= MAX_CONTEXT_BYTES
    assert len(selected) < len(many), "Часть бюджета заранее зарезервирована"
    assert [fragment.context_id for fragment in selected] == list(
        range(1, len(selected) + 1)
    )


def test_fallback_question_skips_non_fitting_and_keeps_original_order():
    # Предложения длиннее и короче, с разными оценками совпадения.
    high = "Обсерватория Касательная высота."
    other = "Совсем посторонний текст про погоду."
    long_text = "Обсерватория " + "я" * 700 + "."
    text = f"{long_text}\n{other}\n{high}\n{other}"
    question = select_fallback_question(
        text, "обсерватория касательная высота", budget=200
    )
    assert question
    assert len(question.encode("utf-8")) <= 200
    assert high in question
    assert other in question
    assert question.index(other) < question.index(high), "Исходный порядок сохранён"


def test_super_long_single_sentence_still_gives_model_question():
    long_line = "обсерватория" + "а" * 3000
    assert len(long_line.encode("utf-8")) > QUESTION_MAX_BYTES
    question = select_fallback_question(long_line, "обсерватория")
    assert question
    assert len(question.encode("utf-8")) <= QUESTION_MAX_BYTES
    assert question.encode("utf-8").decode("utf-8") == question

    alone = fit_question_texts([long_line])
    assert alone
    assert len(alone.encode("utf-8")) <= QUESTION_MAX_BYTES
    assert "обсерватория" in alone

    with_short = fit_question_texts([long_line, "короткий вопрос"])
    assert with_short == "короткий вопрос"


# --- Бюджет контекста и нумерация ---


def question_base_bytes(question: str) -> int:
    return len(SYSTEM_PROMPT.encode("utf-8")) + len(
        build_user_message(question, []).encode("utf-8")
    )


def test_fifth_fragment_skipped_sixth_kept_and_all_six_fit():
    question = "вопрос"
    base = question_base_bytes(question)
    separator_and_label = len(b"\n\n[1] ")
    first_four = [
        FoundFragment(f"f{index}.md", 0, "x" * 1000, 10 - index)
        for index in range(4)
    ]
    used_after_four = base + 4 * 1000 + 3 * 2 + sum(
        len(f"[{number}] ".encode()) for number in range(1, 5)
    )
    remaining = MAX_CONTEXT_BYTES - used_after_four
    assert remaining > 0
    fifth_length = remaining  # точно не поместится с меткой и разделителем
    fifth = FoundFragment("f4.md", 0, "z" * fifth_length, 5)
    sixth = FoundFragment("f5.md", 0, "y" * 10, 4)
    fragments = [*first_four, fifth, sixth]
    assert separator_and_label > 0

    selected = select_fragments(fragments, question=question)

    assert [fragment.file for fragment in selected] == [
        "f0.md",
        "f1.md",
        "f2.md",
        "f3.md",
        "f5.md",
    ]
    assert [fragment.context_id for fragment in fragments] == [
        1,
        2,
        3,
        4,
        None,
        5,
    ]
    assert fifth.context_id is None
    assert sixth.context_id == 5
    message = build_user_message(question, selected)
    assert "z" * 10 not in message
    assert "y" * 10 in message
    assert total_bytes(SYSTEM_PROMPT, message) <= MAX_CONTEXT_BYTES

    all_six = [
        FoundFragment(f"g{index}.md", 0, f"фрагмент {index}", 6 - index)
        for index in range(6)
    ]
    selected_all = select_fragments(all_six, question=question)
    assert len(selected_all) == 6
    assert [fragment.context_id for fragment in selected_all] == [1, 2, 3, 4, 5, 6]


def test_context_budget_with_cyrillic_and_max_question():
    question = "я " * 682 + "я"
    assert len(question.encode("utf-8")) == 2048
    index = [
        Fragment(f"f{number}.md", 0, "я " + "ж" * 999) for number in range(10)
    ]

    prepared = prepare_question(question, index)

    assert prepared.user_message is not None
    assert len(SYSTEM_PROMPT.encode("utf-8")) + len(
        prepared.user_message.encode("utf-8")
    ) <= MAX_CONTEXT_BYTES
    selected = [fragment for fragment in prepared.found if fragment.context_id]
    assert selected
    assert len(selected) < len(prepared.found), "Не все фрагменты помещаются"
    assert [fragment.context_id for fragment in selected] == list(
        range(1, len(selected) + 1)
    )


# --- Проверка ответа ---


def context_fragments() -> list[FoundFragment]:
    return [
        FoundFragment("a.md", 0, "первый", 3, 1),
        FoundFragment("a.md", 1000, "второй", 2, 2),
        FoundFragment("b.md", 0, "третий", 2, 3),
    ]


def test_answer_with_several_files_keeps_first_mention_order():
    result = format_answer(
        "Ответ по документам.\nИсточники: [3] [1] [1] [2]", context_fragments()
    )

    assert result == (
        "Ответ по документам.\n\nИсточники:\nb.md\na.md"
    )


def test_answer_refusal_variants_without_sources():
    assert format_answer(REFUSAL_TEXT, context_fragments()) == REFUSAL_TEXT
    assert (
        format_answer(f"{REFUSAL_TEXT}\nИсточники: [1] [2]", context_fragments())
        == REFUSAL_TEXT
    )
    assert format_answer(f"  {REFUSAL_TEXT}\n\n", context_fragments()) == REFUSAL_TEXT


INVALID_MODEL_ANSWERS = [
    pytest.param("", id="empty"),
    pytest.param("   ", id="blank"),
    pytest.param("Ответ без источников", id="missing-sources"),
    pytest.param("Ответ\nИсточники: [0]", id="zero"),
    pytest.param("Ответ\nИсточники: [01]", id="leading-zero"),
    pytest.param("Ответ\nИсточники: [1] мусор", id="garbage"),
    pytest.param("Ответ\nИсточники: [1] [9]", id="unknown-alongside-known"),
    pytest.param("Ответ\nИсточники:[1]", id="no-space-after-colon"),
    pytest.param("Ответ\nИсточники:\t[1]", id="tab"),
    pytest.param("Ответ\nИсточники: [1][2]", id="no-space-between"),
    pytest.param("Ответ\nИсточники: [1, 2]", id="comma"),
    pytest.param("Источники: [1]", id="empty-body"),
    pytest.param("Ответ\nИсточники: [1]\nИсточники: [2]", id="several-source-lines"),
    pytest.param("Ответ\n источники: [1]", id="lowercase-title"),
    pytest.param("Ответ\n Источники: [1]", id="indented-title"),
    pytest.param(f"{REFUSAL_TEXT}\nИсточники: [9]", id="refusal-unknown-ref"),
    pytest.param(f"{REFUSAL_TEXT}\nИсточники: [1] мусор", id="refusal-bad-ref"),
]


@pytest.mark.parametrize("answer", INVALID_MODEL_ANSWERS)
def test_invalid_model_answers_are_rejected(answer):
    with pytest.raises(InvalidAnswerError):
        format_answer(answer, context_fragments())


# --- HTTP /ask и журнал ---


def test_endpoint_short_question_success_and_journal(monkeypatch, tmp_path):
    fragment_text = (
        "Кошка Абсцисса живёт в обсерватории Касательная на высоте 2870 плинтов."
    )
    corpus = make_corpus(tmp_path / "docs", {"guide.md": fragment_text})
    fake = FakeLLM("Высота 2870 плинтов.\nИсточники: [1]")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, f"  {QUESTION}  ")

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text == (
        "Высота 2870 плинтов.\n\nИсточники:\nguide.md"
    )
    assert len(fake.calls) == 1
    system, user = fake.calls[0]
    assert system == SYSTEM_PROMPT
    assert "Источники: [1] [3]" in system.splitlines()
    assert REFUSAL_TEXT in system
    assert QUESTION in user
    assert fragment_text in user
    assert total_bytes(system, user) <= MAX_CONTEXT_BYTES
    assert user.index("Вопрос:") < user.index("Фрагменты:") < user.index("[1]")

    entries = read_journal()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["question"] == f"  {QUESTION}  "
    assert entry["queries"] == [QUESTION]
    assert entry["answer"] == response.text
    assert len(entry["found"]) == 1
    found = entry["found"][0]
    assert found == {
        "file": "guide.md",
        "start": 0,
        "text": fragment_text,
        "score": found["score"],
        "context_id": 1,
    }
    assert found["score"] > 0
    lines = journal.JOURNAL_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_endpoint_reference_order_and_no_duplicate_paths(monkeypatch, tmp_path):
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "a.md": "кошка Абсцисса живёт здесь",
            "b.md": "высота обсерватории 2870 плинтов",
        },
    )
    fake = FakeLLM("Ответ.\nИсточники: [2] [1] [2]")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка Абсцисса высота")

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nb.md\na.md"
    entry = read_journal()[0]
    assert [(item["file"], item["context_id"]) for item in entry["found"]] == [
        ("a.md", 1),
        ("b.md", 2),
    ]


def test_endpoint_bm25_orders_rare_term_first_and_logs_scores(
    monkeypatch, tmp_path
):
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "a-archive.md": "архив",
            "b-archive.md": "архив",
            "c-comet.md": "комета",
        },
    )
    fake_answer = "Ответ.\nИсточники: [1]"

    simple_fake = FakeLLM(fake_answer)
    with running_client(monkeypatch, simple_fake, corpus) as client:
        simple_response = post_question(client, "архив комета")

    assert simple_response.status_code == 200
    assert simple_response.text == "Ответ.\n\nИсточники:\na-archive.md"
    entries = read_journal()
    assert len(entries) == 1
    simple_entry = entries[0]
    assert simple_entry["queries"] == ["архив комета"]
    assert [
        (item["file"], item["score"], item["context_id"])
        for item in simple_entry["found"]
    ] == [
        ("a-archive.md", 1, 1),
        ("b-archive.md", 1, 2),
        ("c-comet.md", 1, 3),
    ]
    assert all(
        type(item["score"]) is int for item in simple_entry["found"]
    )

    bm25_fake = FakeLLM(fake_answer)
    monkeypatch.setenv("RETRIEVAL", "bm25")
    with running_client(monkeypatch, bm25_fake, corpus) as client:
        bm25_response = post_question(client, "архив комета")

    assert bm25_response.status_code == 200
    assert bm25_response.text == "Ответ.\n\nИсточники:\nc-comet.md"
    assert len(bm25_fake.calls) == 1
    assert "[1] комета" in bm25_fake.calls[0][1]
    bm25_entry = read_journal()[1]
    assert bm25_entry["queries"] == simple_entry["queries"]
    assert [
        (item["file"], item["context_id"])
        for item in bm25_entry["found"]
    ] == [
        ("c-comet.md", 1),
        ("a-archive.md", 2),
        ("b-archive.md", 3),
    ]
    scores = [item["score"] for item in bm25_entry["found"]]
    assert scores == pytest.approx(
        [0.9808292530117263, 0.47000362924573563, 0.47000362924573563]
    )
    assert all(type(score) is float for score in scores)


def test_endpoint_bm25_no_match_refuses_without_model(
    monkeypatch, tmp_path
):
    corpus = make_corpus(
        tmp_path / "docs", {"guide.md": "совсем другой текст"}
    )
    fake = FakeLLM("не должен вызываться")
    monkeypatch.setenv("RETRIEVAL", "bm25")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "несуществующие слова")

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert fake.calls == []
    entry = read_journal()[0]
    assert entry["queries"] == ["несуществующие слова"]
    assert entry["found"] == []


def test_endpoint_bm25_rewrite_finds_fact_by_second_query_and_logs_both_calls(
    monkeypatch, tmp_path, caplog
):
    fragment_text = "Вместимость зала — 80 мест."
    corpus = make_corpus(tmp_path / "docs", {"hall.md": fragment_text})
    question = "Сколько посетителей поместится?"
    rewrite = "вместимость зала"
    fake = rewrite_fake(rewrite, "80 посетителей.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "80 посетителей.\n\nИсточники:\nhall.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert fallback_messages(caplog) == []
    rewrite_system, rewrite_user = fake.calls[0]
    assert rewrite_system == REWRITE_SYSTEM_PROMPT
    assert rewrite_system != SYSTEM_PROMPT
    assert rewrite_user == question
    assert fragment_text not in rewrite_user
    answer_system, answer_user = fake.calls[1]
    assert answer_system == SYSTEM_PROMPT
    assert question_from_prompt(answer_user) == question
    assert fragment_text in answer_user
    assert rewrite not in answer_user
    entry = read_journal()[0]
    assert entry["question"] == question
    assert entry["queries"] == [question, rewrite]
    assert entry["answer"] == response.text
    assert len(entry["found"]) == 1
    found = entry["found"][0]
    assert found == {
        "file": "hall.md",
        "start": 0,
        "text": fragment_text,
        "score": found["score"],
        "context_id": 1,
    }
    assert found["score"] == pytest.approx(1 / 61, rel=1e-12)


def test_endpoint_bm25_rewrite_empty_final_result_refuses_without_answer_call(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "совсем другой текст"})
    question = "несуществующие слова"
    rewrite = "тоже отсутствует"
    fake = rewrite_fake(rewrite, "не должен использоваться")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    assert entry["found"] == []
    assert entry["answer"] == REFUSAL_TEXT


def test_endpoint_bm25_rewrite_punctuation_question_skips_model(
    monkeypatch, tmp_path, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "текст"})
    fake = rewrite_fake("не важно")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    question = "!!! ??? ..."

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert fake.calls == []
    assert fallback_messages(caplog) == [], "Штатный пропуск не пишет возврат"
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"] == []
    assert entry["answer"] == REFUSAL_TEXT


@pytest.mark.parametrize(
    "rewrite",
    [
        "АРХИВ",
        "  АРХИВ  ",
        "архив\nдругое",
        "я" * 257,
        "!!! ???",
        "комета " + chr(0xD800),
    ],
    ids=[
        "duplicate",
        "duplicate-with-spaces",
        "multiline",
        "too-long",
        "tokenless",
        "lone-surrogate",
    ],
)
def test_endpoint_bm25_rewrite_invalid_result_keeps_original_bm25(
    monkeypatch, tmp_path, rewrite, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nguide.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[1][0] == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert len(entry["found"]) == 1
    found = entry["found"][0]
    assert found["file"] == "guide.md"
    assert found["score"] == pytest.approx(0.28768207245178085, rel=1e-9)
    assert found["context_id"] == 1
    assert entry["answer"] == response.text
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_VALIDATION)]
    for leak in (question, rewrite, "Ответ", "guide.md"):
        assert leak not in messages[0]


def test_endpoint_bm25_rewrite_accepts_exactly_512_bytes_cyrillic(
    monkeypatch, tmp_path
):
    rewrite = "я" * 256
    assert len(rewrite.encode("utf-8")) == 512
    corpus = make_corpus(tmp_path / "docs", {"doc.md": rewrite})
    question = "исходный запрос"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\ndoc.md"
    assert len(fake.calls) == 2
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "doc.md"
    assert entry["found"][0]["score"] == pytest.approx(1 / 61, rel=1e-12)
    assert entry["found"][0]["context_id"] == 1


def test_endpoint_bm25_rewrite_skips_over_512_bytes_cyrillic(
    monkeypatch, tmp_path
):
    rewrite = "я" * 256 + "a"
    assert len(rewrite.encode("utf-8")) == 513
    corpus = make_corpus(tmp_path / "docs", {"doc.md": "я" * 256})
    question = "исходный запрос"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"] == []
    assert entry["answer"] == REFUSAL_TEXT


def test_endpoint_bm25_rewrite_long_email_multiple_requests_order(
    monkeypatch, tmp_path
):
    filler = "Нейтральное предложение для объёма письма. " * 60
    first = "Прошу найти кошку."
    second = "Назовите высоту обсерватории."
    email = filler + first + " " + second + filler
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "cat.md": "кошку найти Абсцисса",
            "height.md": "высоту обсерватории 2870 плинтов",
        },
    )
    rewrite = "кошку высоту"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    expected_question = fit_question_texts([first, second])

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, email)

    assert response.status_code == 200
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[0][1] == expected_question
    assert fake.calls[1][0] == SYSTEM_PROMPT
    assert question_from_prompt(fake.calls[1][1]) == expected_question
    entry = read_journal()[0]
    assert entry["queries"] == [first, second, rewrite]
    assert {item["file"] for item in entry["found"]} == {
        "cat.md",
        "height.md",
    }
    assert [item["context_id"] for item in entry["found"]] == [1, 2]


def test_endpoint_bm25_rewrite_long_email_without_requests_uses_fallback(
    monkeypatch, tmp_path
):
    sentence = "Красный блокнот лежит на столе."
    email = long_email_without_requests(sentence)
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "notes.md": "красный блокнот лежит на столе",
            "second.md": "синяя тумба",
        },
    )
    rewrite = "синяя тумба"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, email)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nnotes.md"
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[0][1] == select_fallback_question(
        email, "красный блокнот лежит на столе"
    )
    assert fake.calls[1][0] == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [*email_windows(email), rewrite]
    selected_texts = [
        item["text"]
        for item in entry["found"]
        if item["context_id"] is not None
    ]
    assert selected_texts
    assert question_from_prompt(fake.calls[1][1]) == select_fallback_question(
        email, "\n".join(selected_texts)
    )
    assert entry["answer"] == response.text


def test_answer_question_bm25_rewrite_recomputes_fallback_from_final_selection():
    sentence = "Красный блокнот лежит на большом столе в комнате."
    email = long_email_without_requests(sentence)
    base = (
        len(SYSTEM_PROMPT.encode("utf-8"))
        + len("Вопрос:\n".encode())
        + QUESTION_MAX_BYTES
        + len("\n\nФрагменты:\n".encode())
    )
    max_text_bytes = MAX_CONTEXT_BYTES - base - len(b"[1] ")
    prefix = "синяя тумба "
    rewrite_text = prefix + "x" * (max_text_bytes - len(prefix.encode("utf-8")))
    assert len(rewrite_text.encode("utf-8")) == max_text_bytes
    index = [
        Fragment("rewrite.md", 0, rewrite_text),
        Fragment("notes.md", 0, sentence.lower()),
    ]
    fake = rewrite_fake("синяя тумба", "Ответ.\nИсточники: [1]")

    outcome = asyncio.run(
        answer_question(email, index, fake, retrieval="bm25-rewrite")
    )

    assert outcome.status_code == 200
    assert outcome.body == "Ответ.\n\nИсточники:\nrewrite.md"
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert sentence in fake.calls[0][1]
    assert fake.calls[1][0] == SYSTEM_PROMPT
    answer_question_text = question_from_prompt(fake.calls[1][1])
    assert answer_question_text == select_fallback_question(
        email, rewrite_text
    )
    assert sentence not in answer_question_text
    assert outcome.queries == [*email_windows(email), "синяя тумба"]
    assert [item.file for item in outcome.found] == [
        "rewrite.md",
        "notes.md",
    ]
    assert [item.context_id for item in outcome.found] == [1, None]
    assert [item.score for item in outcome.found] == pytest.approx(
        [1 / 61, 1 / 61], rel=1e-12
    )


def test_endpoint_bm25_rewrite_first_call_generation_error_logs_original(
    monkeypatch, tmp_path, caplog
):
    email = long_email_without_requests()
    corpus = make_corpus(
        tmp_path / "docs", {"notes.md": "красный блокнот лежит на столе"}
    )

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            raise GenerationError("секретная причина 127.0.0.1")
        return "Ответ.\nИсточники: [1]"

    fake = FakeLLM(respond)
    original_search = pipeline.search
    queries_seen: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        queries_seen.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "search", counting_search)

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, email)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nnotes.md"
    assert "секретная" not in response.text
    assert "127.0.0.1" not in response.text
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert [system for system, _ in fake.calls] == [
        REWRITE_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
    ]
    assert queries_seen == [email_windows(email)], "Повторного поиска нет"
    entry = read_journal()[0]
    assert entry["question"] == email
    assert entry["queries"] == email_windows(email)
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "notes.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == response.text
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert "секретная" not in messages[0]
    assert "127.0.0.1" not in messages[0]


def test_endpoint_bm25_rewrite_local_timeout_falls_back_to_bm25(
    monkeypatch, tmp_path, caplog
):
    email = long_email_without_requests()
    corpus = make_corpus(
        tmp_path / "docs", {"notes.md": "красный блокнот лежит на столе"}
    )

    class SlowRewriteLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                await asyncio.sleep(30)
                return "не дождёмся"
            return "Ответ.\nИсточники: [1]"

    fake = SlowRewriteLLM()
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.1)

    started = time.monotonic()
    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, email)
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nnotes.md"
    assert elapsed < 3, "Локальный таймаут не ждёт 30 секунд"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[1][0] == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == email_windows(email)
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "notes.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == response.text
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_TIME_TIMEOUT)]
    for leak in (email, "красный блокнот", "Ответ", "notes.md"):
        assert leak not in messages[0]


def test_endpoint_bm25_rewrite_sync_search_exhausting_limit_skips_model(
    monkeypatch, tmp_path
):
    email = long_email_without_requests()
    corpus = make_corpus(
        tmp_path / "docs", {"notes.md": "красный блокнот лежит на столе"}
    )
    fake = rewrite_fake("синяя тумба", "Ответ.\nИсточники: [1]")
    original_search = pipeline.search
    calls = 0

    def slow_first_search(index, queries, retrieval="simple"):
        nonlocal calls
        calls += 1
        if calls == 1:
            time.sleep(0.05)
        return original_search(index, queries, retrieval)

    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "search", slow_first_search)
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.02)

    started = time.monotonic()
    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, email)
    elapsed = time.monotonic() - started

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert elapsed < 3
    assert fake.calls == []
    entry = read_journal()[0]
    assert entry["queries"] == email_windows(email)
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "notes.md"
    assert entry["found"][0]["context_id"] is None
    assert entry["answer"] == TIMEOUT_TEXT


@pytest.mark.parametrize("advance_point", ["generation", "validation"])
def test_endpoint_bm25_rewrite_overrun_after_rewrite_uses_original_bm25(
    monkeypatch, tmp_path, advance_point, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"orig.md": "архив"})
    question = "архив"
    clock = FakeClock()

    class AdvancingRewriteLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if advance_point == "generation":
                clock.now = 20.0
            return "комета"

    original_validate = pipeline.validate_rewrite

    def advancing_validate(raw, queries):
        result = original_validate(raw, queries)
        if advance_point == "validation":
            clock.now = 20.0
        return result

    fake = AdvancingRewriteLLM()
    original_search = pipeline.search
    queries_seen: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        queries_seen.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "search", counting_search)
    monkeypatch.setattr(pipeline, "validate_rewrite", advancing_validate)

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert queries_seen == [[question]]
    assert fallback_messages(caplog) == [], "При общем таймауте возврата нет"
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert len(entry["found"]) == 1
    found = entry["found"][0]
    assert found["file"] == "orig.md"
    assert found["score"] == pytest.approx(0.28768207245178085, rel=1e-9)
    assert found["context_id"] is None
    assert entry["answer"] == TIMEOUT_TEXT


def test_endpoint_bm25_rewrite_overrun_after_answer_keeps_context_ids(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"
    rewrite = "комета"
    clock = FakeClock()

    class AdvancingAnswerLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                return rewrite
            clock.now = 20.0
            return "Ответ.\nИсточники: [1]"

    fake = AdvancingAnswerLLM()
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(pipeline, "time", clock)

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[1][0] == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    assert len(entry["found"]) == 1
    found = entry["found"][0]
    assert found["file"] == "guide.md"
    assert found["score"] == pytest.approx(1 / 61, rel=1e-12)
    assert found["context_id"] == 1
    assert entry["answer"] == TIMEOUT_TEXT


def test_endpoint_bm25_rewrite_total_timeout_includes_both_calls(
    monkeypatch, tmp_path
):
    fragment_text = "Вместимость зала — 80 мест."
    corpus = make_corpus(tmp_path / "docs", {"hall.md": fragment_text})
    question = "Сколько посетителей поместится?"

    class SlowSecondLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                return "вместимость зала"
            await asyncio.sleep(30)
            return "не дождёмся"

    fake = SlowSecondLLM()
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.01)

    started = time.monotonic()
    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)
    elapsed = time.monotonic() - started

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert elapsed < 3
    assert len(fake.calls) == 2
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert fake.calls[1][0] == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question, "вместимость зала"]
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "hall.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == TIMEOUT_TEXT


def test_endpoint_bm25_rewrite_answer_generation_error_keeps_calls(
    monkeypatch, tmp_path
):
    fragment_text = "Вместимость зала — 80 мест."
    corpus = make_corpus(tmp_path / "docs", {"hall.md": fragment_text})
    question = "Сколько посетителей поместится?"

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            return "вместимость зала"
        raise GenerationError("секретная причина")

    fake = FakeLLM(respond)
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, question)

    assert response.status_code == 502
    assert response.text == GENERATION_ERROR_TEXT
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    entry = read_journal()[0]
    assert entry["queries"] == [question, "вместимость зала"]
    assert entry["found"][0]["file"] == "hall.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == GENERATION_ERROR_TEXT


def test_endpoint_bm25_rewrite_both_calls_fail_is_502(
    monkeypatch, tmp_path, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"
    fake = FakeLLM(error=GenerationError("секретная причина 127.0.0.1"))
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 502
    assert response.text == GENERATION_ERROR_TEXT
    assert "секретная" not in response.text
    assert "127.0.0.1" not in response.text
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert [system for system, _ in fake.calls] == [
        REWRITE_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
    ]
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert len(entry["found"]) == 1
    assert entry["found"][0]["file"] == "guide.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == GENERATION_ERROR_TEXT
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert "секретная" not in messages[0]
    assert "127.0.0.1" not in messages[0]


def test_endpoint_bm25_rewrite_missing_hint_without_context_refuses(
    monkeypatch, tmp_path, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "совсем другой текст"})
    question = "несуществующие слова"

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            raise GenerationError("секретная причина")
        raise AssertionError("Вызова для ответа быть не должно")

    fake = FakeLLM(respond)
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"] == []
    assert entry["answer"] == REFUSAL_TEXT
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert "секретная" not in messages[0]


def test_endpoint_bm25_rewrite_fallback_invalid_sources_is_502(
    monkeypatch, tmp_path, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            raise GenerationError("секретная причина")
        return "Ответ\nИсточники: [9]"

    fake = FakeLLM(respond)
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 502
    assert response.text == INVALID_ANSWER_TEXT
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == INVALID_ANSWER_TEXT
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert "секретная" not in messages[0]


@pytest.mark.parametrize("failure", ["length", "empty", "network"])
def test_endpoint_bm25_rewrite_warmup_failure_matches_bm25(
    monkeypatch, tmp_path, failure, caplog
):
    fragment_text = "Институт занимается исследованиями космоса."
    corpus = make_corpus(tmp_path / "docs", {"institute.md": fragment_text})
    question = "Чем занимается институт?"
    answer = "Институт занимается наукой.\nИсточники: [1]"
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if payload["messages"][0]["content"] == REWRITE_SYSTEM_PROMPT:
            if failure == "length":
                return chat_response("обрывок подсказки", finish_reason="length")
            if failure == "empty":
                return chat_response("   ")
            raise httpx2.ConnectError("секретная сеть 127.0.0.1:11500")
        return chat_response(answer)

    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setattr(pipeline, "search", counting_search)
    outcomes = {}
    with caplog.at_level(logging.INFO):
        for retrieval in ("bm25-rewrite", "bm25"):
            requests.clear()
            searches.clear()
            caplog.clear()
            monkeypatch.setenv("RETRIEVAL", retrieval)
            llm_client = LLMClient(
                base_url="http://model.local/v1",
                model="qwen3:8b",
                transport=httpx2.MockTransport(handler),
            )
            with running_client(monkeypatch, llm_client, corpus) as client:
                response = post_question(client, question)
            assert searches == [[question]], "Ровно один поиск без повторов"
            outcomes[retrieval] = (
                response,
                list(requests),
                read_journal()[-1],
                fallback_messages(caplog),
            )

    (
        rewrite_response,
        rewrite_requests,
        rewrite_entry,
        rewrite_logs,
    ) = outcomes["bm25-rewrite"]
    bm25_response, bm25_requests, bm25_entry, bm25_logs = outcomes["bm25"]
    expected_body = "Институт занимается наукой.\n\nИсточники:\ninstitute.md"

    assert rewrite_response.status_code == bm25_response.status_code == 200
    assert rewrite_response.text == bm25_response.text == expected_body
    assert len(rewrite_requests) == 2
    assert [payload["max_tokens"] for payload in rewrite_requests] == [128, 2048]
    assert rewrite_requests[0]["messages"][0]["content"] == REWRITE_SYSTEM_PROMPT
    assert rewrite_requests[0]["messages"][1]["content"] == question
    assert rewrite_requests[1]["messages"][0]["content"] == SYSTEM_PROMPT
    assert fragment_text in rewrite_requests[1]["messages"][1]["content"]
    assert "обрывок подсказки" not in rewrite_requests[1]["messages"][1]["content"]
    assert len(bm25_requests) == 1
    assert bm25_requests[0]["max_tokens"] == 2048
    assert bm25_requests[0]["messages"] == rewrite_requests[1]["messages"]

    assert rewrite_entry["queries"] == bm25_entry["queries"] == [question]
    assert rewrite_entry["found"] == bm25_entry["found"]
    assert rewrite_entry["answer"] == bm25_entry["answer"] == expected_body
    assert [item["context_id"] for item in rewrite_entry["found"]] == [1]
    assert rewrite_entry["found"][0]["file"] == "institute.md"
    assert "обрывок подсказки" not in json.dumps(
        rewrite_entry, ensure_ascii=False
    )
    assert rewrite_logs == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert bm25_logs == []
    for leak in (
        question,
        fragment_text,
        "обрывок подсказки",
        "секретная",
        "127.0.0.1",
        "model.local",
    ):
        assert leak not in rewrite_logs[0]


def test_rewrite_budget_seconds_for_remaining_total():
    assert pipeline.rewrite_budget_seconds(295.0) == 15.0
    assert pipeline.rewrite_budget_seconds(280.0) == 10.0
    assert pipeline.rewrite_budget_seconds(270.0) == 0.0
    assert pipeline.rewrite_budget_seconds(269.0) == 0.0
    assert pipeline.rewrite_budget_seconds(0.0) == 0.0


def test_endpoint_bm25_rewrite_zero_budget_skips_hint(monkeypatch, tmp_path, caplog):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"
    clock = FakeClock()
    original_search = pipeline.search
    searches: list[list[str]] = []

    def advancing_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        result = original_search(index, queries, retrieval)
        clock.now = 25.0
        return result

    fake = rewrite_fake("комета", "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "search", advancing_search)

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nguide.md"
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == SYSTEM_PROMPT
    assert fake.max_tokens == [2048]
    assert searches == [[question]], "Второго поиска нет"
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"][0]["file"] == "guide.md"
    assert entry["found"][0]["score"] == pytest.approx(
        0.28768207245178085, rel=1e-9
    )
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == response.text
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_TIME_SKIP)]
    for leak in (question, "комета", "Ответ", "guide.md"):
        assert leak not in messages[0]


def test_endpoint_bm25_rewrite_late_return_without_yield_falls_back(
    monkeypatch, tmp_path, caplog
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "архив"})
    question = "архив"
    clock = FakeClock()
    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    class LateRewriteLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                clock.now = 10.0
                return "комета"
            return "Ответ.\nИсточники: [1]"

    fake = LateRewriteLLM()
    monkeypatch.setenv("RETRIEVAL", "bm25-rewrite")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 100.0)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 90.0)
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "search", counting_search)

    with caplog.at_level(logging.INFO), running_client(
        monkeypatch, fake, corpus
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nguide.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert searches == [[question]], "Поздняя подсказка не запускает второй поиск"
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    assert entry["found"][0]["file"] == "guide.md"
    assert entry["found"][0]["context_id"] == 1
    assert entry["answer"] == response.text
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_TIME_TIMEOUT)]


def test_bm25_rewrite_external_cancellation_propagates(monkeypatch, caplog):
    started = asyncio.Event()

    class BlockingLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            started.set()
            await asyncio.sleep(30)
            return "комета"

    fake = BlockingLLM()
    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setattr(pipeline, "search", counting_search)

    async def scenario():
        task = asyncio.create_task(
            answer_question(
                "архив",
                [Fragment("guide.md", 0, "архив")],
                fake,
                retrieval="bm25-rewrite",
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())

    assert len(fake.calls) == 1
    assert fake.calls[0][0] == REWRITE_SYSTEM_PROMPT
    assert searches == [["архив"]]
    assert fallback_messages(caplog) == []


@pytest.mark.parametrize("retrieval", ["simple", "bm25"])
def test_endpoint_old_modes_do_not_call_rewrite(
    monkeypatch, tmp_path, retrieval
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM("Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", retrieval)

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка")

    assert response.status_code == 200
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == SYSTEM_PROMPT
    assert read_journal()[0]["queries"] == ["кошка"]


def test_endpoint_no_match_returns_refusal_without_model_and_logs(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "совсем другой текст"})
    fake = FakeLLM("Этот ответ не должен использоваться")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "несуществующие слова")

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert fake.calls == []
    entry = read_journal()[0]
    assert entry["question"] == "несуществующие слова"
    assert entry["queries"] == ["несуществующие слова"]
    assert entry["found"] == []
    assert entry["answer"] == REFUSAL_TEXT


def test_endpoint_punctuation_only_question_is_valid_refusal(monkeypatch, tmp_path):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "текст"})
    fake = FakeLLM("не должен вызываться")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "!!! ??? ...")

    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert fake.calls == []
    assert read_journal()[0]["answer"] == REFUSAL_TEXT


@pytest.mark.parametrize(
    "content_type",
    [
        "application/json",
        "text/html",
        "text/plain; charset=windows-1251",
        "text/plain; charset=utf-16",
        "text/plain; charset=",
    ],
)
def test_endpoint_unsupported_media_type_is_415(
    monkeypatch, tmp_path, content_type
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка"})
    fake = FakeLLM("ответ")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, QUESTION, content_type=content_type)

    assert response.status_code == 415
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text
    assert fake.calls == []
    assert read_journal() == []


def test_endpoint_missing_content_type_is_415_and_invalid_body_400(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка"})
    fake = FakeLLM("ответ")

    with running_client(monkeypatch, fake, corpus) as client:
        missing = client.post("/ask", content=QUESTION.encode("utf-8"))
        wrong_bytes = client.post(
            "/ask",
            content=b"\xff\xfe",
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
        blank = client.post(
            "/ask",
            content=b"  \n\t ",
            headers={"Content-Type": "text/plain"},
        )

    assert missing.status_code == 415
    assert wrong_bytes.status_code == 400
    assert blank.status_code == 400
    for response in (missing, wrong_bytes, blank):
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
        assert response.text
    assert fake.calls == []
    assert read_journal() == []


def test_endpoint_content_type_case_insensitive_and_json_as_plain_text(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM(REFUSAL_TEXT)

    with running_client(monkeypatch, fake, corpus) as client:
        ok = post_question(client, QUESTION, content_type="Text/Plain; Charset=UTF-8")
        no_charset = post_question(
            client, '{"question": "кошка"}', content_type="TEXT/PLAIN"
        )

    assert ok.status_code == 200
    assert no_charset.status_code == 200
    assert len(fake.calls) == 2, "JSON с text/plain — обычный текст, а не 400"
    entries = read_journal()
    assert len(entries) == 2
    assert entries[0]["question"] == QUESTION
    assert entries[1]["question"] == '{"question": "кошка"}'


def test_endpoint_generation_error_is_502_and_journal_has_context(
    monkeypatch, tmp_path
):
    corpus = make_corpus(
        tmp_path / "docs", {"guide.md": "кошка Абсцисса живёт здесь"}
    )
    fake = FakeLLM(error=GenerationError("секретная причина 127.0.0.1"))

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка Абсцисса")

    assert response.status_code == 502
    assert response.text == GENERATION_ERROR_TEXT
    assert "секретная" not in response.text
    assert "127.0.0.1" not in response.text
    assert len(fake.calls) == 1
    entry = read_journal()[0]
    assert entry["question"] == "кошка Абсцисса"
    assert entry["queries"] == ["кошка Абсцисса"]
    assert entry["answer"] == GENERATION_ERROR_TEXT
    assert entry["found"][0]["context_id"] == 1
    assert entry["found"][0]["file"] == "guide.md"


@pytest.mark.parametrize(
    "bad_answer",
    [
        "Ответ без строки источников",
        "Ответ\nИсточники: [9]",
        "Ответ\nИсточники: [1] [9]",
        "Источники: [1]",
    ],
)
def test_endpoint_invalid_model_answer_is_502_without_leaking_text(
    monkeypatch, tmp_path, bad_answer
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM(bad_answer)

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка")

    assert response.status_code == 502
    assert response.text == INVALID_ANSWER_TEXT
    assert "Ответ" not in response.text
    assert "Источники" not in response.text
    entry = read_journal()[0]
    assert entry["answer"] == INVALID_ANSWER_TEXT
    assert entry["found"][0]["context_id"] == 1


def test_endpoint_too_many_digits_in_sources_is_502_without_leaking_text(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    number = "1" + "1" * 4999
    fake = FakeLLM(f"Секретный ответ\nИсточники: [{number}]")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка")

    assert response.status_code == 502
    assert response.text == INVALID_ANSWER_TEXT
    assert "Секретный" not in response.text
    entry = read_journal()[0]
    assert entry["question"] == "кошка"
    assert entry["answer"] == INVALID_ANSWER_TEXT
    assert entry["found"][0]["context_id"] == 1


def test_endpoint_total_timeout_is_504_and_logged(monkeypatch, tmp_path):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})

    class SlowLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            await asyncio.sleep(30)
            return "не дождёмся"

    fake = SlowLLM()
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.05)

    started = time.monotonic()
    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка")
    elapsed = time.monotonic() - started

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert elapsed < 3, "Общий лимит не ждёт 300 секунд"
    assert len(fake.calls) == 1
    entry = read_journal()[0]
    assert entry["answer"] == TIMEOUT_TEXT
    assert entry["found"][0]["context_id"] == 1


def test_endpoint_timeout_during_preparation_is_504_and_logged(
    monkeypatch, tmp_path
):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM("ответ")
    original_prepare = pipeline.prepare_question

    def slow_prepare(text, index, retrieval="simple"):
        time.sleep(0.01)
        return original_prepare(text, index, retrieval)

    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(pipeline, "prepare_question", slow_prepare)

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "совсем другое")

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert fake.calls == []
    entry = read_journal()[0]
    assert entry["question"] == "совсем другое"
    assert entry["queries"] == ["совсем другое"]
    assert entry["found"] == []
    assert entry["answer"] == TIMEOUT_TEXT


def test_timeout_does_not_affect_concurrent_request(monkeypatch, tmp_path):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM("Ответ\nИсточники: [1]")
    original_prepare = pipeline.prepare_question
    normal_timeout = pipeline.PROCESSING_TIMEOUT_SECONDS
    slow_started = threading.Event()

    def selective_prepare(text, index, retrieval="simple"):
        if "медленный" in text:
            slow_started.set()
            time.sleep(0.05)
        return original_prepare(text, index, retrieval)

    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(pipeline, "prepare_question", selective_prepare)

    with (
        running_client(monkeypatch, fake, corpus) as client,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        slow = pool.submit(post_question, client, "медленный вопрос")
        assert slow_started.wait(2)
        monkeypatch.setattr(
            pipeline, "PROCESSING_TIMEOUT_SECONDS", normal_timeout
        )
        healthy = pool.submit(post_question, client, "кошка")
        slow_response = slow.result()
        healthy_response = healthy.result()

    assert slow_response.status_code == 504
    assert slow_response.text == TIMEOUT_TEXT
    assert healthy_response.status_code == 200
    assert healthy_response.text == "Ответ\n\nИсточники:\nguide.md"
    entries = read_journal()
    assert [entry["question"] for entry in entries] == [
        "медленный вопрос",
        "кошка",
    ]
    assert entries[0]["answer"] == TIMEOUT_TEXT
    assert entries[1]["answer"] == "Ответ\n\nИсточники:\nguide.md"


def test_endpoint_journal_write_error_is_500(monkeypatch, tmp_path):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM("Ответ\nИсточники: [1]")

    def broken_write(*args, **kwargs):
        raise OSError("диск недоступен")

    monkeypatch.setattr(journal, "write_entry", broken_write)

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "кошка")

    assert response.status_code == 500
    assert response.text
    assert "Ответ" not in response.text
    assert "диск" not in response.text


def test_journal_appends_preserves_lines_and_escapes_line_separators(tmp_path):
    path = tmp_path / "logs" / "queries.jsonl"
    entry = {
        "question": "строка\nс переводом\u2028и\u2029разделителями\u0085",
        "queries": ["a\nb"],
        "found": [],
        "answer": "ответ\r\nвторая строка",
    }

    line = serialize_entry(entry)
    assert len(line.splitlines()) == 1
    assert json.loads(line) == entry

    write_entry({"question": "первый", "queries": [], "found": [], "answer": "1"}, path)
    write_entry({"question": "второй", "queries": [], "found": [], "answer": "2"}, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(item)["question"] for item in lines] == ["первый", "второй"]


def test_journal_concurrent_writes_are_not_mixed(tmp_path):
    path = tmp_path / "logs" / "queries.jsonl"
    entries = [
        {"question": f"вопрос {index}", "queries": [], "found": [], "answer": "ok"}
        for index in range(40)
    ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda entry: write_entry(entry, path), entries))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(entries)
    decoded = [json.loads(line) for line in lines]
    assert {item["question"] for item in decoded} == {
        entry["question"] for entry in entries
    }


def test_journal_entry_found_matches_model_context_ids(monkeypatch, tmp_path):
    corpus = make_corpus(
        tmp_path / "docs",
        {
            "one.md": "альфа общий",
            "two.md": "бета общий",
            "three.md": "гамма общий",
        },
    )
    fake = FakeLLM("Ответ\nИсточники: [1] [2]")

    with running_client(monkeypatch, fake, corpus) as client:
        response = post_question(client, "общий")

    assert response.status_code == 200
    entry = read_journal()[0]
    context_ids = {
        item["file"]: item["context_id"] for item in entry["found"]
    }
    assert all(value is not None for value in context_ids.values())
    system, user = fake.calls[0]
    for number in context_ids.values():
        assert f"[{number}] " in user
    assert total_bytes(system, user) <= MAX_CONTEXT_BYTES


def test_temporary_corpus_edit_restart_and_delete_change_result(
    monkeypatch, tmp_path
):
    corpus = make_corpus(
        tmp_path / "docs",
        {"guide.md": "старый факт альфа", "keep.md": "постоянный документ"},
    )

    def answer(system: str, user: str) -> str:
        if "новый факт" in user:
            return "Новый ответ\nИсточники: [1]"
        return "Старый ответ\nИсточники: [1]"

    first = FakeLLM(answer)
    with running_client(monkeypatch, first, corpus) as client:
        response = post_question(client, "факт альфа")
    assert response.status_code == 200
    assert response.text.startswith("Старый ответ")
    assert "старый факт альфа" in read_journal()[-1]["found"][0]["text"]

    (corpus / "guide.md").write_text("новый факт бета", encoding="utf-8")
    second = FakeLLM(answer)
    with running_client(monkeypatch, second, corpus) as client:
        response = post_question(client, "факт бета")
    assert response.status_code == 200
    assert response.text.startswith("Новый ответ")
    assert "новый факт бета" in read_journal()[-1]["found"][0]["text"]

    (corpus / "guide.md").unlink()
    third = FakeLLM("не должен вызываться")
    with running_client(monkeypatch, third, corpus) as client:
        response = post_question(client, "старый факт альфа")
    assert response.status_code == 200
    assert response.text == REFUSAL_TEXT
    assert third.calls == []
    last = read_journal()[-1]
    assert last["found"] == []
    assert "старый факт" not in json.dumps(last["found"], ensure_ascii=False)


def test_endpoint_sequential_requests_append_separate_lines(monkeypatch, tmp_path):
    corpus = make_corpus(tmp_path / "docs", {"guide.md": "кошка Абсцисса"})
    fake = FakeLLM("Ответ\nИсточники: [1]")

    with running_client(monkeypatch, fake, corpus) as client:
        first = post_question(client, "кошка")
        second = post_question(client, "Абсцисса")

    assert first.status_code == 200
    assert second.status_code == 200
    entries = read_journal()
    assert [entry["question"] for entry in entries] == ["кошка", "Абсцисса"]
    assert all(entry["answer"] == "Ответ\n\nИсточники:\nguide.md" for entry in entries)


def test_concurrent_requests_keep_found_context_and_journal_separate(
    monkeypatch, tmp_path
):
    corpus = make_corpus(
        tmp_path / "docs",
        {"a.md": "альфа общий", "b.md": "бета общий"},
    )

    def answer(system: str, user: str) -> str:
        if "альфа" in user:
            return "Ответ альфа\nИсточники: [1]"
        return "Ответ бета\nИсточники: [1]"

    fake = FakeLLM(answer)
    questions = ["альфа", "бета"] * 5
    with (
        running_client(monkeypatch, fake, corpus) as client,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        responses = list(
            pool.map(
                lambda question: post_question(client, question), questions
            )
        )

    assert all(response.status_code == 200 for response in responses)
    entries = read_journal()
    assert len(entries) == len(questions)
    assert len(fake.calls) == len(questions)
    for entry in entries:
        question = entry["question"]
        expected_file = "a.md" if question == "альфа" else "b.md"
        assert entry["queries"] == [question]
        assert entry["found"] == [
            {
                "file": expected_file,
                "start": 0,
                "text": f"{question} общий",
                "score": 1,
                "context_id": 1,
            }
        ]
        assert entry["answer"] == f"Ответ {question}\n\nИсточники:\n{expected_file}"
    assert len(journal.JOURNAL_PATH.read_text(encoding="utf-8").splitlines()) == 10


def test_answer_question_direct_with_fake_llm_no_selected_fragments():
    fake = FakeLLM("ответ")
    index = [Fragment("doc.md", 0, "совсем другое")]

    outcome = asyncio.run(
        answer_question("неизвестный вопрос", index, fake, retrieval="simple")
    )

    assert outcome.status_code == 200
    assert outcome.body == REFUSAL_TEXT
    assert fake.calls == []
    assert outcome.found == []


def test_query_helpers_edge_cases():
    assert token_set("Ёлка-ёж_123") == {"елка", "еж", "123"}
    assert split_sentences("Первое. Второе! Третье?\nЧетвёртое") == [
        "Первое.",
        "Второе!",
        "Третье?",
        "Четвёртое",
    ]
    assert email_windows("") == []
    assert fit_question_texts([], 10) == ""
    assert len(fit_question_texts(["я" * 2000], 100).encode("utf-8")) <= 100


# --- Защита лидера после RRF (011-bm25-guard) ---


@pytest.mark.parametrize("retrieval", [None, "bm25-guard"], ids=["default", "explicit"])
def test_endpoint_bm25_guard_promotes_lost_leader_and_logs_final_order(
    monkeypatch, retrieval,
):
    index = guard_index()
    question = "альфа общий"
    rewrite = "бета общий"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    if retrieval is None:
        monkeypatch.delenv("RETRIEVAL")
    else:
        monkeypatch.setenv("RETRIEVAL", retrieval)
    monkeypatch.setattr(pipeline, "search", counting_search)

    with running_index_client(monkeypatch, fake, index) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nalpha.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert searches == [[question], [rewrite]], "Ровно два поиска без повторов"
    assert fake.calls[0] == (REWRITE_SYSTEM_PROMPT, question)
    assert fake.calls[1][0] == SYSTEM_PROMPT
    assert question_from_prompt(fake.calls[1][1]) == question
    assert rewrite not in fake.calls[1][1]
    assert index[0].text in fake.calls[1][1]
    assert index[2].text in fake.calls[1][1]
    assert fake.calls[1][1].count(index[2].text) == 1
    assert index[1].text not in fake.calls[1][1]

    entry = read_journal()[0]
    assert entry["question"] == question
    assert entry["queries"] == [question, rewrite]
    assert entry["answer"] == response.text
    expected = [
        ("alpha.md", 0, 1 / 61 + 1, 1),
        ("common1.md", 0, 2 / 62, 2),
        ("common2.md", 0, 2 / 63, None),
        ("beta.md", 0, 1 / 61, None),
    ]
    assert len(entry["found"]) == len(expected)
    assert len(
        {(item["file"], item["start"]) for item in entry["found"]}
    ) == len(expected)
    for item, (file, start, score, context_id) in zip(
        entry["found"], expected
    ):
        assert (item["file"], item["start"]) == (file, start)
        assert item["score"] == pytest.approx(score, rel=1e-12)
        assert item["context_id"] == context_id
        assert item["text"] == next(
            fragment.text
            for fragment in index
            if fragment.file == file
        )


def test_endpoint_bm25_guard_keeps_order_when_leader_selected_below_fifth(
    monkeypatch,
):
    index = guard_index(size=100, bridges=5)
    question = "альфа общий"
    rewrite = "бета общий"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-guard")

    with running_index_client(monkeypatch, fake, index) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\ncommon1.md"
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    expected_names = [
        *[f"common{number}.md" for number in range(1, 6)],
        "alpha.md",
        "beta.md",
    ]
    assert [item["file"] for item in entry["found"]] == expected_names
    expected_scores = [
        *[2 / (60 + number + 1) for number in range(1, 6)],
        1 / 61,
        1 / 61,
    ]
    assert [item["score"] for item in entry["found"]] == pytest.approx(
        expected_scores, rel=1e-12
    )
    assert [item["context_id"] for item in entry["found"]] == list(
        range(1, 8)
    )


def test_endpoint_bm25_guard_hint_error_falls_back_to_bm25(
    monkeypatch, caplog
):
    index = guard_index()
    question = "альфа общий"

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            raise GenerationError("секретная причина 127.0.0.1")
        return "Ответ.\nИсточники: [1]"

    fake = FakeLLM(respond)
    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setenv("RETRIEVAL", "bm25-guard")
    monkeypatch.setattr(pipeline, "search", counting_search)

    with caplog.at_level(logging.INFO), running_index_client(
        monkeypatch, fake, index
    ) as client:
        response = post_question(client, question)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nalpha.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    assert searches == [[question]], "Второй поиск ради защиты не нужен"
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    expected = search(index, [question], "bm25")
    assert [(item["file"], item["start"]) for item in entry["found"]] == [
        (item.file, item.start) for item in expected
    ]
    assert [item["score"] for item in entry["found"]] == pytest.approx(
        [item.score for item in expected], rel=1e-12
    )
    assert [item["context_id"] for item in entry["found"]] == [
        1,
        2,
        None,
    ]
    messages = fallback_messages(caplog)
    assert messages == [fallback_message(pipeline.FALLBACK_REASON_GENERATION)]
    assert "секретная" not in messages[0]


def test_endpoint_bm25_guard_local_hint_timeout_falls_back_to_bm25(
    monkeypatch, caplog
):
    index = guard_index()
    question = "альфа общий"

    class SlowHintLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                await asyncio.sleep(30)
                return "бета общий"
            return "Ответ.\nИсточники: [1]"

    fake = SlowHintLLM()
    original_search = pipeline.search
    searches: list[list[str]] = []

    def counting_search(index, queries, retrieval="simple"):
        searches.append(list(queries))
        return original_search(index, queries, retrieval)

    monkeypatch.setenv("RETRIEVAL", "bm25-guard")
    monkeypatch.setattr(pipeline, "search", counting_search)
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.1)

    started = time.monotonic()
    with caplog.at_level(logging.INFO), running_index_client(
        monkeypatch, fake, index
    ) as client:
        response = post_question(client, question)
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nalpha.md"
    assert elapsed < 3
    assert len(fake.calls) == 2
    assert [system for system, _ in fake.calls] == [
        REWRITE_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
    ]
    assert searches == [[question]]
    entry = read_journal()[0]
    assert entry["queries"] == [question]
    messages = fallback_messages(caplog)
    assert messages == [
        fallback_message(pipeline.FALLBACK_REASON_TIME_TIMEOUT)
    ]


def test_endpoint_bm25_guard_long_email_without_requests_keeps_reserve(
    monkeypatch,
):
    index = guard_index(size=3_500)
    email = ("Альфа общий. " * 100).strip()
    assert len(email.encode("utf-8")) > 2048
    assert extract_requests(split_sentences(email)) == []
    rewrite = "бета общий"
    fake = rewrite_fake(rewrite, "Ответ.\nИсточники: [1]")
    monkeypatch.setenv("RETRIEVAL", "bm25-guard")

    with running_index_client(monkeypatch, fake, index) as client:
        response = post_question(client, email)

    assert response.status_code == 200
    assert response.text == "Ответ.\n\nИсточники:\nalpha.md"
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    rewrite_system, rewrite_user = fake.calls[0]
    assert rewrite_system == REWRITE_SYSTEM_PROMPT
    answer_system, answer_user = fake.calls[1]
    assert answer_system == SYSTEM_PROMPT
    entry = read_journal()[0]
    assert entry["queries"] == [*email_windows(email), rewrite]
    assert [(item["file"], item["context_id"]) for item in entry["found"]] == [
        ("alpha.md", 1),
        ("common1.md", 2),
        ("common2.md", None),
        ("beta.md", None),
    ]
    expected_question = select_fallback_question(
        email,
        "\n".join(
            item["text"]
            for item in entry["found"]
            if item["context_id"] is not None
        ),
    )
    assert rewrite_user == expected_question
    assert question_from_prompt(answer_user) == expected_question
    assert total_bytes(SYSTEM_PROMPT, answer_user) <= MAX_CONTEXT_BYTES
    assert rewrite not in answer_user


def test_endpoint_bm25_guard_answer_error_keeps_guard_and_journal(
    monkeypatch,
):
    index = guard_index()
    question = "альфа общий"
    rewrite = "бета общий"

    def respond(system: str, user: str) -> str:
        if system == REWRITE_SYSTEM_PROMPT:
            return rewrite
        raise GenerationError("секретная причина")

    fake = FakeLLM(respond)
    monkeypatch.setenv("RETRIEVAL", "bm25-guard")

    with running_index_client(monkeypatch, fake, index) as client:
        response = post_question(client, question)

    assert response.status_code == 502
    assert response.text == GENERATION_ERROR_TEXT
    assert len(fake.calls) == 2
    assert fake.max_tokens == [128, 2048]
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    assert [item["file"] for item in entry["found"]] == [
        "alpha.md",
        "common1.md",
        "common2.md",
        "beta.md",
    ]
    assert [item["context_id"] for item in entry["found"]] == [
        1,
        2,
        None,
        None,
    ]
    assert entry["found"][0]["score"] == pytest.approx(
        1 / 61 + 1, rel=1e-12
    )
    assert entry["answer"] == GENERATION_ERROR_TEXT


def test_endpoint_bm25_guard_total_timeout_includes_both_calls(
    monkeypatch,
):
    index = guard_index()
    question = "альфа общий"
    rewrite = "бета общий"

    class SlowAnswerLLM(FakeLLM):
        async def generate(
            self, system: str, user: str, *, max_tokens: int = MAX_TOKENS
        ) -> str:
            self.calls.append((system, user))
            self.max_tokens.append(max_tokens)
            if system == REWRITE_SYSTEM_PROMPT:
                return rewrite
            await asyncio.sleep(30)
            return "не дождёмся"

    fake = SlowAnswerLLM()
    monkeypatch.setenv("RETRIEVAL", "bm25-guard")
    monkeypatch.setattr(pipeline, "PROCESSING_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(pipeline, "GENERATION_TIMEOUT_SECONDS", 0.1)

    started = time.monotonic()
    with running_index_client(monkeypatch, fake, index) as client:
        response = post_question(client, question)
    elapsed = time.monotonic() - started

    assert response.status_code == 504
    assert response.text == TIMEOUT_TEXT
    assert elapsed < 3
    assert len(fake.calls) == 2
    assert [system for system, _ in fake.calls] == [
        REWRITE_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
    ]
    entry = read_journal()[0]
    assert entry["queries"] == [question, rewrite]
    assert [item["file"] for item in entry["found"]] == [
        "alpha.md",
        "common1.md",
        "common2.md",
        "beta.md",
    ]
    assert [item["context_id"] for item in entry["found"]] == [
        1,
        2,
        None,
        None,
    ]
    assert entry["answer"] == TIMEOUT_TEXT
