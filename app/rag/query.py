"""Разбор вопроса и длинного письма на поисковые запросы и текст для модели."""

from __future__ import annotations

from app.rag.search import token_set

SHORT_QUESTION_MAX_BYTES = 2_048
QUESTION_MAX_BYTES = 2_048
EMAIL_WINDOW_CHARS = 1_600
EMAIL_STEP_CHARS = EMAIL_WINDOW_CHARS - 400

# Слова обращения для просьб без вопросительного знака.
REQUEST_WORDS = frozenset(
    {"прошу", "подскажите", "скажите", "уточните", "назовите"}
)


def utf8_length(text: str) -> int:
    return len(text.encode("utf-8"))


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Обрезать текст по границе символа, не разрывая кодировку UTF-8."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", "ignore")


def split_sentences(text: str) -> list[str]:
    """Разделить письмо на полные предложения по `.`, `!`, `?` и переводу строки."""
    sentences: list[str] = []
    buffer: list[str] = []
    index = 0
    length = len(text)

    def flush() -> None:
        sentence = "".join(buffer).strip()
        buffer.clear()
        if sentence:
            sentences.append(sentence)

    while index < length:
        char = text[index]
        if char in "\r\n":
            flush()
            while index < length and text[index] in "\r\n":
                index += 1
            continue
        buffer.append(char)
        if char in ".!?":
            if (
                char == "."
                and 0 < index < length - 1
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()
            ):
                index += 1
                continue
            index += 1
            while index < length and text[index] in ".!?":
                buffer.append(text[index])
                index += 1
            flush()
            continue
        index += 1
    flush()
    return sentences


def extract_requests(sentences: list[str]) -> list[str]:
    """Выделить вопросы с `?` и просьбы по целым словам обращения без повторов."""
    requests: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        if "?" in sentence or token_set(sentence) & REQUEST_WORDS:
            candidate = sentence
        else:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        requests.append(candidate)
    return requests


def email_windows(text: str) -> list[str]:
    """Непустые окна письма по 1 600 символов с перекрытием 400."""
    windows: list[str] = []
    start = 0
    length = len(text)
    while True:
        window = text[start : start + EMAIL_WINDOW_CHARS]
        if window.strip():
            windows.append(window)
        if start + EMAIL_WINDOW_CHARS >= length:
            return windows
        start += EMAIL_STEP_CHARS


def fit_question_texts(
    texts: list[str], budget: int = QUESTION_MAX_BYTES
) -> str:
    """Собрать текст вопроса для модели в порядке следования в пределах бюджета."""
    chosen: list[str] = []
    used = 0
    for text in texts:
        added = utf8_length(text) + (1 if chosen else 0)
        if used + added <= budget:
            chosen.append(text)
            used += added
    if chosen:
        return "\n".join(chosen)
    if not texts:
        return ""
    return truncate_utf8(texts[0], budget)


def fallback_sentences(text: str) -> list[str]:
    """Разные предложения письма в исходном порядке."""
    unique: list[str] = []
    seen: set[str] = set()
    for sentence in split_sentences(text):
        if sentence in seen:
            continue
        seen.add(sentence)
        unique.append(sentence)
    if not unique and text.strip():
        unique.append(text.strip())
    return unique


def select_fallback_question(
    text: str, fragment_text: str, budget: int = QUESTION_MAX_BYTES
) -> str:
    """Отобрать предложения письма по общим словам с найденными фрагментами."""
    sentences = fallback_sentences(text)
    if not sentences:
        return truncate_utf8(text.strip(), budget)
    fragment_tokens = token_set(fragment_text)
    ranked = [
        (-len(token_set(sentence) & fragment_tokens), position, sentence)
        for position, sentence in enumerate(sentences)
    ]
    ranked.sort(key=lambda item: (item[0], item[1]))

    chosen: list[int] = []
    used = 0
    for _, position, sentence in ranked:
        added = utf8_length(sentence) + (1 if chosen else 0)
        if used + added <= budget:
            chosen.append(position)
            used += added
    if not chosen:
        return truncate_utf8(ranked[0][2], budget)
    chosen.sort()
    return "\n".join(sentences[position] for position in chosen)
