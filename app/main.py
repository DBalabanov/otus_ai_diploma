from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.generation.client import LLMClient
from app.indexing.build import CORPUS_DIR, build_index
from app.rag import journal
from app.rag.pipeline import answer_question

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"

BAD_REQUEST_TEXT = "Некорректный запрос: нужен непустой текст в кодировке UTF-8"
UNSUPPORTED_TYPE_TEXT = (
    "Неподдерживаемый тип запроса: нужен text/plain в кодировке UTF-8"
)
JOURNAL_ERROR_TEXT = "Не удалось сохранить запрос в журнал"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.model_validate(os.environ)
    app.state.settings = settings
    app.state.index = build_index(CORPUS_DIR, retrieval=settings.retrieval)
    app.state.llm = LLMClient(
        base_url=str(settings.llm_base_url), model=settings.llm_model
    )
    try:
        yield
    finally:
        await app.state.llm.aclose()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=FileResponse, include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/ready", response_class=PlainTextResponse)
async def ready() -> str:
    return "ok"


@app.post("/ask", response_class=PlainTextResponse)
async def ask(request: Request) -> PlainTextResponse:
    content_type = _parse_content_type(request.headers.get("content-type"))
    if (
        content_type is None
        or content_type[0] != "text/plain"
        or content_type[1].get("charset", "utf-8") != "utf-8"
    ):
        return PlainTextResponse(UNSUPPORTED_TYPE_TEXT, status_code=415)

    try:
        question = (await request.body()).decode("utf-8")
    except UnicodeDecodeError:
        return PlainTextResponse(BAD_REQUEST_TEXT, status_code=400)
    if not question.strip():
        return PlainTextResponse(BAD_REQUEST_TEXT, status_code=400)

    outcome = await answer_question(
        question,
        request.app.state.index,
        request.app.state.llm,
        retrieval=request.app.state.settings.retrieval,
    )
    try:
        journal.write_entry(outcome.journal_entry(question))
    except OSError:
        return PlainTextResponse(JOURNAL_ERROR_TEXT, status_code=500)
    return PlainTextResponse(outcome.body, status_code=outcome.status_code)


def _parse_content_type(header: str | None) -> tuple[str, dict[str, str]] | None:
    if header is None:
        return None
    parts = header.split(";")
    media_type = parts[0].strip().lower()
    if not media_type:
        return None
    params: dict[str, str] = {}
    for part in parts[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        params[key] = value.lower()
    return media_type, params
