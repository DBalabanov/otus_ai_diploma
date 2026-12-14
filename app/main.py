import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.generation.client import LLMClient
from app.indexing.build import CORPUS_DIR, build_index

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.model_validate(os.environ)
    app.state.settings = settings
    app.state.index = build_index(CORPUS_DIR)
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
