import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from app.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings.model_validate(os.environ)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/ready", response_class=PlainTextResponse)
async def ready() -> str:
    return "ok"
