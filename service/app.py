"""Public FastAPI service exposing the TypeSafe/SystemOne interface."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .adapter import SystemOneEngine
from .errors import BackendError, BodyError, ServiceError
from .lingdt_backend import LingDTSGLangBackend

MODEL_NAME = os.getenv("MODEL_NAME", "lingdt-decision-fast-1.0")
MODEL_RELEASE_DATE = os.getenv("MODEL_RELEASE_DATE", "2026-12-08")


def _integer_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _response(status: int, payload: dict, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=payload,
        headers={"x-typesafe-request-id": request_id},
    )


def _error(exc: ServiceError, request_id: str) -> JSONResponse:
    return _response(
        exc.status,
        {
            "error": exc.message,
            "detail": [
                {
                    "loc": exc.loc,
                    "msg": exc.message,
                    "type": exc.error_type,
                }
            ],
        },
        request_id,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = LingDTSGLangBackend(
        model_dir=os.getenv("MODEL_DIR", "/opt/model"),
        base_url=os.getenv("SGLANG_URL", "http://127.0.0.1:30000"),
        max_input_tokens=_integer_env("MAX_INPUT_TOKENS", 16384),
        timeout_seconds=float(os.getenv("BACKEND_TIMEOUT_SECONDS", "600")),
    )
    app.state.engine = SystemOneEngine(
        backend,
        model_name=MODEL_NAME,
        max_questions=_integer_env("MAX_QUESTIONS", 128),
        max_options=255,
    )
    try:
        yield
    finally:
        await backend.close()


app = FastAPI(
    title="LingDT Decision Fast SystemOne Service",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)


@app.post("/v1/systemone")
async def systemone(request: Request):
    request_id = uuid.uuid4().hex
    try:
        raw = await request.body()
        try:
            body = json.loads(raw or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BodyError(f"invalid JSON body: {exc}") from exc

        started = time.perf_counter()
        payload = await request.app.state.engine.decide(body)
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        return _response(200, payload, request_id)
    except ServiceError as exc:
        return _error(exc, request_id)
    except Exception as exc:
        return _error(
            BackendError(f"{type(exc).__name__}: {str(exc)[:300]}", status=500),
            request_id,
        )


@app.get("/health")
@app.get("/v1/health")
async def health(request: Request):
    request_id = uuid.uuid4().hex
    engine: SystemOneEngine = request.app.state.engine
    ready = await engine.backend.health()
    return _response(
        200 if ready else 503,
        {
            "status": "ok" if ready else "starting",
            "model": MODEL_NAME,
            "backend": "sglang",
            "backend_ready": ready,
            "images": False,
            "systemone": True,
            "prompt_format": "lingdt_packed_choice_v1",
            "max_input_tokens": _integer_env("MAX_INPUT_TOKENS", 16384),
        },
        request_id,
    )


@app.get("/v1/models")
async def models():
    request_id = uuid.uuid4().hex
    return _response(
        200,
        {
            "models": [
                {
                    "name": MODEL_NAME,
                    "description": "LingDT non-autoregressive decision model with SystemOne adapter",
                    "release_date": MODEL_RELEASE_DATE,
                }
            ]
        },
        request_id,
    )
