"""Exercise the exact adapter/backend path before exposing the public API."""

from __future__ import annotations

import asyncio
import os

from .adapter import SystemOneEngine
from .lingdt_backend import LingDTSGLangBackend
from .systemone import parse_request


def _warmup_payloads() -> tuple[dict, dict, dict]:
    # The model selects fused-recurrent KDA at <=64 tokens and chunk-KDA above
    # that threshold, so exercise both branches plus the batched API shape.
    short_choice = {
        "type": "choice",
        "instructions": "Choose.",
        "criteria": {"a": "Yes", "b": "No"},
    }
    state = "startup kernel warmup " * 40
    choice = {
        "type": "choice",
        "instructions": "Choose the option that matches the warmup evidence.",
        "criteria": {
            "warmup": "This is a startup warmup request.",
            "production": "This is a normal production request.",
        },
    }
    binary = {
        "type": "noul",
        "instructions": "Is this request only checking startup readiness?",
        "criteria": {"true": "Yes", "false": "No"},
    }
    return (
        {"state": "ready", "questions": {"choice": short_choice}},
        {"state": state, "questions": {"choice": choice}},
        {"state": state, "questions": {"choice": choice, "binary": binary}},
    )


async def warmup() -> None:
    timeout = float(os.getenv("SGLANG_WARMUP_TIMEOUT", "1800"))
    base_url = os.getenv("SGLANG_URL", "http://127.0.0.1:30000")
    model_dir = os.getenv("MODEL_DIR", "/opt/model")
    max_input_tokens = int(os.getenv("MAX_INPUT_TOKENS", "16384"))
    max_questions = int(os.getenv("MAX_QUESTIONS", "128"))

    backend = LingDTSGLangBackend(
        model_dir=model_dir,
        base_url=base_url,
        max_input_tokens=max_input_tokens,
        timeout_seconds=timeout,
    )
    engine = SystemOneEngine(
        backend,
        model_name=os.getenv("MODEL_NAME", "lingdt-decision-fast-1.0"),
        max_questions=max_questions,
        max_options=255,
    )
    try:
        async with asyncio.timeout(timeout):
            short_request, long_request, batch_request = _warmup_payloads()

            # Verify tokenized lengths rather than assuming word count maps to
            # the model's 64-token KDA branch threshold.
            short_parsed = parse_request(short_request, max_questions=max_questions)
            short_rows = backend.build_rows(short_parsed.state_text, short_parsed.questions)
            if len(short_rows) != 1 or len(short_rows[0]) > 64:
                raise RuntimeError("short warmup did not stay on the <=64-token KDA path")
            long_parsed = parse_request(long_request, max_questions=max_questions)
            long_rows = backend.build_rows(long_parsed.state_text, long_parsed.questions)
            if len(long_rows) != 1 or len(long_rows[0]) <= 64:
                raise RuntimeError("long warmup did not reach the >64-token KDA path")

            for label, payload, expected in (
                ("short single-question", short_request, {"choice"}),
                ("long single-question", long_request, {"choice"}),
                ("multi-question batch", batch_request, {"choice", "binary"}),
            ):
                result = await engine.decide(payload)
                if set(result.get("answers", {})) != expected:
                    raise RuntimeError(f"{label} warmup returned an invalid response")
    finally:
        await backend.close()

    print(
        "SGLang inference warmup passed: short/long KDA paths and batched request",
        flush=True,
    )


def main() -> None:
    asyncio.run(warmup())


if __name__ == "__main__":
    main()
