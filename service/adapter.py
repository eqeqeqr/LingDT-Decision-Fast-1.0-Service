"""Orchestrate SystemOne parsing, LingDT inference, and response decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .errors import BackendError, QuestionError
from .scoring import ModelProtocolError, answer_from_embedding
from .systemone import QuestionPlan, parse_request


@dataclass(frozen=True)
class BackendResult:
    embedding: tuple[float, ...]
    prompt_tokens: int


class DecisionBackend(Protocol):
    def build_rows(
        self,
        state_text: str,
        questions: Sequence[QuestionPlan],
    ) -> list[list[int]]: ...

    async def infer(self, rows: Sequence[Sequence[int]]) -> list[BackendResult]: ...

    async def health(self) -> bool: ...

    async def close(self) -> None: ...


class SystemOneEngine:
    def __init__(
        self,
        backend: DecisionBackend,
        *,
        model_name: str,
        max_questions: int = 128,
        max_options: int = 255,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.max_questions = max_questions
        self.max_options = max_options

    async def decide(self, body: Any) -> dict:
        request = parse_request(
            body,
            max_questions=self.max_questions,
            max_options=self.max_options,
        )
        pending = tuple(
            plan
            for plan in request.questions
            if not (plan.kind == "choice" and len(plan.option_ids) == 1)
        )
        try:
            rows = self.backend.build_rows(request.state_text, pending)
        except QuestionError:
            raise
        except Exception as exc:
            raise QuestionError(f"could not encode request: {exc}") from exc

        try:
            results = await self.backend.infer(rows)
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"LingDT backend request failed: {exc}") from exc

        if len(results) != len(pending):
            raise BackendError(
                f"LingDT backend returned {len(results)} rows for {len(pending)} questions",
                status=502,
            )

        inferred: dict[str, dict] = {}
        for plan, result in zip(pending, results):
            try:
                inferred[plan.key] = answer_from_embedding(plan, result.embedding)
            except ModelProtocolError as exc:
                raise BackendError(
                    f"LingDT protocol error for question {plan.key!r}: {exc}",
                    status=502,
                ) from exc

        answers: dict[str, dict] = {}
        for plan in request.questions:
            if plan.key in inferred:
                answers[plan.key] = inferred[plan.key]
            else:
                sole = plan.option_ids[0]
                answers[plan.key] = {
                    "type": "choice",
                    "choice": sole,
                    "confidence": 1.0,
                    "probabilities": {sole: 1.0},
                }

        return {
            "answers": answers,
            "usage": {
                "input_tokens": sum(result.prompt_tokens for result in results),
                "output_tokens": 0,
            },
            "model": self.model_name,
        }
