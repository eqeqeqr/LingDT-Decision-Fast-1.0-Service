"""SGLang /encode client and LingDT packed-row encoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from .adapter import BackendResult
from .errors import BackendError, QuestionError
from .systemone import QuestionPlan

SINGLE_DECIDE_ID = 157153
JEV_OPTION_ID = 157156
JEV_OPTION_CLOSE_ID = 157157
CONTROL_TOKENS = (
    "<single_decide>",
    "<slot_decide>",
    "<jev_option>",
    "</jev_option>",
    "<arg_value>",
    "</arg_value>",
    "<arg_key>",
)


def _escape_control_tokens(text: str) -> str:
    for token in CONTROL_TOKENS:
        text = text.replace(token, token.replace("<", "<\u200b", 1))
    return text


class LingDTSGLangBackend:
    def __init__(
        self,
        *,
        model_dir: str,
        base_url: str,
        max_input_tokens: int = 16384,
        timeout_seconds: float = 600.0,
    ) -> None:
        try:
            import httpx
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(f"service dependency is missing: {exc}") from exc

        path = Path(model_dir)
        if not path.is_dir():
            raise RuntimeError(f"model directory does not exist: {path}")
        self.model_dir = path
        self.max_input_tokens = int(max_input_tokens)
        self._httpx = httpx
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_seconds),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            trust_remote_code=True,
            local_files_only=True,
        )
        self._verify_control_tokens()

    def _verify_control_tokens(self) -> None:
        expected = {
            "<single_decide>": SINGLE_DECIDE_ID,
            "<jev_option>": JEV_OPTION_ID,
            "</jev_option>": JEV_OPTION_CLOSE_ID,
        }
        for literal, token_id in expected.items():
            encoded = self.tokenizer.encode(literal, add_special_tokens=False)
            if encoded != [token_id]:
                raise RuntimeError(
                    f"tokenizer maps {literal!r} to {encoded}, expected [{token_id}]"
                )

    def _token_ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def build_rows(
        self,
        state_text: str,
        questions: Sequence[QuestionPlan],
    ) -> list[list[int]]:
        evidence = _escape_control_tokens(state_text) if state_text else "(none)"
        state_prefix = f"Evidence:\n{evidence}\n\n"
        rows: list[list[int]] = []

        for plan in questions:
            instructions = _escape_control_tokens(plan.instructions)
            ids = self._token_ids(
                state_prefix + f"Question: {instructions}\nOptions:\n"
            )
            for option in plan.option_texts:
                ids.append(JEV_OPTION_ID)
                ids.extend(self._token_ids(_escape_control_tokens(option)))
                ids.append(JEV_OPTION_CLOSE_ID)
            ids.append(SINGLE_DECIDE_ID)

            if len(ids) > self.max_input_tokens:
                raise QuestionError(
                    f"question {plan.key!r} has {len(ids)} tokens; maximum is {self.max_input_tokens}",
                    ("body", "questions", plan.key),
                )
            rows.append(ids)
        return rows

    async def infer(self, rows: Sequence[Sequence[int]]) -> list[BackendResult]:
        if not rows:
            return []
        # SGLang 0.5.10 treats [[...]] as a batch of size one, a path with a
        # known embedding-endpoint bug. Send the common one-question case as
        # one row and reserve the batched shape for two or more questions.
        input_ids: list[int] | list[list[int]]
        if len(rows) == 1:
            input_ids = list(rows[0])
        else:
            input_ids = [list(row) for row in rows]
        payload = {"input_ids": input_ids}
        try:
            response = await self.client.post("/encode", json=payload)
        except self._httpx.TimeoutException as exc:
            raise BackendError("LingDT backend timed out", status=504) from exc
        except self._httpx.HTTPError as exc:
            raise BackendError(f"LingDT backend is unavailable: {exc}") from exc

        if response.status_code >= 500:
            text = response.text[:500]
            status = 503 if "memory" in text.lower() or "cuda" in text.lower() else 502
            raise BackendError(
                f"LingDT backend returned HTTP {response.status_code}: {text}",
                status=status,
            )
        if response.status_code >= 400:
            raise BackendError(
                f"LingDT backend rejected the request: {response.text[:500]}",
                status=502,
            )

        try:
            data: Any = response.json()
        except ValueError as exc:
            raise BackendError("LingDT backend returned invalid JSON", status=502) from exc

        items = data if isinstance(data, list) else [data]
        results: list[BackendResult] = []
        for index, item in enumerate(items):
            if not isinstance(item, dict) or "embedding" not in item:
                raise BackendError(
                    f"LingDT backend row {index} has no embedding",
                    status=502,
                )
            embedding = item["embedding"]
            if not isinstance(embedding, list):
                raise BackendError(
                    f"LingDT backend row {index} embedding is not a list",
                    status=502,
                )
            try:
                vector = tuple(float(value) for value in embedding)
            except (TypeError, ValueError) as exc:
                raise BackendError(
                    f"LingDT backend row {index} contains invalid values",
                    status=502,
                ) from exc
            if not all(math.isfinite(value) for value in vector):
                raise BackendError(
                    f"LingDT backend row {index} contains non-finite values",
                    status=502,
                )
            meta = item.get("meta_info") if isinstance(item.get("meta_info"), dict) else {}
            prompt_tokens = meta.get("prompt_tokens", len(rows[index]) if index < len(rows) else 0)
            try:
                prompt_tokens = int(prompt_tokens)
            except (TypeError, ValueError):
                prompt_tokens = len(rows[index]) if index < len(rows) else 0
            results.append(BackendResult(vector, prompt_tokens))
        return results

    async def health(self) -> bool:
        try:
            response = await self.client.get("/health", timeout=5.0)
            return response.status_code == 200
        except self._httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self.client.aclose()
