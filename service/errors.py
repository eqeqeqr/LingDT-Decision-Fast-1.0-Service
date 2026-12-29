"""Service-layer exceptions with stable HTTP error metadata."""

from __future__ import annotations

from typing import Sequence


class ServiceError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int,
        loc: Sequence[str] = ("body",),
        error_type: str = "value_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = int(status)
        self.loc = list(loc)
        self.error_type = error_type


class BodyError(ServiceError):
    def __init__(self, message: str, loc: Sequence[str] = ("body",)) -> None:
        super().__init__(message, status=400, loc=loc)


class QuestionError(ServiceError):
    def __init__(self, message: str, loc: Sequence[str] = ("body", "questions")) -> None:
        super().__init__(message, status=422, loc=loc)


class BackendError(ServiceError):
    def __init__(self, message: str, *, status: int = 503) -> None:
        super().__init__(
            message,
            status=status,
            loc=("backend",),
            error_type="backend_error",
        )
