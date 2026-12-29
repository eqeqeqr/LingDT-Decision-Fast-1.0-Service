"""Parse the TypeSafe/SystemOne request shape into LingDT decision plans."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import BodyError, QuestionError

DEFAULT_NOUL_QUESTION = "Which answer fits the evidence?"
POSITIONS_FROM = 8
MAX_LEVELS = 10
DEFAULT_MAX_OPTIONS = 255
_LABEL_ONLY = re.compile(
    r"\(?[a-z][).]?|\(?\d{1,3}[).]?|opt(?:ion)?[_ ]?\d{1,3}",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QuestionPlan:
    key: str
    kind: str
    instructions: str
    option_ids: tuple[str, ...]
    option_texts: tuple[str, ...]
    legend_values: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ParsedRequest:
    state_text: str
    questions: tuple[QuestionPlan, ...]


def _positions(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _positions(item) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) < POSITIONS_FROM:
            return [_positions(item) for item in value]
        return [
            {"_index": index, **_positions(item)}
            if isinstance(item, dict)
            else {"_index": index, "value": _positions(item)}
            for index, item in enumerate(value)
        ]
    return value


def state_as_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if state is None or state == {} or state == []:
        return ""
    try:
        return json.dumps(
            _positions(state),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise BodyError(f"state is not JSON serializable: {exc}", ("body", "state")) from exc


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":")).strip()
        except (TypeError, ValueError) as exc:
            raise QuestionError(f"value is not JSON serializable: {exc}") from exc
    return text or None


def _level_keys(scale: Mapping[Any, Any]) -> list[Any]:
    try:
        return sorted(scale, key=float)
    except (TypeError, ValueError):
        return list(scale)


def _score_levels(criteria: Any) -> list[Any]:
    if isinstance(criteria, dict):
        return [criteria[key] for key in _level_keys(criteria)]
    if isinstance(criteria, (list, tuple)):
        return list(criteria)
    raise QuestionError("a score question requires criteria/options as an object or list")


def _normalize_pairs(kind: str, criteria: Any) -> list[tuple[str, str | None]]:
    if kind == "choice":
        if isinstance(criteria, (list, tuple)):
            unique = dict.fromkeys(str(item) for item in criteria)
            return [(item, None) for item in unique]
        if isinstance(criteria, dict):
            return [(str(key), _text_or_none(value)) for key, value in criteria.items()]
        raise QuestionError("a choice question requires criteria/options as an object or list")

    if kind == "score":
        levels = _score_levels(criteria)
        return [(str(index), _text_or_none(value)) for index, value in enumerate(levels)]

    if kind == "noul":
        values = criteria if isinstance(criteria, dict) else {}
        yes = values["true"] if "true" in values else values.get(True)
        no = values["false"] if "false" in values else values.get(False)
        return [("true", _text_or_none(yes)), ("false", _text_or_none(no))]

    raise QuestionError(f"unknown question type {kind!r}")


def _render_options(kind: str, pairs: Sequence[tuple[str, str | None]]) -> tuple[str, ...]:
    labels_only = (
        kind == "choice"
        and all(_LABEL_ONLY.fullmatch(option_id) for option_id, _ in pairs)
        and all(description for _, description in pairs)
    )
    rendered: list[str] = []
    for option_id, description in pairs:
        shown = "yes" if option_id == "true" else "no" if option_id == "false" else option_id
        if labels_only:
            body = description or shown
        elif description is None or _squash(description) == _squash(shown):
            body = shown
        else:
            body = f"{shown}: {description}"
        rendered.append(body)
    return tuple(rendered)


def _squash(text: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(text)).strip().lower()


def _parse_question(
    key: str,
    spec: Mapping[str, Any],
    *,
    max_options: int,
) -> QuestionPlan:
    kind = str(spec.get("type", "choice")).strip().lower()
    if kind == "bool":
        kind = "noul"
    if kind not in {"choice", "score", "noul"}:
        raise QuestionError(
            f"unknown question type {kind!r}",
            ("body", "questions", key, "type"),
        )

    criteria = spec["criteria"] if "criteria" in spec else spec.get("options")
    raw_instructions = spec["instructions"] if "instructions" in spec else spec.get("question")
    instructions = _text_or_none(raw_instructions) or ""
    if kind == "noul" and not instructions:
        instructions = DEFAULT_NOUL_QUESTION
    if not instructions:
        raise QuestionError(
            "the question has no instructions",
            ("body", "questions", key, "instructions"),
        )

    pairs = _normalize_pairs(kind, criteria)
    count = len(pairs)
    minimum = 1 if kind == "choice" else 2
    if count < minimum or count > max_options:
        raise QuestionError(
            f"a {kind} question takes {minimum} to {max_options} options, not {count}",
            ("body", "questions", key, "criteria"),
        )
    if kind == "score" and count > MAX_LEVELS:
        raise QuestionError(
            f"a score question takes 2 to {MAX_LEVELS} levels, not {count}",
            ("body", "questions", key, "criteria"),
        )

    option_ids = tuple(option_id for option_id, _ in pairs)
    if len(set(option_ids)) != count:
        raise QuestionError(
            "option ids repeat",
            ("body", "questions", key, "criteria"),
        )
    for option_id, description in pairs:
        if not option_id.strip() or "\n" in option_id or "\r" in option_id or len(option_id) > 200:
            raise QuestionError(
                f"option id {option_id!r} must be one line of 1 to 200 characters",
                ("body", "questions", key, "criteria"),
            )
        if description is not None and not isinstance(description, str):
            raise QuestionError(
                "an option description must be text",
                ("body", "questions", key, "criteria"),
            )

    return QuestionPlan(
        key=key,
        kind=kind,
        instructions=instructions,
        option_ids=option_ids,
        option_texts=_render_options(kind, pairs),
        legend_values=(
            tuple(_score_levels(criteria))
            if kind == "score"
            else ()
        ),
    )


def parse_request(
    body: Any,
    *,
    max_questions: int = 128,
    max_options: int = DEFAULT_MAX_OPTIONS,
) -> ParsedRequest:
    if not isinstance(body, dict):
        raise BodyError("the body must be a JSON object")

    images = body.get("images")
    if images is not None and not isinstance(images, list):
        raise BodyError('"images" must be a list', ("body", "images"))
    if images:
        raise QuestionError(
            "LingDT-Decision-Fast-1.0 does not support images",
            ("body", "images"),
        )

    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise BodyError(
            'the body must contain "questions": {key: question object, ...}',
            ("body", "questions"),
        )
    if len(questions) > max_questions:
        raise QuestionError(
            f"a request may contain at most {max_questions} questions",
            ("body", "questions"),
        )

    plans: list[QuestionPlan] = []
    for raw_key, spec in questions.items():
        key = str(raw_key)
        if not isinstance(spec, dict):
            raise BodyError(
                f"question {key!r} must be an object",
                ("body", "questions", key),
            )
        try:
            plans.append(_parse_question(key, spec, max_options=max_options))
        except QuestionError as exc:
            if exc.loc == ["body", "questions"]:
                exc.loc = ["body", "questions", key]
            raise

    return ParsedRequest(
        state_text=state_as_text(body.get("state")),
        questions=tuple(plans),
    )
