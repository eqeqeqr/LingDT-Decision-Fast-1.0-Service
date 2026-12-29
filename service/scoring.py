"""Convert LingDT's packed float vectors into SystemOne answers."""

from __future__ import annotations

import math
from typing import Sequence

from .systemone import QuestionPlan


class ModelProtocolError(ValueError):
    pass


def softmax(scores: Sequence[float]) -> list[float]:
    values = [float(score) for score in scores]
    if not values or not all(math.isfinite(value) for value in values):
        raise ModelProtocolError("model returned empty or non-finite scores")
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ModelProtocolError("model scores could not be normalized")
    return [weight / total for weight in weights]


def choice_certainty(probabilities: Sequence[float]) -> float:
    if len(probabilities) < 2:
        return 1.0
    count = len(probabilities)
    value = (count * max(probabilities) - 1.0) / (count - 1.0)
    return min(1.0, max(0.0, value))


def score_certainty(probabilities: Sequence[float]) -> float:
    if not probabilities:
        raise ModelProtocolError("score probabilities are empty")
    levels = range(len(probabilities))
    mode = max(levels, key=lambda index: probabilities[index])
    spread = sum(probabilities[index] * abs(index - mode) for index in levels)
    centre = (len(probabilities) - 1) / 2.0
    even = sum(abs(index - centre) for index in levels) / len(probabilities)
    return 1.0 if not even else max(0.0, 1.0 - spread / even)


def _protocol_error(vector: Sequence[float]) -> None:
    marker = int(round(float(vector[0])))
    detail = int(round(float(vector[1]))) if len(vector) > 1 else 0
    if marker == -1:
        messages = {
            1: "malformed LingDT row: no <arg_value>",
            2: "malformed LingDT row: no </arg_value>",
            3: "malformed LingDT row: no <arg_key>",
            4: "malformed LingDT row: branch/decision mismatch",
            5: "malformed LingDT row: no </jev_option>",
            6: "malformed LingDT packed layout",
        }
        raise ModelProtocolError(messages.get(detail, f"malformed LingDT row (code={detail})"))
    if marker == -2:
        raise ModelProtocolError(
            f"SGLang returned a partial row ({detail} tokens); chunked prefill or prefix caching is enabled"
        )
    if marker == -3:
        raise ModelProtocolError(f"LingDT returned an unknown task marker ({detail})")
    raise ModelProtocolError(f"LingDT returned an unknown protocol error ({marker}, {detail})")


def probabilities_from_embedding(
    embedding: Sequence[float],
    expected_options: int,
) -> list[float]:
    vector = [float(value) for value in embedding]
    if not vector:
        raise ModelProtocolError("model returned an empty embedding")
    if vector[0] < 0:
        _protocol_error(vector)

    option_count = int(round(vector[0]))
    if not math.isclose(vector[0], option_count, abs_tol=1e-4):
        raise ModelProtocolError(f"invalid option count header {vector[0]!r}")
    if option_count != expected_options:
        raise ModelProtocolError(
            f"model returned {option_count} option scores; expected {expected_options}"
        )
    if len(vector) != option_count + 1:
        raise ModelProtocolError(
            f"model returned {len(vector) - 1} score values; expected {option_count}"
        )
    return softmax(vector[1:])


def answer_from_embedding(
    plan: QuestionPlan,
    embedding: Sequence[float],
) -> dict:
    probabilities = probabilities_from_embedding(embedding, len(plan.option_ids))

    if plan.kind == "noul":
        true_index = plan.option_ids.index("true")
        return {
            "type": "noul",
            "noul": probabilities[true_index],
        }

    if plan.kind == "score":
        expected = sum(index * probability for index, probability in enumerate(probabilities))
        legend = plan.legend_values or plan.option_texts
        return {
            "type": "score",
            "score": expected,
            "confidence": score_certainty(probabilities),
            "legend": {
                str(index): legend[index]
                for index in range(len(legend))
            },
            "probabilities": {
                str(index): probability
                for index, probability in enumerate(probabilities)
            },
        }

    distribution = dict(zip(plan.option_ids, probabilities))
    return {
        "type": "choice",
        "choice": max(distribution, key=distribution.get),
        "confidence": choice_certainty(probabilities),
        "probabilities": distribution,
    }
