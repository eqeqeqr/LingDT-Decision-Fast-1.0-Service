from __future__ import annotations

import unittest

from service.adapter import BackendResult, SystemOneEngine
from service.errors import BackendError


class FakeBackend:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.seen_state = None
        self.seen_questions = None

    def build_rows(self, state_text, questions):
        self.seen_state = state_text
        self.seen_questions = questions
        return [[index] * (index + 3) for index in range(len(questions))]

    async def infer(self, rows):
        return [
            BackendResult(tuple(embedding), len(row))
            for embedding, row in zip(self.embeddings, rows)
        ]

    async def health(self):
        return True

    async def close(self):
        return None


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_questions_keep_systemone_shape(self):
        backend = FakeBackend(
            [
                [2.0, 4.0, 0.0],
                [2.0, 1.5, -1.5],
                [3.0, 0.0, 1.0, 3.0],
            ]
        )
        engine = SystemOneEngine(backend, model_name="lingdt-test")
        result = await engine.decide(
            {
                "state": {"message": "parcel missing"},
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Choose queue",
                        "criteria": {
                            "delivery": "Delivery",
                            "payment": "Payment",
                        },
                    },
                    "escalate": {
                        "type": "noul",
                        "instructions": "Escalate?",
                    },
                    "impact": {
                        "type": "score",
                        "instructions": "Rate impact",
                        "criteria": ["low", "medium", "high"],
                    },
                },
            }
        )
        self.assertEqual(result["model"], "lingdt-test")
        self.assertEqual(list(result["answers"]), ["route", "escalate", "impact"])
        self.assertEqual(result["answers"]["route"]["choice"], "delivery")
        self.assertGreater(result["answers"]["escalate"]["noul"], 0.5)
        self.assertEqual(result["answers"]["impact"]["type"], "score")
        self.assertEqual(result["usage"], {"input_tokens": 12, "output_tokens": 0})

    async def test_one_choice_is_settled_without_model_row(self):
        backend = FakeBackend([])
        engine = SystemOneEngine(backend, model_name="lingdt-test")

        result = await engine.decide(
            {
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Choose queue",
                        "criteria": {"delivery": "Delivery"},
                    }
                }
            }
        )

        self.assertEqual(backend.seen_questions, ())
        self.assertEqual(
            result["answers"]["route"],
            {
                "type": "choice",
                "choice": "delivery",
                "confidence": 1.0,
                "probabilities": {"delivery": 1.0},
            },
        )
        self.assertEqual(result["usage"], {"input_tokens": 0, "output_tokens": 0})

    async def test_model_protocol_error_is_backend_502(self):
        backend = FakeBackend([[-2.0, 17.0]])
        engine = SystemOneEngine(backend, model_name="lingdt-test")

        with self.assertRaises(BackendError) as context:
            await engine.decide(
                {
                    "questions": {
                        "route": {
                            "type": "choice",
                            "instructions": "Choose queue",
                            "criteria": {"delivery": "Delivery", "payment": "Payment"},
                        }
                    }
                }
            )

        self.assertEqual(context.exception.status, 502)


if __name__ == "__main__":
    unittest.main()
