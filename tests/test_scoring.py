from __future__ import annotations

import unittest

from service.scoring import (
    ModelProtocolError,
    answer_from_embedding,
    choice_certainty,
    softmax,
)
from service.systemone import QuestionPlan


class ScoringTests(unittest.TestCase):
    def test_softmax_is_stable(self):
        probabilities = softmax([1000.0, 999.0, 998.0])
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertGreater(probabilities[0], probabilities[1])

    def test_choice_answer(self):
        plan = QuestionPlan(
            "route",
            "choice",
            "choose",
            ("delivery", "payment"),
            ("delivery", "payment"),
        )
        answer = answer_from_embedding(plan, [2.0, 3.0, 1.0])
        self.assertEqual(answer["choice"], "delivery")
        self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0)
        self.assertGreater(answer["confidence"], 0.0)

    def test_noul_returns_true_probability(self):
        plan = QuestionPlan(
            "valid",
            "noul",
            "valid?",
            ("true", "false"),
            ("yes", "no"),
        )
        answer = answer_from_embedding(plan, [2.0, 0.0, 2.0])
        self.assertEqual(answer["type"], "noul")
        self.assertLess(answer["noul"], 0.5)

    def test_score_returns_expected_level(self):
        plan = QuestionPlan(
            "impact",
            "score",
            "rate",
            ("0", "1", "2"),
            ("0: low", "1: medium", "2: high"),
            ("low", "medium", "high"),
        )
        answer = answer_from_embedding(plan, [3.0, 0.0, 0.0, 4.0])
        self.assertGreater(answer["score"], 1.8)
        self.assertEqual(answer["legend"]["2"], "high")

    def test_protocol_error_is_explained(self):
        plan = QuestionPlan("x", "choice", "x", ("a", "b"), ("a", "b"))
        with self.assertRaisesRegex(ModelProtocolError, "partial row"):
            answer_from_embedding(plan, [-2.0, 17.0])

    def test_option_count_must_match(self):
        plan = QuestionPlan("x", "choice", "x", ("a", "b"), ("a", "b"))
        with self.assertRaisesRegex(ModelProtocolError, "expected 2"):
            answer_from_embedding(plan, [3.0, 1.0, 2.0, 3.0])

    def test_choice_certainty_uniform_is_zero(self):
        self.assertAlmostEqual(choice_certainty([0.5, 0.5]), 0.0)


if __name__ == "__main__":
    unittest.main()
