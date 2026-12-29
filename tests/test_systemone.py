from __future__ import annotations

import json
import unittest

from service.errors import BodyError, QuestionError
from service.systemone import parse_request, state_as_text


class SystemOneParsingTests(unittest.TestCase):
    def test_choice_object_and_state(self):
        request = parse_request(
            {
                "state": {"message": "parcel missing", "days": 2},
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Choose a queue",
                        "criteria": {
                            "delivery": "Parcel delivery",
                            "payment": "Payment and refund",
                        },
                    }
                },
            }
        )
        self.assertEqual(request.questions[0].key, "route")
        self.assertEqual(request.questions[0].option_ids, ("delivery", "payment"))
        self.assertEqual(
            request.questions[0].option_texts,
            ("delivery: Parcel delivery", "payment: Payment and refund"),
        )
        self.assertEqual(json.loads(request.state_text)["days"], 2)

    def test_bool_alias_and_default_question(self):
        request = parse_request(
            {
                "questions": {
                    "allowed": {
                        "type": "bool",
                        "criteria": {"true": "Allowed", "false": "Blocked"},
                    }
                }
            }
        )
        plan = request.questions[0]
        self.assertEqual(plan.kind, "noul")
        self.assertEqual(plan.option_ids, ("true", "false"))
        self.assertEqual(plan.option_texts, ("yes: Allowed", "no: Blocked"))
        self.assertTrue(plan.instructions)

    def test_score_numeric_dict_order(self):
        request = parse_request(
            {
                "questions": {
                    "impact": {
                        "type": "score",
                        "question": "Rate impact",
                        "options": {"2": "high", "0": "low", "1": "medium"},
                    }
                }
            }
        )
        plan = request.questions[0]
        self.assertEqual(plan.option_ids, ("0", "1", "2"))
        self.assertEqual(plan.option_texts, ("0: low", "1: medium", "2: high"))
        self.assertEqual(plan.legend_values, ("low", "medium", "high"))

    def test_score_legend_preserves_json_values(self):
        request = parse_request(
            {
                "questions": {
                    "impact": {
                        "type": "score",
                        "instructions": "Rate impact",
                        "criteria": [{"label": "low"}, {"label": "high"}],
                    }
                }
            }
        )
        self.assertEqual(
            request.questions[0].legend_values,
            ({"label": "low"}, {"label": "high"}),
        )

    def test_one_choice_is_accepted(self):
        request = parse_request(
            {
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Choose",
                        "criteria": {"only": "Only available route"},
                    }
                }
            }
        )
        self.assertEqual(request.questions[0].option_ids, ("only",))

    def test_long_lists_gain_positions(self):
        text = state_as_text(list(range(8)))
        value = json.loads(text)
        self.assertEqual(value[3], {"_index": 3, "value": 3})

    def test_nonempty_images_are_rejected(self):
        with self.assertRaises(QuestionError) as context:
            parse_request(
                {
                    "images": ["data:image/png;base64,abc"],
                    "questions": {
                        "x": {
                            "type": "noul",
                            "instructions": "Is it valid?",
                        }
                    },
                }
            )
        self.assertEqual(context.exception.status, 422)

    def test_missing_questions_is_bad_body(self):
        with self.assertRaises(BodyError) as context:
            parse_request({"state": "x"})
        self.assertEqual(context.exception.status, 400)

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(QuestionError):
            parse_request(
                {
                    "questions": {
                        "x": {
                            "type": "generate",
                            "instructions": "Write text",
                            "criteria": ["a", "b"],
                        }
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
