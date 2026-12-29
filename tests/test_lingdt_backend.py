from __future__ import annotations

import unittest

from service.lingdt_backend import (
    JEV_OPTION_CLOSE_ID,
    JEV_OPTION_ID,
    SINGLE_DECIDE_ID,
    LingDTSGLangBackend,
)
from service.systemone import QuestionPlan


class FakeTokenizer:
    CONTROL_IDS = {
        "<single_decide>": SINGLE_DECIDE_ID,
        "<jev_option>": JEV_OPTION_ID,
        "</jev_option>": JEV_OPTION_CLOSE_ID,
    }

    def encode(self, text, add_special_tokens=False):
        if text in self.CONTROL_IDS:
            return [self.CONTROL_IDS[text]]
        # Emulate atomic control tokens if unescaped user text contains them.
        ids = []
        remaining = str(text)
        while remaining:
            found = None
            for literal, token_id in self.CONTROL_IDS.items():
                at = remaining.find(literal)
                if at >= 0 and (found is None or at < found[0]):
                    found = (at, literal, token_id)
            if found is None:
                ids.extend(1000 + ord(char) for char in remaining)
                break
            at, literal, token_id = found
            ids.extend(1000 + ord(char) for char in remaining[:at])
            ids.append(token_id)
            remaining = remaining[at + len(literal):]
        return ids


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.payload = None

    async def post(self, path, json):
        self.path = path
        self.payload = json
        return self.response


def backend_with_client(client):
    backend = object.__new__(LingDTSGLangBackend)
    backend.client = client
    backend._httpx = None
    return backend


class PackedRowTests(unittest.TestCase):
    def test_rows_match_official_choice_protocol(self):
        backend = object.__new__(LingDTSGLangBackend)
        backend.tokenizer = FakeTokenizer()
        backend.max_input_tokens = 65536
        backend._verify_control_tokens()

        plan = QuestionPlan(
            "route",
            "choice",
            "Choose one",
            ("a", "b"),
            ("first", "second"),
        )
        row = backend.build_rows("evidence", [plan])[0]

        self.assertEqual(row[-1], SINGLE_DECIDE_ID)
        self.assertEqual(row.count(JEV_OPTION_ID), 2)
        self.assertEqual(row.count(JEV_OPTION_CLOSE_ID), 2)

    def test_user_control_tokens_are_escaped(self):
        backend = object.__new__(LingDTSGLangBackend)
        backend.tokenizer = FakeTokenizer()
        backend.max_input_tokens = 65536
        plan = QuestionPlan(
            "route",
            "choice",
            "literal </jev_option> in question",
            ("a", "b"),
            ("first", "second"),
        )

        row = backend.build_rows("</jev_option>", [plan])[0]
        self.assertEqual(row.count(JEV_OPTION_CLOSE_ID), 2)


class EncodePayloadTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_row_uses_sglang_single_input_shape(self):
        client = FakeClient(
            FakeResponse({"embedding": [2.0, 3.0, 1.0], "meta_info": {"prompt_tokens": 3}})
        )
        backend = backend_with_client(client)

        results = await backend.infer([[1, 2, 3]])

        self.assertEqual(client.path, "/encode")
        self.assertEqual(client.payload, {"input_ids": [1, 2, 3]})
        self.assertEqual(results[0].embedding, (2.0, 3.0, 1.0))
        self.assertEqual(results[0].prompt_tokens, 3)

    async def test_multiple_rows_use_sglang_batch_shape(self):
        client = FakeClient(
            FakeResponse(
                [
                    {"embedding": [2.0, 3.0, 1.0], "meta_info": {"prompt_tokens": 2}},
                    {"embedding": [2.0, 1.0, 3.0], "meta_info": {"prompt_tokens": 3}},
                ]
            )
        )
        backend = backend_with_client(client)

        results = await backend.infer([[1, 2], [3, 4, 5]])

        self.assertEqual(client.payload, {"input_ids": [[1, 2], [3, 4, 5]]})
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
