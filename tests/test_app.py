from __future__ import annotations

import json
import unittest

from starlette.requests import Request

from service.app import app, systemone
from service.systemone import parse_request


class ParseOnlyEngine:
    async def decide(self, body):
        parse_request(body)
        return {
            "answers": {},
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "model": "test",
        }


def make_request(raw: bytes) -> Request:
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/systemone",
            "raw_path": b"/v1/systemone",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 8011),
            "app": app,
        },
        receive,
    )


class AppResponseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app.state.engine = ParseOnlyEngine()

    async def test_nonempty_images_return_http_422(self):
        raw = json.dumps(
            {
                "images": ["data:image/png;base64,abc"],
                "questions": {
                    "allowed": {
                        "type": "noul",
                        "instructions": "Allowed?",
                    }
                },
            }
        ).encode()

        response = await systemone(make_request(raw))
        body = json.loads(response.body)

        self.assertEqual(response.status_code, 422)
        self.assertIn("does not support images", body["error"])
        self.assertEqual(body["detail"][0]["loc"], ["body", "images"])
        self.assertIn("x-typesafe-request-id", response.headers)

    async def test_invalid_json_returns_http_400(self):
        response = await systemone(make_request(b"{not-json"))
        body = json.loads(response.body)

        self.assertEqual(response.status_code, 400)
        self.assertIn("invalid JSON body", body["error"])


if __name__ == "__main__":
    unittest.main()
