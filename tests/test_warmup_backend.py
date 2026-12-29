from __future__ import annotations

import unittest

from service.warmup_backend import _warmup_payloads
from service.systemone import parse_request


class WarmupPayloadTests(unittest.TestCase):
    def test_covers_single_and_multi_question_requests(self):
        short, long, batch = _warmup_payloads()
        self.assertEqual(set(short["questions"]), {"choice"})
        self.assertEqual(set(long["questions"]), {"choice"})
        self.assertEqual(set(batch["questions"]), {"choice", "binary"})
        self.assertEqual(batch["questions"]["binary"]["type"], "noul")

    def test_payloads_cover_short_and_long_kda_inputs(self):
        short, long, _ = _warmup_payloads()
        self.assertLess(len(short["state"].split()), 64)
        self.assertGreater(len(long["state"].split()), 64)

    def test_all_payloads_match_the_public_request_contract(self):
        for payload in _warmup_payloads():
            self.assertGreater(len(parse_request(payload).questions), 0)


if __name__ == "__main__":
    unittest.main()
