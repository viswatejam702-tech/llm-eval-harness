"""Tests for Aegis Harness independent auth, Google config, intent parser & SSRF-safe research."""

import uuid
import unittest
from fastapi.testclient import TestClient

from serving.server import app
from serving.autopilot import validate_safe_url


class TestAegisAuthAndAutopilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_auth_config_and_register_login_roundtrip(self):
        cfg = self.client.get("/api/v2/auth/config")
        self.assertEqual(cfg.status_code, 200)
        self.assertIn("google_enabled", cfg.json())

        uid = uuid.uuid4().hex[:8]
        email = f"aegis_{uid}@example.org"
        pw = f"EvalPass!{uid}"
        reg = self.client.post("/api/v2/auth/register", json={"username": f"ae_{uid}", "email": email, "password": pw})
        self.assertEqual(reg.status_code, 201)
        self.assertTrue(reg.json()["token"].startswith("aegis."))

        ok = self.client.post("/api/v2/auth/login", json={"account": email, "password": pw})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["status"], "AUTHENTICATED")

        bad = self.client.post("/api/v2/auth/login", json={"account": email, "password": "WrongPassword!"})
        self.assertEqual(bad.status_code, 401)

    def test_intent_parser_preserves_constraints(self):
        res = self.client.post(
            "/api/v2/intent/parse",
            json={"raw_prompt": "run a regression test on two model revisions focus on tool-use and indirect prompt injection with 5 seeds export markdown and json"},
        )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["task_type"], "regression")
        self.assertEqual(d["seeds"], 5)
        self.assertIn("tool-use", d["dimensions"])
        self.assertIn("indirect prompt injection", d["attack_families"])
        self.assertIn("markdown", d["report_formats"])
        self.assertIn("json", d["report_formats"])

    def test_ssrf_and_research_search_honest_unconfigured(self):
        for bad in ("file:///etc/passwd", "http://127.0.0.1:8000", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1"):
            with self.assertRaises(ValueError):
                validate_safe_url(bad, resolve_dns=False)

        res = self.client.post(
            "/api/v2/research/search",
            json={"query": "OWASP LLM Top 10 indirect prompt injection", "include_urls": ["http://127.0.0.1/secret"]},
        )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(len(d["blocked_urls"]), 1)
        if not d["search_performed"]:
            self.assertEqual(d["citations"], [])


if __name__ == "__main__":
    unittest.main()
