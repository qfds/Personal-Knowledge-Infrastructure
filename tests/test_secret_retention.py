"""Spec supplement tests: secret denylist + retention误删防护 (pure)."""
from __future__ import annotations
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.retrieval import trace_capture as tc
from app import retention

FAKE = "sk-SYNTHETICFAKESECRET123456"


class DenylistTests(unittest.TestCase):
    def test_field_name_substring_case_insensitive(self):
        obj = {"Authorization": FAKE, "x-api-key": FAKE, "auth_token": FAKE,
               "Proxy-Authorization": FAKE, "app_secret": FAKE,
               "client_secret": FAKE, "relay_token": FAKE,
               "Set-Cookie": FAKE, "session_id": FAKE,
               "credential": FAKE, "password": FAKE,
               "headers": {"Authorization": FAKE}}
        clean, summary = tc.redact_sensitive(obj)
        self.assertNotIn("SYNTHETICFAKESECRET", json.dumps(clean))
        self.assertEqual(summary["redacted_count"], len(obj))
        self.assertNotIn("SYNTHETICFAKESECRET", json.dumps(summary))

    def test_allowlist_token_counts_survive(self):
        obj = {"max_tokens": 2048, "token_param": "max_tokens",
               "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                         "total_tokens": 15},
               "estimated_prompt_tokens": 100}
        clean, summary = tc.redact_sensitive(obj)
        self.assertEqual(clean, obj)
        self.assertEqual(summary["redacted_count"], 0)

    def test_value_patterns_scrubbed_in_text(self):
        clean, summary = tc.redact_sensitive(
            {"question": f"my key {FAKE} and Bearer abcdefgh12345678"})
        self.assertNotIn("SYNTHETICFAKESECRET", json.dumps(clean))
        self.assertNotIn("abcdefgh12345678", json.dumps(clean))
        self.assertGreaterEqual(summary["redacted_count"], 2)


class RetentionPredicateTests(unittest.TestCase):
    NOW = datetime(2026, 12, 21, tzinfo=timezone.utc)

    def test_formal_diagnostic_never_deleted(self):
        old = self.NOW - timedelta(days=365)
        self.assertFalse(retention.should_delete_standard(
            {"retention_class": "formal_diagnostic", "created_at": old},
            self.NOW))

    def test_standard_rolling_30_days(self):
        self.assertTrue(retention.should_delete_standard(
            {"retention_class": "standard",
             "created_at": self.NOW - timedelta(days=31)}, self.NOW))
        self.assertFalse(retention.should_delete_standard(
            {"retention_class": "standard",
             "created_at": self.NOW - timedelta(days=29)}, self.NOW))


if __name__ == "__main__":
    unittest.main()
