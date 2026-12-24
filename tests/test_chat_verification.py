"""M4-0 T2 unit tests: chat send verification with a fake HTTP transport."""
from __future__ import annotations
import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import llm as llm_mod
from app.llm import MockLLM, OpenAICompatibleLLM, prompt_serialization_record

CFG = {"key": "test", "name": "test", "base_url": "http://provider.invalid/v1",
       "api_key": "sk-test", "model": "test-model", "temperature": 0.2,
       "max_tokens": 2048, "timeout": 30}
RESULTS = [{"id": "u1", "text": "证据文本" * 600,
            "payload": {"sensitivity": "L2", "file_name": "a.docx"}},
           {"id": "u2", "text": "短证据",
            "payload": {"sensitivity": "L1", "file_name": "b.docx"}}]


class FakeResponse:
    def __init__(self, status=200, payload=None, lines=None):
        self.status_code = status
        self._payload = payload or {}
        self._lines = lines or []
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def read(self):
        return self.text.encode("utf-8")

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        pass


class FakeClient:
    sent = []
    responder = None

    def __init__(self, timeout=None):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def send(self, request, stream=False):
        FakeClient.sent.append(request.content)
        return FakeClient.responder(request, stream)


class ChatVerificationTests(unittest.TestCase):
    def setUp(self):
        FakeClient.sent = []
        self._real_client = llm_mod.httpx.Client
        llm_mod.httpx.Client = FakeClient

    def tearDown(self):
        llm_mod.httpx.Client = self._real_client

    def test_prompt_serialization_truncation_recorded(self):
        prompt = llm_mod.build_prompt("问题", RESULTS)
        rec = prompt_serialization_record("问题", RESULTS, prompt)
        self.assertEqual(rec["evidence_count"], 2)
        self.assertTrue(rec["evidence"][0]["truncated"])
        self.assertEqual(rec["evidence"][0]["serialized_chars"], 1800)
        self.assertFalse(rec["evidence"][1]["truncated"])
        self.assertEqual(rec["truncated_count"], 1)
        self.assertNotIn("证据文本", json.dumps(rec, ensure_ascii=False))

    def test_chat_payload_match_usage_finish_reason(self):
        FakeClient.responder = lambda req, stream: FakeResponse(payload={
            "choices": [{"message": {"content": "回答 [证据1]"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 123, "completion_tokens": 45,
                      "total_tokens": 168}})
        llm = OpenAICompatibleLLM(dict(CFG))
        answer = llm.chat("问题", RESULTS)
        self.assertIn("回答", answer)
        v = llm.last_verification
        self.assertEqual(v["verification_status"], "CLIENT_PAYLOAD_MATCH")
        self.assertEqual(v["provider_receipt_status"],
                         "PROVIDER_RECEIPT_UNVERIFIED")
        self.assertEqual(v["finish_reason"], "stop")
        self.assertEqual(v["usage"]["prompt_tokens"], 123)
        self.assertEqual(len(v["http_attempts"]), 1)
        attempt = v["http_attempts"][0]
        self.assertTrue(attempt["payload_match"])
        self.assertEqual(attempt["request_bytes"], len(FakeClient.sent[0]))
        self.assertEqual(
            attempt["request_sha256"],
            hashlib.sha256(FakeClient.sent[0]).hexdigest())
        self.assertEqual(v["final_request"]["request_sha256"],
                         attempt["request_sha256"])
        self.assertNotIn("证据文本", json.dumps(v, ensure_ascii=False))
        self.assertNotIn("sk-test", json.dumps(v, ensure_ascii=False))

    def test_chat_no_evidence_not_sent(self):
        llm = OpenAICompatibleLLM(dict(CFG))
        llm.chat("问题", [])
        self.assertEqual(llm.last_verification["verification_status"],
                         "NOT_SENT_NO_EVIDENCE")
        self.assertEqual(FakeClient.sent, [])

    def test_mock_not_sent(self):
        llm = MockLLM()
        llm.chat("问题", RESULTS)
        self.assertEqual(llm.last_verification["verification_status"],
                         "NOT_SENT_MOCK")

    def test_stream_verification_usage_absent(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"答"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]
        FakeClient.responder = lambda req, stream: FakeResponse(lines=lines)
        llm = OpenAICompatibleLLM(dict(CFG))
        events = list(llm.stream_events("问题", RESULTS))
        self.assertEqual(events[-1], {"type": "finish", "reason": "stop"})
        v = llm.last_verification
        self.assertEqual(v["verification_status"], "CLIENT_PAYLOAD_MATCH")
        self.assertEqual(v["finish_reason"], "stop")
        self.assertIsNone(v["usage"])
        self.assertEqual(v["usage_rounds"][0]["usage_source"],
                         "not_returned_stream")
        self.assertTrue(v["http_attempts"][0]["stream"])


if __name__ == "__main__":
    unittest.main()
