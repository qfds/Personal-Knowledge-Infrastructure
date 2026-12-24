"""VM tests for KnowBase stage 1, child A: embedder.py + llm.py.

Stdlib only. Stubs httpx and sentence_transformers via sys.modules (neither
is installed in the VM). No network, no dell. Run:
    python3 tests/test_stage1_child_a.py
Covers spec S1-01 (§3.1), S1-02 (§3.2), S1-09 (§3.5, all six sub-cases),
S1-10 (§3.12) and S1-21 (§3.14, VM part).
"""
import copy
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---- stub httpx (llm.py does `import httpx`) ----
class _FakeHTTPX(types.ModuleType):
    class TimeoutException(Exception):
        pass

    class TransportError(Exception):
        pass

    def __init__(self):
        super().__init__("httpx")
        self.post_calls = []    # (url, headers, deepcopy(json), timeout)
        self.post_impl = None   # callable(url, headers, json, timeout) -> FakeResp
        self.stream_calls = []  # (method, url, headers, deepcopy(json), timeout)
        self.stream_impl = None

    def post(self, url, headers=None, json=None, timeout=None):
        self.post_calls.append((url, headers, copy.deepcopy(json), timeout))
        return self.post_impl(url, headers, json, timeout)

    def stream(self, method, url, headers=None, json=None, timeout=None):
        self.stream_calls.append((method, url, headers, copy.deepcopy(json), timeout))
        return self.stream_impl(method, url, headers, json, timeout)


_FAKE_HTTPX = _FakeHTTPX()
sys.modules["httpx"] = _FAKE_HTTPX

# ---- stub sentence_transformers (imported lazily inside _load) ----
_ST = types.ModuleType("sentence_transformers")
sys.modules["sentence_transformers"] = _ST

from backend.app.llm import (  # noqa: E402
    MockLLM,
    OpenAICompatibleLLM,
    TRUNCATION_MARKER,
    _extract_content,
)
from backend.app.retrieval.embedder import Embedder, Reranker  # noqa: E402


class FakeResp:
    def __init__(self, status_code, text="", json_data=None):
        self.status_code = status_code
        self.text = text
        self._json = json_data

    def json(self):
        return self._json


class FakeStreamCM:
    """httpx.stream() context manager returning canned SSE lines."""

    def __init__(self, status_code=200, lines=(), exc=None):
        self.status_code = status_code
        self._lines = lines
        self._exc = exc

    def __enter__(self):
        if self._exc is not None:
            raise self._exc
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        yield from self._lines


def sse_line(delta=None, finish=None):
    choice = {"delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]}, ensure_ascii=False)


def chat_ok(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


RESULTS = [{"payload": {"file_name": "a.pdf", "sensitivity": "L1"},
            "text": "证据文本"}]

BASE_CFG = {"model": "test-model", "base_url": "http://127.0.0.1:8080/v1",
            "api_key": "k", "timeout": 5, "temperature": 0.2}


class Base(unittest.TestCase):
    def setUp(self):
        _FAKE_HTTPX.post_calls.clear()
        _FAKE_HTTPX.stream_calls.clear()
        _FAKE_HTTPX.post_impl = None
        _FAKE_HTTPX.stream_impl = None
        self._sleep = mock.patch("time.sleep", lambda s: None)
        self._sleep.start()

    def tearDown(self):
        self._sleep.stop()

    def llm(self, **over):
        cfg = dict(BASE_CFG)
        cfg.update(over)
        return OpenAICompatibleLLM(cfg)

    def queue_posts(self, items):
        """items: list of FakeResp or Exception instances, consumed in order."""
        q = list(items)

        def impl(url, headers, body, timeout):
            nxt = q.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        _FAKE_HTTPX.post_impl = impl

    def queue_streams(self, cms):
        q = list(cms)
        _FAKE_HTTPX.stream_impl = lambda m, u, h, b, t: q.pop(0)

    def body_bytes(self, idx=0):
        return json.dumps(_FAKE_HTTPX.post_calls[idx][2],
                          sort_keys=True, ensure_ascii=False).encode("utf-8")


# ---------------- S1-01 / §3.1 ----------------
class TestEmbedderNoFakeVector(Base):
    def test_encode_load_failure_raises(self):
        emb = Embedder()
        with mock.patch.object(Embedder, "_load",
                               side_effect=RuntimeError("model missing")):
            with self.assertRaises(RuntimeError):
                emb.encode(["hello world"])

    def test_encode_success_uses_model(self):
        class FakeVec:
            def tolist(self):
                return [0.1] * 1024

        class FakeModel:
            def encode(self, texts, batch_size=None, normalize_embeddings=None,
                       show_progress_bar=None):
                return [FakeVec() for _ in texts]

        emb = Embedder()
        with mock.patch.object(Embedder, "_load", return_value=FakeModel()):
            vecs = emb.encode(["a", "b"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), 1024)

    def test_no_hashed_or_fallback_in_source(self):
        src = (ROOT / "backend/app/retrieval/embedder.py").read_text(encoding="utf-8")
        self.assertNotIn("_hashed", src)
        self.assertNotIn("fallback", src)


# ---------------- S1-02 / §3.2 ----------------
class TestRerankerNoJaccard(Base):
    def test_score_load_failure_raises(self):
        rr = Reranker()
        with mock.patch.object(Reranker, "_load",
                               side_effect=RuntimeError("model missing")):
            with self.assertRaises(RuntimeError):
                rr.score("q", ["p1", "p2"])

    def test_score_disabled_returns_zeros_without_loading(self):
        rr = Reranker()
        rr.enabled = False
        with mock.patch.object(Reranker, "_load",
                               side_effect=RuntimeError("must not load")):
            self.assertEqual(rr.score("q", ["p1", "p2"]), [0.0, 0.0])

    def test_score_success_uses_model(self):
        class FakeModel:
            def predict(self, pairs, batch_size=None, max_length=None):
                return [0.7, -0.1]

        rr = Reranker()
        with mock.patch.object(Reranker, "_load", return_value=FakeModel()):
            self.assertEqual(rr.score("q", ["p1", "p2"]), [0.7, -0.1])


# ---------------- S1-09 / §3.5 ----------------
class TestChatRetry(Base):
    def test_429_retried_3x_identical_body_then_success(self):
        self.queue_posts([FakeResp(429, "slow down"),
                          FakeResp(429, "slow down"),
                          FakeResp(200, "", chat_ok("完整答案"))])
        out = self.llm().chat("Q", RESULTS)
        self.assertEqual(out, "完整答案")
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 3)
        b0, b1, b2 = (self.body_bytes(i) for i in range(3))
        self.assertEqual(b0, b1)
        self.assertEqual(b1, b2)
        self.assertEqual(_FAKE_HTTPX.post_calls[0][2]["max_tokens"], 2048)

    def test_500_and_timeout_retried(self):
        self.queue_posts([FakeResp(500, "boom"),
                          _FAKE_HTTPX.TimeoutException("timed out"),
                          FakeResp(200, "", chat_ok("ok"))])
        out = self.llm().chat("Q", RESULTS)
        self.assertEqual(out, "ok")
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 3)
        self.assertEqual(self.body_bytes(0), self.body_bytes(2))

    def test_400_no_retry_error_has_status_and_body(self):
        body = "bad request detail " * 40  # > 400 chars
        self.queue_posts([FakeResp(400, body)])
        with self.assertRaises(RuntimeError) as cm:
            self.llm().chat("Q", RESULTS)
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 1)
        self.assertIn("400", str(cm.exception))
        self.assertIn(body[:400], str(cm.exception))

    def test_length_amplifies_2048_to_4096(self):
        self.queue_posts([
            FakeResp(200, "", chat_ok("第一部分", finish="length")),
            FakeResp(200, "", chat_ok("完整答案", finish="stop")),
        ])
        out = self.llm().chat("Q", RESULTS)  # no max_tokens in cfg -> default
        self.assertEqual(out, "完整答案")
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 2)
        self.assertEqual(_FAKE_HTTPX.post_calls[0][2]["max_tokens"], 2048)
        self.assertEqual(_FAKE_HTTPX.post_calls[1][2]["max_tokens"], 4096)

    def test_length_chain_to_8192_then_marker(self):
        self.queue_posts([
            FakeResp(200, "", chat_ok("甲", finish="length")),
            FakeResp(200, "", chat_ok("乙", finish="length")),
            FakeResp(200, "", chat_ok("部分答案", finish="length")),
        ])
        llm = self.llm()
        out = llm.chat("Q", RESULTS)
        self.assertEqual(out, "部分答案" + TRUNCATION_MARKER)
        self.assertTrue(llm.last_truncated)
        self.assertEqual(llm.last_finish_reason, "length")
        self.assertEqual([c[2]["max_tokens"] for c in _FAKE_HTTPX.post_calls],
                         [2048, 4096, 8192])

    def test_length_at_8192_returns_partial_plus_marker(self):
        self.queue_posts([FakeResp(200, "", chat_ok("部分答案", finish="length"))])
        llm = self.llm(max_tokens=8192)
        out = llm.chat("Q", RESULTS)
        self.assertEqual(out, "部分答案" + TRUNCATION_MARKER)
        self.assertTrue(llm.last_truncated)
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 1)

    def test_empty_stop_no_amplify_no_retry(self):
        self.queue_posts([FakeResp(200, "", chat_ok("", finish="stop"))])
        with self.assertRaises(RuntimeError) as cm:
            self.llm().chat("Q", RESULTS)
        self.assertIn("空内容", str(cm.exception))
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 1)

    def test_empty_content_filter_no_amplify(self):
        self.queue_posts([FakeResp(200, "", chat_ok("", finish="content_filter"))])
        with self.assertRaises(RuntimeError):
            self.llm().chat("Q", RESULTS)
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 1)

    def test_empty_missing_finish_reason_no_amplify(self):
        self.queue_posts([FakeResp(200, "", {"choices": [{"message": {"content": ""}}]})])
        with self.assertRaises(RuntimeError):
            self.llm().chat("Q", RESULTS)
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 1)

    def test_three_retryable_failures_error_has_status_not_none(self):
        self.queue_posts([FakeResp(503, "unavailable")] * 3)
        with self.assertRaises(RuntimeError) as cm:
            self.llm().chat("Q", RESULTS)
        self.assertEqual(len(_FAKE_HTTPX.post_calls), 3)
        self.assertIn("503", str(cm.exception))
        self.assertNotIn("None", str(cm.exception))

    def test_default_max_tokens_2048(self):
        self.queue_posts([FakeResp(200, "", chat_ok("ok"))])
        self.llm().chat("Q", RESULTS)  # cfg has no max_tokens key
        self.assertEqual(_FAKE_HTTPX.post_calls[0][2]["max_tokens"], 2048)


# ---------------- S1-10 / §3.12 ----------------
class TestReasoningDraftNotAnswer(Base):
    def test_extract_content_reasoning_only_returns_empty(self):
        self.assertEqual(_extract_content({"reasoning_content": "草稿文本"}), "")

    def test_chat_reasoning_only_raises(self):
        self.queue_posts([FakeResp(200, "", {"choices": [
            {"message": {"reasoning_content": "秘密草稿"}, "finish_reason": "stop"}]})])
        with self.assertRaises(RuntimeError) as cm:
            self.llm().chat("Q", RESULTS)
        self.assertIn("空内容", str(cm.exception))

    def test_no_thinking_summary_in_source(self):
        src = (ROOT / "backend/app/llm.py").read_text(encoding="utf-8")
        self.assertNotIn("[思考摘要]", src)

    def test_stream_reasoning_only_raises_no_draft(self):
        lines = [sse_line({"reasoning_content": "草稿甲"}),
                 sse_line({"reasoning_content": "草稿乙"}),
                 sse_line(finish="stop"), "data: [DONE]"]
        self.queue_streams([FakeStreamCM(200, lines)])
        with self.assertRaises(RuntimeError) as cm:
            list(self.llm().stream_events("Q", RESULTS))
        self.assertIn("空内容", str(cm.exception))

    def test_stream_midway_failure_before_content_falls_back_to_chat(self):
        def raising_lines():
            raise _FAKE_HTTPX.TransportError("conn reset")
            yield  # pragma: no cover

        self.queue_streams([FakeStreamCM(200, raising_lines())])
        self.queue_posts([FakeResp(200, "", chat_ok("回退答案"))])
        events = list(self.llm().stream_events("Q", RESULTS))
        self.assertEqual(events[0], {"type": "token", "delta": "回退答案"})
        self.assertEqual(events[-1], {"type": "finish", "reason": "stop"})

    def test_stream_midway_failure_after_content_reraises(self):
        def lines_then_fail():
            yield sse_line({"content": "已有内容"})
            raise _FAKE_HTTPX.TransportError("conn reset")

        self.queue_streams([FakeStreamCM(200, lines_then_fail())])
        gen = self.llm().stream_events("Q", RESULTS)
        first = next(gen)
        self.assertEqual(first, {"type": "token", "delta": "已有内容"})
        with self.assertRaises(_FAKE_HTTPX.TransportError):
            list(gen)


# ---------------- S1-21 / §3.14 (VM part) ----------------
class TestStreamRetryProtocol(Base):
    def _round(self, tokens, finish):
        lines = [sse_line({"content": t}) for t in tokens]
        lines.append(sse_line(finish=finish))
        lines.append("data: [DONE]")
        return FakeStreamCM(200, lines)

    def test_length_retry_round2_then_complete(self):
        self.queue_streams([
            self._round(["第一轮旧内容"], "length"),
            self._round(["第二轮新内容"], "stop"),
        ])
        events = list(self.llm().stream_events("Q", RESULTS))
        self.assertIn({"type": "retry", "round": 2, "reason": "length"}, events)
        self.assertEqual([c[3]["max_tokens"] for c in _FAKE_HTTPX.stream_calls],
                         [2048, 4096])
        after_retry = events[events.index({"type": "retry", "round": 2,
                                           "reason": "length"}) + 1:]
        self.assertEqual([e.get("delta") for e in after_retry
                          if e["type"] == "token"], ["第二轮新内容"])
        self.assertEqual(events[-1], {"type": "finish", "reason": "stop"})

    def test_8192_still_length_finish_length_no_third_retry(self):
        self.queue_streams([
            self._round(["甲"], "length"),
            self._round(["乙"], "length"),
            self._round(["丙"], "length"),
        ])
        events = list(self.llm().stream_events("Q", RESULTS))
        retries = [e for e in events if e["type"] == "retry"]
        self.assertEqual(retries, [{"type": "retry", "round": 2, "reason": "length"},
                                   {"type": "retry", "round": 3, "reason": "length"}])
        self.assertEqual([c[3]["max_tokens"] for c in _FAKE_HTTPX.stream_calls],
                         [2048, 4096, 8192])
        self.assertEqual(events[-1], {"type": "finish", "reason": "length"})
        self.assertEqual(len(_FAKE_HTTPX.stream_calls), 3)  # no 4th attempt

    def test_first_round_complete_no_retry(self):
        self.queue_streams([self._round(["完整内容"], "stop")])
        events = list(self.llm().stream_events("Q", RESULTS))
        self.assertEqual([e["type"] for e in events], ["token", "finish"])
        self.assertEqual(events[-1], {"type": "finish", "reason": "stop"})
        self.assertEqual(len(_FAKE_HTTPX.stream_calls), 1)

    def test_length_at_8192_empty_yields_finish_length(self):
        self.queue_streams([self._round([], "length")])
        events = list(self.llm(max_tokens=8192).stream_events("Q", RESULTS))
        self.assertEqual(events, [{"type": "finish", "reason": "length"}])

    def test_stream_default_max_tokens_2048(self):
        self.queue_streams([self._round(["x"], "stop")])
        list(self.llm().stream_events("Q", RESULTS))
        self.assertEqual(_FAKE_HTTPX.stream_calls[0][3]["max_tokens"], 2048)


# ---------------- MockLLM sanity ----------------
class TestMockLLM(Base):
    def test_mock_yields_plain_tokens_only(self):
        events = list(MockLLM().stream_events("Q", RESULTS))
        types = {e["type"] for e in events}
        self.assertEqual(types, {"token", "finish"})
        self.assertEqual(events[-1], {"type": "finish", "reason": "stop"})
        joined = "".join(e.get("delta", "") for e in events if e["type"] == "token")
        self.assertNotIn("思考", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
