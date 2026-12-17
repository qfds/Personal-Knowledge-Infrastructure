"""Pluggable LLM gateway (OpenAI-compatible) + mock mode + L1/L2/L3 security gate."""
from __future__ import annotations
import json
import re
import time
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import httpx

from .config import get_llm_config, get_security_config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "models.yaml"

SYSTEM_PROMPT = """你是个人知识库助手。只使用下面提供的证据片段回答用户问题。
规则：
1. 每个关键事实用 [证据N] 标注（N 对应片段编号）。
2. 证据不足时明确说“知识库中没有足够材料”。
3. 区分原文直接支持、跨资料归纳和推论；若资料存在冲突，需列出冲突来源。
4. 用中文清晰、结构化地回答。
"""

PII_PATTERNS = [
    (re.compile(r"\b1[3-9]\d{9}\b"), "[手机已脱敏]"),
    (re.compile(r"\b\d{17}[\dXx]\b"), "[身份证已脱敏]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱已脱敏]"),
    (re.compile(r"\b(?:sk|nvapi)-[A-Za-z0-9_-]{12,}\b"), "[密钥已脱敏]"),
]


def is_local_endpoint(llm_cfg: dict) -> bool:
    if llm_cfg.get("key") == "mock":
        return True
    base_url = str(llm_cfg.get("base_url") or "").strip()
    if not base_url:
        return True
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "host.docker.internal")


def redact_text(text: str) -> tuple[str, int]:
    count = 0
    out = text
    for pat, repl in PII_PATTERNS:
        out, n = pat.subn(repl, out)
        count += n
    return out, count


def apply_security_gate(
    results: list[dict],
    llm_cfg: dict,
    *,
    security_mode: str = "standard",
) -> tuple[list[dict], dict]:
    """Filter/redact retrieved evidence before sending to external cloud models.

    security_mode:
      - 'standard': honor models.yaml `security.cloud_allowed_levels` & `redact_pii`
      - 'strict_local': forbid all cloud outbound calls (local/mock only)
      - 'all_local_bypass': only applicable when endpoint itself is local
    """
    sec = get_security_config()
    allowed = set(sec.get("cloud_allowed_levels", ["L1", "L2"]))
    local_ep = is_local_endpoint(llm_cfg)

    if local_ep:
        return results, {
            "cloud_outbound": False,
            "blocked_count": 0,
            "redacted_count": 0,
            "allowed_levels": ["L1", "L2", "L3"],
        }

    if security_mode == "strict_local":
        return [], {
            "cloud_outbound": False,
            "blocked_all": True,
            "reason": "已开启“严格本地模式”，禁止向云端模型发送任何知识库片段。",
            "blocked_count": len(results),
            "redacted_count": 0,
        }

    kept: list[dict] = []
    blocked = 0
    redacted = 0
    for r in results:
        lvl = str((r.get("payload") or {}).get("sensitivity") or "L2").upper()
        if lvl not in allowed or lvl == "L3":
            blocked += 1
            continue
        item = dict(r)
        if lvl == "L2" and sec.get("redact_pii"):
            txt, n = redact_text(item.get("text") or "")
            item["text"] = txt
            redacted += n
        kept.append(item)

    return kept, {
        "cloud_outbound": True,
        "blocked_count": blocked,
        "redacted_count": redacted,
        "allowed_levels": sorted(allowed),
    }


def _format_loc(payload: dict) -> str:
    loc = payload.get("file_name", "")
    parts = []
    if payload.get("page_no"):
        parts.append(f"P{payload['page_no']}")
    if payload.get("slide_no"):
        parts.append(f"Slide {payload['slide_no']}")
    if payload.get("sheet_name"):
        parts.append(f"Sheet:{payload['sheet_name']}")
    if payload.get("cell_range"):
        parts.append(payload["cell_range"])
    elif payload.get("section"):
        parts.append(payload["section"])
    if parts:
        loc += " (" + " · ".join(parts) + ")"
    return loc


def build_prompt(question: str, results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        p = r.get("payload", {})
        loc = _format_loc(p)
        sens = p.get("sensitivity", "L2")
        parts.append(f"[证据{i}] [{sens}] 来源: {loc}\n{r.get('text','')[:1800]}")
    return "证据片段：\n\n" + "\n\n".join(parts) + f"\n\n问题：{question}\n请按规则回答："


class MockLLM:
    def chat(self, question: str, results: list[dict]) -> str:
        if not results:
            return "知识库中没有足够材料回答这个问题（或相关证据受安全策略限制未发送）。"
        top = results[0]
        text = (top.get("text") or "")[:300].replace("\n", " ")
        return (
            f"（Mock 模式，未调用真实模型）根据知识库中最相关的片段 [证据1]：\n\n{text}…\n\n"
            f"共检索到 {len(results)} 个相关片段。请在“模型配置”页配置模型后切换真实模型。"
        )

    def stream_chat(self, question: str, results: list[dict]) -> Iterator[str]:
        ans = self.chat(question, results)
        for i in range(0, len(ans), 18):
            yield ans[i:i + 18]
            time.sleep(0.01)


def _extract_content(message: dict) -> str:
    content = message.get("content")
    if content and str(content).strip():
        return str(content)
    reasoning = message.get("reasoning_content")
    if reasoning and str(reasoning).strip():
        return "[思考摘要] " + str(reasoning)[:2000]
    return ""


class OpenAICompatibleLLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.cfg['api_key']}",
            "Content-Type": "application/json",
        }

    def _url(self) -> str:
        return self.cfg["base_url"].rstrip("/") + "/chat/completions"

    def _call(self, body: dict) -> dict:
        url = self._url()
        headers = self._headers()
        last_exc = None
        for attempt in range(3):
            try:
                resp = httpx.post(url, headers=headers, json=body,
                                  timeout=self.cfg.get("timeout", 120))
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (400, 408, 429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    body = dict(body)
                    body["max_tokens"] = min(int(body.get("max_tokens", 2048)) * 2, 8192)
                    last_exc = None
                    continue
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_exc = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"模型请求失败（重试 3 次）：{last_exc}")

    def chat(self, question: str, results: list[dict]) -> str:
        if not results:
            return "知识库中没有足够材料回答这个问题（或命中的敏感文档已被安全闸门拦截）。"
        prompt = build_prompt(question, results)
        body = {
            "model": str(self.cfg["model"]),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(self.cfg.get("temperature", 0.2)),
            "max_tokens": int(self.cfg.get("max_tokens", 2048)),
            "stream": False,
        }
        data = self._call(body)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError):
            raise RuntimeError(f"响应格式异常：{str(data)[:300]}")
        text = _extract_content(message)
        if not text:
            raise RuntimeError("模型返回空内容（可能 max_tokens 不足或内容被过滤）")
        return text

    def stream_chat(self, question: str, results: list[dict]) -> Iterator[str]:
        if not results:
            yield "知识库中没有足够材料回答这个问题（或命中的敏感文档已被安全闸门拦截）。"
            return
        prompt = build_prompt(question, results)
        body = {
            "model": str(self.cfg["model"]),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(self.cfg.get("temperature", 0.2)),
            "max_tokens": int(self.cfg.get("max_tokens", 2048)),
            "stream": True,
        }
        emitted = False
        try:
            with httpx.stream("POST", self._url(), headers=self._headers(), json=body,
                              timeout=self.cfg.get("timeout", 120)) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        tok = delta.get("content")
                        if tok:
                            emitted = True
                            yield tok
                    except Exception:
                        continue
        except Exception:
            if not emitted:
                yield self.chat(question, results)
                return
        if not emitted:
            yield self.chat(question, results)

    def test(self) -> str:
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "user", "content": "请只回复两个字：正常"}],
            "temperature": 0,
            "max_tokens": 64,
            "stream": False,
        }
        t0 = time.time()
        data = self._call(body)
        dt = time.time() - t0
        message = data["choices"][0]["message"]
        text = _extract_content(message) or "(空响应)"
        return f"连接成功（{dt:.1f}s），模型 {self.cfg['model']} 返回：{text[:200]}"


def get_llm(cfg: dict | None = None):
    llm = get_llm_config(cfg or load_config())
    if llm["key"] == "mock" or not llm["base_url"] or not llm.get("api_key"):
        return MockLLM(), llm
    return OpenAICompatibleLLM(llm), llm


def mask_providers(providers: dict) -> dict:
    masked = {}
    for k, v in (providers or {}).items():
        entry = dict(v)
        raw_key = str(entry.pop("api_key", "") or "")
        entry["has_api_key"] = bool(raw_key)
        if len(raw_key) > 8:
            entry["api_key_masked"] = raw_key[:4] + "****" + raw_key[-4:]
        elif raw_key:
            entry["api_key_masked"] = "****"
        else:
            entry["api_key_masked"] = ""
        masked[k] = entry
    return masked


def save_llm_config(active: str, provider: dict, params: dict | None = None) -> dict:
    cfg = load_config()
    providers = cfg.setdefault("llm", {}).setdefault("providers", {})
    entry = providers.setdefault(active, {})
    for key in ("name", "base_url", "api_key", "model"):
        if key in provider:
            entry[key] = provider[key]
    cfg["llm"]["active"] = active
    if params:
        if "temperature" in params:
            cfg["llm"]["temperature"] = float(params["temperature"])
        if "max_tokens" in params:
            cfg["llm"]["max_tokens"] = int(params["max_tokens"])
        if "timeout_seconds" in params:
            cfg["llm"]["timeout_seconds"] = int(params["timeout_seconds"])
    _write_yaml(cfg, CONFIG_PATH)
    return get_llm_config(cfg)


def save_security_config(cloud_allowed_levels: list[str], redact_pii: bool) -> dict:
    cfg = load_config()
    valid = [lvl for lvl in cloud_allowed_levels if lvl in ("L1", "L2")]
    cfg["security"] = {
        "cloud_allowed_levels": valid or ["L1"],
        "redact_pii": bool(redact_pii),
    }
    _write_yaml(cfg, CONFIG_PATH)
    return get_security_config(cfg)


def _write_yaml(cfg: dict, path: Path):
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        f.write("# KnowBase 模型配置 —— 由 Web UI 自动更新\n")
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
