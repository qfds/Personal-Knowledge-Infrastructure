"""Pluggable LLM gateway (OpenAI-compatible) + mock mode + L1/L2/L3 security gate."""
from __future__ import annotations
import hashlib
import ipaddress
import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import httpx

from .config import get_llm_config, get_security_config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "models.yaml"

# M5-1 fact grading (design sec.5): the answer body stays as before, then a
# structured fact block the backend parses and validates. Substring-valid
# quotes prove authenticity only, never support.
PROMPT_VERSION = "m5-4c-honest-partial-v3-table-category"
SYSTEM_PROMPT = """你是个人知识库助手。只使用下面提供的证据片段回答用户问题。
规则：
0a. 用户问题在提示词开头以【用户问题】标明，末尾再次重复。主题式短问（如“Windows各个版本的区别”）是明确问题，不得以“未提出具体问题”为由拒答；按证据能确认的范围充分或部分回答。
0. 回答第一行必须声明决策，三选一：【决策：充分回答】/【决策：部分回答】/【决策：不足拒答】。
1. 每个关键事实用 [证据N] 标注（N 对应片段编号）。
2. 证据分三档处理（诚实部分回答口径，老板 2026-12-23 决策）：
   - 充分：证据能确认主要所问，直接回答，声明充分回答。
   - 部分：证据只能确认主要所问的一部分时，声明部分回答，只回答证据能确认的部分（须是主要所问之一，且有原文直接支持或可复算推导），并另起一行以“尚待补充材料确认：”列明未确认的部分。不得把主题相关但不能证明所问限定的材料写成答案，不得冒充完整回答。
   - 不足：主要所问无法确认（只有背景、定义、相邻条文或主题相关材料）时，声明不足拒答，明确说“知识库中没有足够材料”，不得用相关材料拼凑答案。
   自检：下结论前逐条问，证据是否直接证明所问的限定条件；主题相关不等于充分，标题提及不算支持。
3. 区分原文直接支持、跨资料归纳和推论；若资料存在冲突，需列出冲突来源。
4. 用中文清晰、结构化地回答。分类/对比/区别/清单类问题必须用 Markdown 表格分类呈现：先一句结论，再用二级标题分节，核心对比用表格（首列为分类维度，如版本/类别/项目，后列为各对象或要点，单元格短句并带 [证据N]），表格后用要点补充例外与未确认项；不要把可分类内容写成长段落。
5. 正文之后另起一行输出“事实分级清单：”，把正文中的关键事实逐条列出，每条一行，严格用以下四种格式之一：
- [DIRECT] <原文明确表达的事实> [证据N] 引文：「<从证据片段逐字复制的原文片段>」
- [DERIVED] <计算得出的事实> [证据N] 推导：<输入数值、公式、单位、计算结果> 引文：「<输入数值的原文片段>」
- [INFERENCE] <推断出的事实> [证据N] 依据：<推断依据与关键假设> 引文：「<依据的原文片段>」
- [UNCONFIRMED] <无法确认的事项> 缺失证据：<缺少哪种证据>
6. 引文必须逐字复制证据片段原文，只复制一段连续原文，不得改写、缩写、拼接多段、加编号或用省略号；没有原文直接支持的事实不得标 DIRECT；计算结果必须标 DERIVED 并给出可复算的推导；推断必须标 INFERENCE 并说明依据；证据不足必须标 UNCONFIRMED 说明缺什么，不得用推断填充无法确认的事项。即使拒答，也要输出事实分级清单，至少包含一条 UNCONFIRMED。
"""

# S1-09: appended to a partial answer when max_tokens is already at the 32768
# cap and the response is still truncated (finish_reason == "length").
TRUNCATION_MARKER = "\n\n【回答因推理预算不足被截断，未完成】"

# M5-4a: \b does NOT fire between a CJK character and a digit (both are
# \w in Unicode mode), which is why phone numbers glued to Chinese text
# leaked (redact hit rate 0.333). Use digit lookarounds instead.
PII_PATTERNS = [
    (re.compile(r"(?<!\d)\d{17}[\dXx](?![\dXx])"), "[身份证已脱敏]"),
    (re.compile(r"(?<!\d)[1-9]\d{14}(?!\d)"), "[身份证已脱敏]"),
    (re.compile(r"(?<!\d)(?:\+?86[\s\-.]?)?1[3-9]\d[\s\-.]?\d{4}[\s\-.]?\d{4}(?!\d)"),
     "[手机已脱敏]"),
    # Fullwidth-digit mobile/ID (CJK input methods); ASCII patterns miss these.
    (re.compile(r"１[３-９][０-９]{9}"), "[手机已脱敏]"),
    (re.compile(r"[０-９]{17}[０-９Ｘｘ]"), "[身份证已脱敏]"),
    # Landline with or without separator (real corpus: half had no separator).
    # Subscriber number 6-8 digits: 6-digit user numbers exist (M5-4b audit
    # found 03xx-xxxxxx residual); area code must start with 0.
    (re.compile(r"(?<!\d)0\d{2,3}[\s-]?\d{6,8}(?!\d)"), "[电话已脱敏]"),
    # Fullwidth-digit landline (M5-4b synthetic miss; fullwidth previously
    # covered only mobile/ID).
    (re.compile(r"(?<![０-９])０[０-９]{2,3}[\s\-－]?[０-９]{6,8}(?![０-９])"),
     "[电话已脱敏]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱已脱敏]"),
    (re.compile(r"(?:sk|nvapi|ghp|gho|xox[baprs])[-_][A-Za-z0-9_-]{12,}"), "[密钥已脱敏]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[密钥已脱敏]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{12,}"), "[密钥已脱敏]"),
    (re.compile(r"(?i)(api[_-]?key|access[_-]?token|secret|password|passwd)"
                r"\s*[:=]\s*\S+"), r"\1=[密钥已脱敏]"),
    (re.compile(r"(密码|密钥|口令|令牌)\s*[:：=]\s*\S+"), r"\1：[密钥已脱敏]"),
    (re.compile(r"(?<!\d)\d{4}(?:[\s-]\d{4}){3}(?:[\s-]\d{1,3})?(?!\d)"),
     "[银行卡已脱敏]"),
    (re.compile(r"(?<!\d)[3-6]\d{15,18}(?!\d)"), "[银行卡已脱敏]"),
]


_LOCAL_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "169.254.0.0/16", "100.64.0.0/10",
    "::1/128", "fc00::/7", "fe80::/10",
))


def is_local_endpoint(llm_cfg: dict) -> bool:
    """Local = explicit local flag, loopback, private/LAN IP, *.local.

    Conservative: public IPs and ordinary DNS names are cloud. DNS is
    never resolved for this decision (no rebinding surprises). An
    explicit local=False overrides host detection; local=True is the
    user's explicit marking for a LAN hostname.
    """
    if llm_cfg.get("key") == "mock":
        return True
    base_url = str(llm_cfg.get("base_url") or "").strip()
    if not base_url:
        return True
    if llm_cfg.get("local") is True:
        return True
    if llm_cfg.get("local") is False:
        return False
    host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    if host in ("localhost", "host.docker.internal") or host.endswith(".localhost") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(ip in net for net in _LOCAL_NETWORKS)


def provider_kind(key: str, entry: dict) -> str:
    """mock | local | cloud | unusable (cloud endpoint without key)."""
    entry = entry or {}
    base_url = str(entry.get("base_url") or "").strip()
    if key == "mock" or not base_url:
        return "mock"
    cfg = dict(entry); cfg["key"] = key
    if is_local_endpoint(cfg):
        return "local"
    return "cloud" if str(entry.get("api_key") or "").strip() else "unusable"


def model_availability(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    llm = cfg.get("llm", {}) or {}
    providers = llm.get("providers", {}) or {}
    local = [k for k, v in providers.items() if provider_kind(k, v) == "local"]
    cloud = [k for k, v in providers.items() if provider_kind(k, v) == "cloud"]
    return {
        "has_local_model": bool(local),
        "has_cloud_model": bool(cloud),
        "deep_available": bool(local or cloud),
        "local_providers": local,
        "cloud_providers": cloud,
        "active": llm.get("active", "mock"),
        "active_kind": provider_kind(llm.get("active", "mock"),
                                     providers.get(llm.get("active", "mock"), {})),
    }


def _provider_llm_config(cfg: dict, key: str) -> dict:
    base = get_llm_config(cfg)
    entry = (cfg.get("llm", {}).get("providers", {}) or {}).get(key, {}) or {}
    base.update({
        "key": key,
        "name": entry.get("name", key),
        "base_url": str(entry.get("base_url", "") or ""),
        "api_key": str(entry.get("api_key", "") or ""),
        "model": str(entry.get("model", key) or key),
        "local": entry.get("local"),
    })
    return base


def select_llm_config(cfg: dict, security_mode: str = "standard") -> dict | None:
    """Pick the model that may answer under this security mode.

    strict_local -> local provider only (active first). standard ->
    active if usable, else first cloud, else first local. None when
    no usable model exists (Mock does not count).
    """
    avail = model_availability(cfg)
    active = avail["active"]
    if security_mode == "strict_local":
        order = ([active] if active in avail["local_providers"] else []) + \
            [k for k in avail["local_providers"] if k != active]
    else:
        usable = avail["cloud_providers"] + avail["local_providers"]
        order = ([active] if active in usable else []) + \
            [k for k in avail["cloud_providers"] if k != active] + \
            [k for k in avail["local_providers"] if k != active]
    return _provider_llm_config(cfg, order[0]) if order else None


def redact_text(text: str, extra_terms=()) -> tuple[str, int]:
    count = 0
    out = text
    for pat, repl in PII_PATTERNS:
        out, n = pat.subn(repl, out)
        count += n
    # M5-4a: customer/project names cannot be regex-detected; they come
    # from security.redact_terms in models.yaml (literal terms).
    for term in extra_terms or ():
        term = str(term).strip()
        if term:
            n = out.count(term)
            if n:
                out = out.replace(term, "[名称已脱敏]")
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
        if sec.get("redact_pii"):
            # M5-4a: L1 is not PII-free (real corpus L1 blocks contain
            # phones/emails) and the prompt also carries locator fields
            # (file_name/section/sheet_name) -- redact all of them, any
            # allowed level, before cloud egress.
            terms = sec.get("redact_terms") or ()
            txt, n = redact_text(item.get("text") or "", terms)
            item["text"] = txt
            redacted += n
            payload = dict(item.get("payload") or {})
            for field_name in ("file_name", "section", "sheet_name"):
                if payload.get(field_name):
                    v, n = redact_text(str(payload[field_name]), terms)
                    payload[field_name] = v
                    redacted += n
            item["payload"] = payload
        kept.append(item)

    return kept, {
        "cloud_outbound": True,
        "blocked_count": blocked,
        "redacted_count": redacted,
        "allowed_levels": sorted(allowed),
    }


def redact_question_for_cloud(question: str, llm_cfg: dict) -> str:
    """M5-4a: the user question is part of the outbound prompt; redact it
    like evidence when the endpoint is not local. Local/mock unchanged."""
    if is_local_endpoint(llm_cfg):
        return question
    sec = get_security_config()
    if not sec.get("redact_pii"):
        return question
    return redact_text(question or "", sec.get("redact_terms") or ())[0]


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
    return (f"【用户问题】{question}\n\n证据片段：\n\n" + "\n\n".join(parts)
            + f"\n\n【再次确认用户问题】{question}\n请按规则回答上述问题：")


# ---- M4-0 T2: chat send verification (four states, no plaintext stored) ----
# State 1 Final selected (recorded by main.py, pre security gate),
# state 2 prompt serialization, state 3 HTTP client send boundary,
# state 4 provider usage + finish_reason. The SHA-256 is computed on the
# exact bytes httpx serializes for the request, at the send boundary, with
# no field reordering or text normalization. Without a provider-side digest
# the receipt status stays PROVIDER_RECEIPT_UNVERIFIED: client send complete
# is never claimed as provider receipt verified. Headers/keys are never
# recorded (secret denylist, spec supplement).
SERIALIZATION_HASH_VERSION = "httpx-json-v1"
PROMPT_EVIDENCE_CHAR_LIMIT = 1800  # build_prompt truncation, recorded not changed


def _serialize_body(body: dict) -> bytes:
    """Bytes httpx will put on the wire for json=body (same construction)."""
    return httpx.Request("POST", "http://placeholder.invalid/",
                         json=body).content


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_serialization_record(question: str, results: list[dict],
                                prompt: str) -> dict:
    evidence = []
    for i, r in enumerate(results, 1):
        text = r.get("text") or ""
        serialized = text[:PROMPT_EVIDENCE_CHAR_LIMIT]
        evidence.append({
            "index": i,
            "unit_id": r.get("id"),
            "sensitivity": (r.get("payload") or {}).get("sensitivity"),
            "text_chars": len(text),
            "serialized_chars": len(serialized),
            "truncated": len(text) > PROMPT_EVIDENCE_CHAR_LIMIT,
            "serialized_sha256": _digest(serialized.encode("utf-8")),
        })
    return {
        "evidence": evidence,
        "evidence_count": len(evidence),
        "truncated_count": sum(1 for e in evidence if e["truncated"]),
        "prompt_chars": len(prompt),
        "prompt_bytes": len(prompt.encode("utf-8")),
        "prompt_sha256": _digest(prompt.encode("utf-8")),
        # Local heuristic only; API usage tokens are stored separately.
        "estimated_prompt_tokens": math.ceil(len(prompt) / 2),
        "token_estimate_method": "ceil(prompt_chars/2) heuristic",
    }


def _new_verification(results: list[dict], prompt_record: dict | None) -> dict:
    return {
        "serialization_hash_version": SERIALIZATION_HASH_VERSION,
        "prompt_evidence_unit_ids": [r.get("id") for r in results],
        "prompt_serialization": prompt_record,
        "http_attempts": [],
        "usage_rounds": [],
        "usage": None,
        "finish_reason": None,
        "verification_status": "PENDING",
        "provider_receipt_status": "PROVIDER_RECEIPT_UNVERIFIED",
        "error": None,
    }


def _finalize_verification(v: dict) -> dict:
    attempts = v.get("http_attempts") or []
    if v.get("verification_status") in ("NOT_SENT_NO_EVIDENCE",
                                        "NOT_SENT_MOCK"):
        return v
    if attempts and all(a.get("payload_match") for a in attempts):
        v["verification_status"] = "CLIENT_PAYLOAD_MATCH"
    elif attempts:
        v["verification_status"] = "CLIENT_PAYLOAD_MISMATCH"
    else:
        v["verification_status"] = "SEND_NOT_ATTEMPTED"
    ok = [a for a in attempts if a.get("response_received")
          and a.get("http_status") == 200]
    last = ok[-1] if ok else (attempts[-1] if attempts else None)
    if last:
        v["final_request"] = {
            "request_bytes": last.get("request_bytes"),
            "request_sha256": last.get("request_sha256"),
            "model": last.get("model"),
            "token_param": last.get("token_param"),
            "max_tokens": last.get("max_tokens"),
            "temperature": last.get("temperature"),
            "stream": last.get("stream"),
            "http_status": last.get("http_status"),
            "response_received": last.get("response_received"),
        }
    return v


class MockLLM:
    def __init__(self):
        self.last_verification = None
        self.last_finish_reason = None
        self.last_truncated = False

    def chat(self, question: str, results: list[dict]) -> str:
        v = _new_verification(results, None)
        v["verification_status"] = "NOT_SENT_MOCK"
        self.last_verification = v
        if not results:
            return ("【决策：不足拒答】\n知识库中没有足够材料回答这个问题（或相关证据受安全策略限制未发送）。\n\n"
                    "事实分级清单：\n"
                    "- [UNCONFIRMED] 问题所问事项 缺失证据：无可发送的证据片段")
        top = results[0]
        raw = top.get("text") or ""
        text = raw[:300].replace("\n", " ")
        quote = raw.split("\n")[0][:60].strip() or raw[:60].strip()
        return (
            f"【决策：部分回答】\n（Mock 模式，未调用真实模型）根据知识库中最相关的片段 [证据1]：\n\n{text}…\n\n尚待补充材料确认：Mock 模式不判断证据充分性。\n\n"
            f"共检索到 {len(results)} 个相关片段。请在“模型配置”页配置模型后切换真实模型。\n\n"
            f"事实分级清单：\n- [DIRECT] 最相关片段原文 [证据1] 引文：「{quote}」\n- [UNCONFIRMED] 证据充分性 缺失证据：Mock 模式未做三态校准"
        )

    def stream_events(self, question: str, results: list[dict]) -> Iterator[dict]:
        ans = self.chat(question, results)
        for i in range(0, len(ans), 18):
            yield {"type": "token", "delta": ans[i:i + 18]}
            time.sleep(0.01)
        yield {"type": "finish", "reason": "stop"}

    def stream_chat(self, question: str, results: list[dict]) -> Iterator[str]:
        for ev in self.stream_events(question, results):
            if ev.get("type") == "token":
                yield ev["delta"]


def _extract_content(message: dict) -> str:
    content = message.get("content")
    if content and str(content).strip():
        return str(content)
    # S1-10: a reasoning draft is never an answer. No content -> "" and the
    # caller raises an explicit failure.
    return ""


# Adapter: output-token parameter name differs by provider/model generation.
# Azure OpenAI and OpenAI gpt-5+/o-series reject `max_tokens` with
# 400 unsupported_parameter and require `max_completion_tokens`; most other
# OpenAI-compatible providers (DeepSeek, NVIDIA NIM, Ollama) use `max_tokens`.
_COMPLETION_TOKENS_HOSTS = ("azure.com", "openai.com")
_COMPLETION_TOKENS_MODEL = re.compile(r"^(gpt-([5-9]|\d{2,})|o[1-9])\b", re.I)


def token_param_name(cfg: dict) -> str:
    host = (urlparse(str(cfg.get("base_url") or "")).hostname or "").lower()
    if any(host == h or host.endswith("." + h) for h in _COMPLETION_TOKENS_HOSTS):
        return "max_completion_tokens"
    if _COMPLETION_TOKENS_MODEL.match(str(cfg.get("model") or "").strip()):
        return "max_completion_tokens"
    return "max_tokens"


def _is_unsupported_temperature(status: int, text: str) -> bool:
    return status == 400 and "temperature" in text and (
        "unsupported_value" in text or "unsupported_parameter" in text)


def _is_unsupported_max_tokens(status: int, text: str) -> bool:
    return status == 400 and "max_tokens" in text and (
        "unsupported_parameter" in text or "max_completion_tokens" in text)


class _RetryRoundWithCompletionTokens(Exception):
    pass


class OpenAICompatibleLLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        # S1-09: set by chat(); main.py reads last_truncated for /chat.
        self.last_truncated = False
        self.last_finish_reason = None
        # M4-0 T2 send verification of the last chat/stream call.
        self.last_verification = None
        self._verification_open = False
        # Set when the server rejects max_tokens (adapter fallback, once).
        self._token_param_override: str | None = None
        self._drop_temperature = False

    def _token_param(self) -> str:
        return self._token_param_override or token_param_name(self.cfg)

    def _build_body(self, messages: list[dict], max_tokens: int,
                    temperature: float, stream: bool) -> dict:
        body = {
            "model": str(self.cfg["model"]),
            "messages": messages,
            self._token_param(): max_tokens,
            "stream": stream,
        }
        # Adapter: max_completion_tokens-generation models (Azure/OpenAI
        # gpt-5+/o-series) accept only the default temperature; sending any
        # other value is a 400 unsupported_value. Omit it for those models.
        if self._token_param() == "max_tokens" and not self._drop_temperature:
            body["temperature"] = temperature
        return body

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if str(self.cfg.get("api_key") or "").strip():
            headers["Authorization"] = f"Bearer {self.cfg['api_key']}"
        return headers

    def _url(self) -> str:
        return self.cfg["base_url"].rstrip("/") + "/chat/completions"

    def _record_attempt(self, body: dict, request, *, round_no: int,
                        stream: bool) -> dict:
        """M4-0 T2 state 3: digest the actual serialized bytes at the HTTP
        client send boundary and compare with the body-build expectation."""
        expected = _digest(_serialize_body(body))
        actual_bytes = request.content
        actual = _digest(actual_bytes)
        token_param = ("max_completion_tokens"
                       if "max_completion_tokens" in body else "max_tokens")
        attempt = {
            "round": round_no,
            "stream": stream,
            "model": body.get("model"),
            "token_param": token_param,
            "max_tokens": body.get(token_param),
            "temperature": body.get("temperature"),
            "temperature_omitted": "temperature" not in body,
            "request_bytes": len(actual_bytes),
            "request_sha256": actual,
            "expected_sha256": expected,
            "payload_match": actual == expected,
            "delivered_to_http_client": True,
            "http_status": None,
            "response_received": False,
            "error": None,
        }
        if self._verification_open and self.last_verification is not None:
            attempt["attempt"] = len(
                self.last_verification["http_attempts"]) + 1
            self.last_verification["http_attempts"].append(attempt)
        return attempt

    def _call(self, body: dict, round_no: int = 1) -> dict:
        """Transport layer only (S1-09).

        Retries 429/408/5xx/timeout/transport errors, max 3 attempts, backoff
        1.5*(attempt+1)s. The request body is sent byte-identical on every
        attempt (max_tokens is never changed here). 400 is not retried.
        Truncation amplification lives in chat(), not here.
        """
        url = self._url()
        headers = self._headers()
        last_exc: Exception | None = None
        last_status: int | None = None
        for attempt in range(4):
            request = httpx.Request("POST", url, headers=headers, json=body)
            rec = self._record_attempt(body, request, round_no=round_no,
                                       stream=False)
            try:
                with httpx.Client(
                        timeout=self.cfg.get("timeout", 120)) as client:
                    resp = client.send(request)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                last_exc = e
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"模型请求失败（重试 3 次）：{e}")
            rec["http_status"] = resp.status_code
            rec["response_received"] = True
            if resp.status_code == 200:
                return resp.json()
            last_status = resp.status_code
            if resp.status_code == 400:
                if ("max_tokens" in body
                        and self._token_param_override is None
                        and _is_unsupported_max_tokens(resp.status_code, resp.text)):
                    self._token_param_override = "max_completion_tokens"
                    body = {("max_completion_tokens" if k == "max_tokens" else k): v
                            for k, v in body.items()}
                    body.pop("temperature", None)
                    self._drop_temperature = True
                    continue
                if ("temperature" in body and not self._drop_temperature
                        and _is_unsupported_temperature(resp.status_code, resp.text)):
                    self._drop_temperature = True
                    body = {k: v for k, v in body.items() if k != "temperature"}
                    continue
                raise RuntimeError(f"HTTP 400: {resp.text[:400]}")
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"模型请求失败（重试 3 次）：HTTP {resp.status_code}: {resp.text[:400]}")
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
        if last_status is not None:
            raise RuntimeError(f"模型请求失败（重试 3 次）：HTTP {last_status}")
        raise RuntimeError(f"模型请求失败（重试 3 次）：{last_exc}")

    def _begin_verification(self, question, results, prompt):
        # Stream fallback re-enters chat(): keep the same verification so
        # stream attempts and chat attempts stay in one record.
        if self._verification_open and self.last_verification is not None:
            return self.last_verification
        v = _new_verification(
            results, prompt_serialization_record(question, results, prompt))
        self.last_verification = v
        self._verification_open = True
        return v

    def chat(self, question: str, results: list[dict]) -> str:
        if not results:
            v = _new_verification(results, None)
            v["verification_status"] = "NOT_SENT_NO_EVIDENCE"
            self.last_verification = v
            self._verification_open = False
            return "知识库中没有足够材料回答这个问题（或命中的敏感文档已被安全闸门拦截）。"
        question = redact_question_for_cloud(question, self.cfg)
        prompt = build_prompt(question, results)
        v = self._begin_verification(question, results, prompt)
        # S1-09: code default max_tokens is 2048 again.
        max_tokens = int(self.cfg.get("max_tokens", 2048))
        self.last_truncated = False
        self.last_finish_reason = None
        try:
            return self._chat_rounds(prompt, v, max_tokens, 1)
        except Exception as exc:
            v["error"] = f"{type(exc).__name__}: {exc}"
            _finalize_verification(v)
            raise
        finally:
            self._verification_open = False

    def _chat_rounds(self, prompt, v, max_tokens, round_no):
        while True:
            body = self._build_body(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": prompt}],
                max_tokens, float(self.cfg.get("temperature", 0.2)), False)
            data = self._call(body, round_no=round_no)
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError):
                raise RuntimeError(f"响应格式异常：{str(data)[:300]}")
            finish_reason = data["choices"][0].get("finish_reason")
            self.last_finish_reason = finish_reason
            v["finish_reason"] = finish_reason
            v["usage"] = data.get("usage")
            v["usage_rounds"].append(
                {"round": round_no, "usage": data.get("usage"),
                 "finish_reason": finish_reason})
            text = _extract_content(message)
            # S1-09: truncation amplification ONLY on finish_reason == "length".
            if finish_reason == "length":
                if max_tokens < 32768:
                    max_tokens = min(max_tokens * 2, 32768)
                    round_no += 1
                    continue
                self.last_truncated = True
                _finalize_verification(v)
                if text:
                    return text + TRUNCATION_MARKER
                return TRUNCATION_MARKER
            if not text:
                raise RuntimeError("模型返回空内容（可能 max_tokens 不足或内容被过滤）")
            _finalize_verification(v)
            return text

    def stream_events(self, question: str, results: list[dict]) -> Iterator[dict]:
        if not results:
            v = _new_verification(results, None)
            v["verification_status"] = "NOT_SENT_NO_EVIDENCE"
            self.last_verification = v
            self._verification_open = False
            yield {
                "type": "token",
                "delta": "知识库中没有足够材料回答这个问题（或命中的敏感文档已被安全闸门拦截）。",
            }
            yield {"type": "finish", "reason": "stop"}
            return
        question = redact_question_for_cloud(question, self.cfg)
        prompt = build_prompt(question, results)
        v = self._begin_verification(question, results, prompt)
        # S1-09/S1-21: code default max_tokens is 2048 again.
        max_tokens = int(self.cfg.get("max_tokens", 2048))
        round_no = 1  # round 1 is the first generation; retries start at 2
        while True:
            body = self._build_body(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": prompt}],
                max_tokens, float(self.cfg.get("temperature", 0.2)), True)
            # Per-round buffer: reset every round; tokens are yielded live
            # and the frontend discards a superseded round on the retry event.
            round_tokens: list[str] = []
            emitted_content = False  # this round only
            finish_reason = None
            request = httpx.Request("POST", self._url(),
                                    headers=self._headers(), json=body)
            rec = self._record_attempt(body, request, round_no=round_no,
                                       stream=True)
            try:
                with httpx.Client(
                        timeout=self.cfg.get("timeout", 180)) as client:
                    resp = client.send(request, stream=True)
                    try:
                        rec["http_status"] = resp.status_code
                        rec["response_received"] = True
                        if resp.status_code != 200:
                            err_text = resp.read().decode("utf-8", "replace")
                            if ("max_tokens" in body
                                    and self._token_param_override is None
                                    and _is_unsupported_max_tokens(resp.status_code, err_text)):
                                # Adapter fallback (same as _call): rename and
                                # re-issue this round; no content emitted yet.
                                self._token_param_override = "max_completion_tokens"
                                self._drop_temperature = True
                                raise _RetryRoundWithCompletionTokens()
                            if ("temperature" in body and not self._drop_temperature
                                    and _is_unsupported_temperature(resp.status_code, err_text)):
                                self._drop_temperature = True
                                raise _RetryRoundWithCompletionTokens()
                            raise RuntimeError(f"HTTP {resp.status_code}: {err_text[:400]}")
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload)
                                if chunk.get("usage"):
                                    v["usage"] = chunk["usage"]
                                choice = (chunk.get("choices") or [{}])[0]
                                if choice.get("finish_reason"):
                                    finish_reason = choice["finish_reason"]
                                delta = choice.get("delta") or {}
                                r_tok = delta.get("reasoning_content")
                                if r_tok:
                                    yield {"type": "reasoning", "delta": r_tok}
                                tok = delta.get("content")
                                if tok:
                                    emitted_content = True
                                    round_tokens.append(tok)
                                    yield {"type": "token", "delta": tok}
                            except Exception:
                                continue
                    finally:
                        resp.close()
            except _RetryRoundWithCompletionTokens:
                continue
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                if not emitted_content:
                    # S1-10: stream failed mid-way before any content in this
                    # round -> fall back to non-streaming chat(), which itself
                    # fails explicitly on empty content.
                    yield {"type": "token", "delta": self.chat(question, results)}
                    yield {"type": "finish", "reason": "stop"}
                    return
                raise
            # S1-21 retry protocol: a round ending with finish_reason ==
            # "length" and max_tokens < 32768 yields a retry event, then the
            # round is re-issued with doubled max_tokens (max 2 retries:
            # 16384 -> 32768). At 32768 still truncated, the partial
            # content already yielded as tokens is kept and the finish event
            # carries reason "length" (main.py sets done.truncated=true).
            v["finish_reason"] = finish_reason
            self.last_finish_reason = finish_reason
            v["usage_rounds"].append(
                {"round": round_no, "usage": v.get("usage"),
                 "finish_reason": finish_reason,
                 "usage_source": ("stream_chunk" if v.get("usage")
                                  else "not_returned_stream")})
            if finish_reason == "length" and max_tokens < 32768:
                yield {"type": "retry", "round": round_no + 1, "reason": "length"}
                max_tokens = min(max_tokens * 2, 32768)
                round_no += 1
                continue
            self._verification_open = False
            _finalize_verification(v)
            if finish_reason == "length":
                yield {"type": "finish", "reason": "length"}
                return
            if not emitted_content:
                # S1-10: empty content with finish_reason stop /
                # content_filter / missing -> explicit failure, no
                # amplification, no retry. Never yield a reasoning draft.
                raise RuntimeError(
                    "模型返回空内容（流式输出结束时未收到任何正文，"
                    f"finish_reason={finish_reason!r}）")
            yield {"type": "finish", "reason": finish_reason or "stop"}
            return

    def stream_chat(self, question: str, results: list[dict]) -> Iterator[str]:
        for ev in self.stream_events(question, results):
            if ev.get("type") == "token":
                yield ev["delta"]

    def test(self) -> str:
        body = self._build_body(
            [{"role": "user", "content": "请只回复两个字：正常"}], 64, 0, False)
        t0 = time.time()
        data = self._call(body)
        dt = time.time() - t0
        message = data["choices"][0]["message"]
        text = _extract_content(message) or "(空响应)"
        return f"连接成功（{dt:.1f}s），模型 {self.cfg['model']} 返回：{text[:200]}"


def get_llm(cfg: dict | None = None, security_mode: str = "standard"):
    cfg = cfg or load_config()
    selected = select_llm_config(cfg, security_mode)
    if selected is None:
        return MockLLM(), get_llm_config(cfg)
    return OpenAICompatibleLLM(selected), selected


def mask_providers(providers: dict) -> dict:
    masked = {}
    for k, v in (providers or {}).items():
        entry = dict(v)
        raw_key = str(entry.pop("api_key", "") or "")
        entry["has_api_key"] = bool(raw_key)
        entry["kind"] = provider_kind(k, v)
        entry["is_local"] = entry["kind"] == "local"
        entry["deletable"] = k != "mock"
        if len(raw_key) > 8:
            entry["api_key_masked"] = raw_key[:4] + "****" + raw_key[-4:]
        elif raw_key:
            entry["api_key_masked"] = "****"
        else:
            entry["api_key_masked"] = ""
        masked[k] = entry
    return masked


def _norm_provider_name(name) -> str:
    """Display-name comparison key: NFKC + whitespace collapse + casefold."""
    return " ".join(unicodedata.normalize("NFKC", str(name or "")).split()).casefold()


def _check_duplicate_provider_name(providers: dict, name, exclude_key=None):
    norm = _norm_provider_name(name)
    if not norm:
        return
    for k, v in (providers or {}).items():
        if exclude_key is not None and k == exclude_key:
            continue
        if _norm_provider_name((v or {}).get("name") or k) == norm:
            raise ValueError(f"显示名称「{str(name).strip()}」与现有供应商重名，请改名后再保存")


def save_llm_config(active: str, provider: dict, params: dict | None = None, set_active: bool = False) -> dict:
    cfg = load_config()
    providers = cfg.setdefault("llm", {}).setdefault("providers", {})
    if "name" in provider:
        _check_duplicate_provider_name(providers, provider.get("name"), exclude_key=active)
    entry = providers.setdefault(active, {})
    for key in ("name", "base_url", "api_key", "model", "local"):
        if key in provider:
            entry[key] = provider[key]
    if set_active:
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


def create_provider(provider: dict, params: dict | None = None,
                    set_active: bool = False) -> dict:
    """Create a user-defined provider (test-before-save is the caller's
    job, same as editing). Returns get_llm_config with new key in
    ``created_key``. Existing providers are never touched."""
    name = str(provider.get("name") or "").strip()
    base_url = str(provider.get("base_url") or "").strip()
    model = str(provider.get("model") or "").strip()
    if not name or not base_url or not model:
        raise ValueError("名称、Base URL、模型名称必填")
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Base URL 必须是 http(s):// 开头的完整地址")
    cfg = load_config()
    providers = cfg.setdefault("llm", {}).setdefault("providers", {})
    _check_duplicate_provider_name(providers, name)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or ("local-model" if provider.get("local") else "provider")
    key, n = slug, 2
    while key in providers:
        key = f"{slug}-{n}"; n += 1
    entry = {"name": name, "base_url": base_url, "model": model,
             "api_key": str(provider.get("api_key") or ""),
             "created_by_ui": True}
    if "local" in provider:
        entry["local"] = bool(provider["local"])
    if provider_kind(key, entry) == "unusable":
        raise ValueError("云端端点必须填写 API Key（本地端点可留空）")
    providers[key] = entry
    if set_active:
        cfg["llm"]["active"] = key
    if params:
        if "temperature" in params:
            cfg["llm"]["temperature"] = float(params["temperature"])
        if "max_tokens" in params:
            cfg["llm"]["max_tokens"] = int(params["max_tokens"])
        if "timeout_seconds" in params:
            cfg["llm"]["timeout_seconds"] = int(params["timeout_seconds"])
    _write_yaml(cfg, CONFIG_PATH)
    out = get_llm_config(cfg); out["created_key"] = key
    return out


def delete_provider(key: str) -> dict:
    """Delete any provider except Mock (kept for testing).

    Built-in and currently-active providers are deletable (owner
    decision 2026-12-24); deleted built-ins can be re-added from the
    presets. If the active provider is deleted (or active already
    dangles), active moves to the next usable provider (cloud first,
    then local, config order); with none usable it falls back to
    Mock, which model_availability reports as no usable model
    (deep Q&A disabled, quick search only) instead of leaving a
    dangling active pointer.
    """
    cfg = load_config()
    llm = cfg.setdefault("llm", {})
    providers = llm.setdefault("providers", {})
    if key == "mock":
        raise ValueError("Mock 是测试用假模型，保留不可删除")
    if key not in providers:
        raise ValueError("供应商不存在")
    was_active = llm.get("active") == key
    del providers[key]
    if was_active or llm.get("active") not in providers:
        avail = model_availability(cfg)
        usable = avail["cloud_providers"] + avail["local_providers"]
        if usable:
            llm["active"] = usable[0]
        else:
            providers.setdefault("mock", {"name": "Mock（测试用）",
                                          "base_url": "", "model": "mock"})
            llm["active"] = "mock"
    _write_yaml(cfg, CONFIG_PATH)
    out = get_llm_config(cfg)
    out["deleted_key"] = key
    out["was_active"] = was_active
    out["new_active"] = llm.get("active")
    out["availability"] = model_availability(cfg)
    return out


def set_active_provider(key: str) -> dict:
    cfg = load_config()
    providers = cfg.get("llm", {}).get("providers", {}) or {}
    if key not in providers:
        raise ValueError("供应商不存在")
    cfg.setdefault("llm", {})["active"] = key
    _write_yaml(cfg, CONFIG_PATH)
    return get_llm_config(cfg)


def save_security_config(cloud_allowed_levels: list[str], redact_pii: bool) -> dict:
    cfg = load_config()
    valid = [lvl for lvl in cloud_allowed_levels if lvl in ("L1", "L2")]
    # M5-4a: preserve redact_terms; the security form does not edit them and
    # must not silently wipe configured customer/project names.
    existing_terms = (cfg.get("security") or {}).get("redact_terms") or []
    cfg["security"] = {
        "cloud_allowed_levels": valid or ["L1"],
        "redact_pii": bool(redact_pii),
        "redact_terms": existing_terms,
    }
    _write_yaml(cfg, CONFIG_PATH)
    return get_security_config(cfg)


def _write_yaml(cfg: dict, path: Path):
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        f.write("# KnowBase 模型配置 —— 由 Web UI 自动更新\n")
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


def test_candidate(active: str, provider: dict, params: dict | None = None) -> str:
    """Test a candidate provider config WITHOUT writing models.yaml.

    api_key empty/missing -> reuse the saved key for that provider key.
    Raises RuntimeError with the failure reason; returns success message.
    """
    cfg = load_config()
    _all_providers = cfg.get("llm", {}).get("providers", {}) or {}
    if provider.get("name"):
        _check_duplicate_provider_name(_all_providers, provider.get("name"),
                                       exclude_key=None if active == "__new__" else active)
    saved = _all_providers.get(active, {}) or {}
    merged = dict(saved)
    for key in ("name", "base_url", "model", "local"):
        if provider.get(key):
            merged[key] = provider[key]
    if provider.get("api_key"):
        merged["api_key"] = provider["api_key"]
    llm_cfg = get_llm_config(cfg)
    llm_cfg.update({
        "key": active,
        "name": merged.get("name", active),
        "base_url": str(merged.get("base_url", "") or ""),
        "api_key": str(merged.get("api_key", "") or ""),
        "model": str(merged.get("model", active) or active),
        "local": merged.get("local"),
    })
    if params:
        if "temperature" in params:
            llm_cfg["temperature"] = float(params["temperature"])
        if "max_tokens" in params:
            llm_cfg["max_tokens"] = int(params["max_tokens"])
        if "timeout_seconds" in params:
            llm_cfg["timeout"] = int(params["timeout_seconds"])
    if active == "mock" or not llm_cfg["base_url"]:
        return "Mock 模式：无需外部模型，本地离线联调有效。"
    if not llm_cfg["api_key"] and not is_local_endpoint(llm_cfg):
        raise RuntimeError("云端端点必须填写 API Key（本地端点可留空）")
    return OpenAICompatibleLLM(llm_cfg).test()
