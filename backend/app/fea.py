"""Stage 5 M5-0: Fact Evidence Assessment (FEA) contract + citation-support
prescreen + calibration metrics.

Design constraints (stage-5 design v1.0, section 0/2/3):
- Citation existence != citation support. The prescreen here is a literal
  signal only (numbers / entities / token overlap / negation); it must
  never be reported as a support rate. Human labels decide support.
- AI candidate labels never overwrite human labels.
- Prescreen precision/recall, human-confirmed support rate and annotation
  agreement are reported separately, with numerator/denominator.
Pure stdlib; no DB access. Persistence is a later work package.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

FACT_TYPES = ("DIRECT", "DERIVED", "INFERENCE", "UNCONFIRMED")
HUMAN_LABELS = ("ENTAILS", "PARTIAL", "IRRELEVANT", "CONTRADICTS")
PRESCREEN_LABELS = ("SUPPORT_CANDIDATE", "PARTIAL_CANDIDATE", "UNSUPPORTED_CANDIDATE")

# Provisional numeric gates (report != gate).
# Prescreen is only a triage signal, so its bar is about triage quality,
# not about truth: precision keeps human review efficient, recall keeps
# true support from being silently dropped from the sample frame.
GATE_PRESCREEN_PRECISION_MIN = 0.80
GATE_PRESCREEN_RECALL_MIN = 0.80
GATE_ANNOTATION_AGREEMENT_MIN = 0.85
# Boss spot-check floor: at least 10 items and at least 10% of the frame.
BOSS_SPOTCHECK_MIN_ITEMS = 10
BOSS_SPOTCHECK_MIN_FRACTION = 0.10


@dataclass
class Run:
    """Question/Answer run identity (design section 2)."""
    question_id: str
    answer_run_id: str
    model: str = ""
    prompt_version: str = ""
    retrieval_params: dict = field(default_factory=dict)
    trace_id: str = ""
    run_version: str = ""  # code/git version that produced the answer

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    """Answer / partial / abstain decision with gate outcome (section 2)."""
    decision: str  # ANSWER / PARTIAL / ABSTAIN
    reason: str = ""
    gate_result: dict = field(default_factory=dict)

    def validate(self) -> list[str]:
        if self.decision not in ("ANSWER", "PARTIAL", "ABSTAIN"):
            return [f"bad decision {self.decision!r}"]
        return []

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Fact:
    fact_id: str
    fact_text: str
    fact_type: str = "UNCONFIRMED"  # one of FACT_TYPES
    derivation: str = ""
    inference_basis: str = ""
    uncertainty: str = ""
    validation_status: str = "PENDING"  # PENDING/VALID/INVALID
    # Many-to-many: one fact may rest on several evidence refs, and
    # evidence_refs do not correspond 1:1 with quote_spans.
    evidence_refs: list = field(default_factory=list)

    def validate(self) -> list[str]:
        errs = []
        if self.fact_type not in FACT_TYPES:
            errs.append(f"bad fact_type {self.fact_type!r}")
        if self.fact_type == "DERIVED" and not self.derivation:
            errs.append("DERIVED fact requires derivation (inputs/formula/unit)")
        if self.fact_type == "INFERENCE" and not self.inference_basis:
            errs.append("INFERENCE fact requires inference_basis")
        if self.fact_type == "UNCONFIRMED" and not self.uncertainty:
            errs.append("UNCONFIRMED fact requires uncertainty (missing evidence)")
        return errs


@dataclass
class EvidenceRef:
    evidence_id: str
    document_id: str = ""
    document_version: str = ""
    block_id: str = ""
    source_hash: str = ""  # hash of the original text the quote came from
    char_start: int | None = None  # offset in original/block text
    char_end: int | None = None
    quote_spans: list = field(default_factory=list)  # [{start,end,text,hash}]

    def validate(self) -> list[str]:
        errs = []
        if (self.char_start is not None and self.char_end is not None
                and self.char_end < self.char_start):
            errs.append("char_end < char_start")
        for span in self.quote_spans:
            if not isinstance(span, dict) or not {"start", "end"} <= set(span):
                errs.append(f"quote_span missing start/end: {span!r}")
            elif span["end"] < span["start"]:
                errs.append("quote_span end < start")
        return errs

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Assessment:
    """One fact-evidence pair: the M5-0 annotation unit."""
    fact_id: str
    evidence_id: str
    question_id: str = ""
    answer_run_id: str = ""
    prescreen_label: str = ""
    prescreen_signals: dict = field(default_factory=dict)
    candidate_label: str = ""   # AI candidate; never overwrites human_label
    human_label: str = ""       # one of HUMAN_LABELS, set by human only
    reviewer: str = ""
    annotation_version: str = ""
    annotation_status: str = "PENDING"  # PENDING/ANNOTATED/ADJUDICATED
    stratum: str = ""
    answer_hash: str = ""       # pins the original answer version assessed
    evidence_version: str = ""  # pins the original evidence version assessed
    cross_document: bool = False

    def set_candidate(self, label: str) -> None:
        """AI candidate label; never overwrites a human label."""
        if label and label not in HUMAN_LABELS:
            raise ValueError(f"bad candidate_label {label!r}")
        self.candidate_label = label

    def validate(self) -> list[str]:
        errs = []
        if self.human_label and self.human_label not in HUMAN_LABELS:
            errs.append(f"bad human_label {self.human_label!r}")
        if self.candidate_label and self.candidate_label not in HUMAN_LABELS:
            errs.append(f"bad candidate_label {self.candidate_label!r}")
        if self.prescreen_label and self.prescreen_label not in PRESCREEN_LABELS:
            errs.append(f"bad prescreen_label {self.prescreen_label!r}")
        if self.annotation_status not in ("PENDING", "ANNOTATED", "ADJUDICATED"):
            errs.append(f"bad annotation_status {self.annotation_status!r}")
        if self.human_label and self.annotation_status == "PENDING":
            errs.append("human_label set but annotation_status PENDING")
        return errs

    def to_dict(self) -> dict:
        return asdict(self)


_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_NEGATIONS = ("不", "未", "无", "没有", "禁止", "不得", "并非", "拒绝")
_QUALIFIERS = ("仅", "只", "除", "如果", "若", "当", "前", "后", "至", "起", "止")


def _cjk_bigrams(text: str) -> set[str]:
    chars = [c for c in text if "一" <= c <= "鿿"]
    return {"".join(chars[i:i + 2]) for i in range(len(chars) - 1)}


def _tokens(text: str) -> set[str]:
    return _cjk_bigrams(text) | {t.lower() for t in _LATIN_RE.findall(text)}


_CITATION_RE = re.compile(r"\[证据\s*\d+\]")


def strip_citation_markers(text: str) -> str:
    """Remove [证据N] markers so citation numbers are not read as fact
    numbers by the prescreen (baseline extraction must call this)."""
    return _CITATION_RE.sub("", text or "")


def prescreen_pair(fact_text: str, evidence_text: str) -> tuple[str, dict]:
    """Literal prescreen of one fact-evidence pair. NOT an entailment judge.

    Signals: number coverage, token overlap, negation/qualifier mismatch.
    A SUPPORT_CANDIDATE only means 'worth human confirmation first'.
    """
    fact_nums = set(_NUMBER_RE.findall(fact_text))
    ev_nums = set(_NUMBER_RE.findall(evidence_text))
    missing_nums = sorted(fact_nums - ev_nums)
    ft, et = _tokens(fact_text), _tokens(evidence_text)
    overlap = len(ft & et) / len(ft) if ft else 0.0
    fact_neg = any(n in fact_text for n in _NEGATIONS)
    ev_neg = any(n in evidence_text for n in _NEGATIONS)
    signals = {
        "fact_numbers": sorted(fact_nums),
        "missing_numbers": missing_nums,
        "token_overlap": round(overlap, 4),
        "negation_mismatch": fact_neg != ev_neg,
        "qualifier_in_fact": any(q in fact_text for q in _QUALIFIERS),
    }
    if missing_nums or overlap < 0.25:
        label = "UNSUPPORTED_CANDIDATE"
    elif overlap >= 0.6 and not signals["negation_mismatch"]:
        label = "SUPPORT_CANDIDATE"
    else:
        label = "PARTIAL_CANDIDATE"
    return label, signals


def stratum_of(assessment: Assessment) -> str:
    """Sampling stratum; never sample only prescreen hits.

    Composite: prescreen label plus every risk flag present, so no
    dimension (number mismatch / negation-qualifier / cross-document)
    hides another in the sampling frame (design section 3)."""
    s = assessment.prescreen_signals or {}
    parts = [(assessment.prescreen_label or "unprescreened").lower()]
    if s.get("missing_numbers"):
        parts.append("number_mismatch")
    if s.get("negation_mismatch") or s.get("qualifier_in_fact"):
        parts.append("negation_or_qualifier")
    if assessment.cross_document:
        parts.append("cross_document")
    return "+".join(parts)


def stratified_sample(items: list[Assessment], total: int, seed: str = "m5-0") -> list[Assessment]:
    """Deterministic stratified sample: round-robin across strata so every
    stratum is represented before any stratum gets a second item."""
    by_stratum: dict[str, list[Assessment]] = defaultdict(list)
    for it in items:
        it.stratum = it.stratum or stratum_of(it)
        by_stratum[it.stratum].append(it)
    for lst in by_stratum.values():
        lst.sort(key=lambda a: hashlib.sha256(
            f"{seed}|{a.fact_id}|{a.evidence_id}".encode()).hexdigest())
    picked: list[Assessment] = []
    strata = sorted(by_stratum)
    while len(picked) < min(total, len(items)):
        progressed = False
        for st in strata:
            if by_stratum[st] and len(picked) < total:
                picked.append(by_stratum[st].pop(0))
                progressed = True
        if not progressed:
            break
    return picked


def boss_spotcheck_size(frame_size: int) -> int:
    """Minimum boss spot-check: >=10 items and >=10% of frame (capped)."""
    if frame_size <= 0:
        return 0
    return min(frame_size, max(BOSS_SPOTCHECK_MIN_ITEMS,
                               math.ceil(frame_size * BOSS_SPOTCHECK_MIN_FRACTION)))


def _ratio(num: int, den: int) -> dict:
    return {"num": num, "den": den, "rate": round(num / den, 4) if den else None}


def calibration_report(items: list[Assessment]) -> dict:
    """Prescreen quality vs human labels. Three rates kept separate:
    prescreen precision, prescreen recall, human-confirmed support rate."""
    labelled = [a for a in items if a.human_label in HUMAN_LABELS]
    prescreen_pos = [a for a in labelled if a.prescreen_label == "SUPPORT_CANDIDATE"]
    human_pos = [a for a in labelled if a.human_label == "ENTAILS"]
    tp = [a for a in prescreen_pos if a.human_label == "ENTAILS"]
    per_stratum = {}
    for st in sorted({a.stratum or stratum_of(a) for a in labelled}):
        sub = [a for a in labelled if (a.stratum or stratum_of(a)) == st]
        sub_pos = [a for a in sub if a.prescreen_label == "SUPPORT_CANDIDATE"]
        sub_human = [a for a in sub if a.human_label == "ENTAILS"]
        sub_tp = [a for a in sub_pos if a.human_label == "ENTAILS"]
        per_stratum[st] = {
            "n": len(sub),
            "human_label_dist": dict(Counter(a.human_label for a in sub)),
            "prescreen_precision": _ratio(len(sub_tp), len(sub_pos)),
            "prescreen_recall": _ratio(len(sub_tp), len(sub_human)),
        }
    precision = _ratio(len(tp), len(prescreen_pos))
    recall = _ratio(len(tp), len(human_pos))
    return {
        "labelled": len(labelled),
        "prescreen_precision": precision,
        "prescreen_recall": recall,
        "human_support_rate": _ratio(len(human_pos), len(labelled)),
        "human_label_dist": dict(Counter(a.human_label for a in labelled)),
        "per_stratum": per_stratum,
        "gates_provisional": {
            "prescreen_precision_min": GATE_PRESCREEN_PRECISION_MIN,
            "prescreen_precision_pass": (precision["rate"] is not None
                                         and precision["rate"] >= GATE_PRESCREEN_PRECISION_MIN),
            "prescreen_recall_min": GATE_PRESCREEN_RECALL_MIN,
            "prescreen_recall_pass": (recall["rate"] is not None
                                      and recall["rate"] >= GATE_PRESCREEN_RECALL_MIN),
        },
    }


def agreement_report(pairs: list[tuple[str, str]]) -> dict:
    """Double-annotation agreement: overall, per-label, Cohen's kappa."""
    pairs = [(a, b) for a, b in pairs if a in HUMAN_LABELS and b in HUMAN_LABELS]
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": _ratio(0, 0), "kappa": None, "per_label": {}}
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in HUMAN_LABELS)
    kappa = round((po - pe) / (1 - pe), 4) if pe < 1 else None
    per_label = {}
    for l in HUMAN_LABELS:
        denom = sum(1 for a, b in pairs if a == l or b == l)
        per_label[l] = _ratio(sum(1 for a, b in pairs if a == b == l), denom)
    return {"n": n, "agreement": _ratio(agree, n), "kappa": kappa,
            "per_label": per_label,
            "gate_provisional": {"agreement_min": GATE_ANNOTATION_AGREEMENT_MIN,
                                 "pass": po >= GATE_ANNOTATION_AGREEMENT_MIN}}


# ---------------------------------------------------------------------------
# M5-1: fact grading parse + citation authenticity validation (design sec.5)
#
# Two layers, never conflated:
#   1. authenticity (this code, programmatic, target 100% checked): every
#      quote is a verbatim substring of the cited evidence text, located by
#      char offsets + block_id + document version + source hash.
#   2. support (M5-0 human-calibrated assessment): substring pass does NOT
#      mean the fact is supported/trustworthy.
# A non-compliant fact is marked INVALID with reasons; it is never silently
# downgraded to INFERENCE/UNCONFIRMED to bypass the evidence gate, and the
# invalid list is returned for Trace persistence (never silently dropped).
# ---------------------------------------------------------------------------

FACT_BLOCK_HEADER = "事实分级清单"
# Provisional observation line only (design sec.12.2): report DIRECT+DERIVED
# share against it, labelled provisional; NOT a locked gate. Finalised
# after the first distribution round.
PROVISIONAL_DIRECT_DERIVED_SHARE_OBSERVATION = 0.50

# Real-model format drift (81-question run): most fact lines omit the
# "- " bullet. Accept optional bullet/number/bold; validation unchanged.
_FACT_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\d+[.)、]\s*)?\*{0,2}"
    r"\[(DIRECT|DERIVED|INFERENCE|UNCONFIRMED)\]\*{0,2}\s*(.*)$")
_QUOTE_RE = re.compile(r"引文\s*[:：]\s*「([^」]*)」|「([^」]{2,})」")
_DERIVATION_RE = re.compile(r"推导\s*[:：]\s*([^「\n]+?)(?=\s*引文\s*[:：]|$)")
_BASIS_RE = re.compile(r"依据\s*[:：]\s*([^「\n]+?)(?=\s*引文\s*[:：]|$)")
_MISSING_RE = re.compile(r"(?:缺失证据|缺少证据|不确定性)\s*[:：]\s*(.+)$")


def parse_fact_block(answer: str) -> tuple[list[dict], list[str]]:
    """Parse the trailing fact-grading block. Returns (raw_facts, errors).

    Raw fact: {fact_type, fact_text, citation_numbers, quotes, derivation,
    inference_basis, uncertainty, raw_line}. Lines inside the block that do
    not parse are returned as errors, never silently ignored. No block at
    all -> ([], ["missing_fact_block"]) so the absence is recorded.
    """
    text = answer or ""
    idx = text.rfind(FACT_BLOCK_HEADER)
    if idx < 0:
        return [], ["missing_fact_block"]
    facts: list[dict] = []
    errors: list[str] = []
    for line in text[idx:].splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        m = _FACT_LINE_RE.match(line)
        if not m:
            # A non-empty, non-fact line inside the block: only tolerate a
            # closing remark without grading markers; anything that looks
            # like a graded item but failed to parse is an explicit error.
            if re.search(r"\[(DIRECT|DERIVED|INFERENCE|UNCONFIRMED)\]", line):
                errors.append(f"unparsable_fact_line: {stripped[:120]}")
            continue
        fact_type, rest = m.group(1), m.group(2).strip()
        quotes = [a or b for a, b in _QUOTE_RE.findall(rest)]
        derivation = ""
        dm = _DERIVATION_RE.search(rest)
        if dm:
            derivation = dm.group(1).strip().rstrip("。；;")
        basis = ""
        bm = _BASIS_RE.search(rest)
        if bm:
            basis = bm.group(1).strip().rstrip("。；;")
        uncertainty = ""
        mm = _MISSING_RE.search(rest)
        if mm:
            uncertainty = mm.group(1).strip()
        # fact_text = rest up to the first structured field marker.
        cut = len(rest)
        for marker in ("推导", "依据", "缺失证据", "缺少证据", "不确定性", "引文"):
            p = rest.find(marker)
            if p >= 0:
                cut = min(cut, p)
        fact_text = _CITATION_RE.sub("", rest[:cut]).strip().rstrip("。；;，,")
        facts.append({
            "fact_type": fact_type,
            "fact_text": fact_text,
            "citation_numbers": [int(n) for n in re.findall(r"\[证据\s*(\d+)\]", rest)],
            "quotes": [q.strip() for q in quotes if q.strip()],
            "derivation": derivation,
            "inference_basis": basis,
            "uncertainty": uncertainty,
            "raw_line": stripped,
        })
    if not facts and not errors:
        errors.append("empty_fact_block")
    return facts, errors


def validate_fact(raw: dict, evidence: list[dict]) -> dict:
    """Validate one parsed fact against evidence hits (prompt-visible text).

    evidence[i] is [证据 i+1]: {id, text, payload{...}, block_id,
    source_hash}. Returns a Fact-shaped dict with validation_status
    VALID/INVALID, validation_errors, and evidence_refs carrying
    document_id/document_version/block_id/source_hash/char offsets and
    quote_spans (start/end/text/hash) for every located quote.
    """
    errors: list[str] = []
    fact_type = raw.get("fact_type", "")
    if fact_type not in FACT_TYPES:
        errors.append(f"bad_fact_type:{fact_type}")
    if not (raw.get("fact_text") or "").strip():
        errors.append("empty_fact_text")
    if fact_type == "DERIVED" and not (raw.get("derivation") or "").strip():
        errors.append("derived_missing_derivation")
    if fact_type == "INFERENCE" and not (raw.get("inference_basis") or "").strip():
        errors.append("inference_missing_basis")
    if fact_type == "UNCONFIRMED" and not (raw.get("uncertainty") or "").strip():
        errors.append("unconfirmed_missing_missing_evidence")

    cites = raw.get("citation_numbers") or []
    quotes = raw.get("quotes") or []
    if fact_type in ("DIRECT", "DERIVED", "INFERENCE"):
        if not cites:
            errors.append("missing_citation")
        if not quotes:
            errors.append("missing_quote")

    refs: list[dict] = []
    quote_checks: list[dict] = []
    cited_hits: list[tuple[int, dict]] = []
    for n in cites:
        if n < 1 or n > len(evidence):
            errors.append(f"citation_out_of_range:[证据{n}]")
        else:
            cited_hits.append((n, evidence[n - 1]))

    for quote in quotes:
        located = None
        for n, hit in cited_hits:
            pos = (hit.get("text") or "").find(quote)
            if pos >= 0:
                located = (n, hit, pos)
                break
        if located is None:
            quote_checks.append({"quote": quote, "substring_ok": False})
            errors.append("quote_not_substring_of_cited_evidence")
            continue
        n, hit, pos = located
        payload = hit.get("payload") or {}
        ref_errors = []
        block_id = hit.get("block_id") or payload.get("block_id") or ""
        doc_version = (payload.get("version_id")
                       or payload.get("document_version_id") or "")
        source_hash = hit.get("source_hash") or hashlib.sha256(
            (hit.get("text") or "").encode("utf-8")).hexdigest()
        if not block_id:
            ref_errors.append("missing_block_id")
        if not doc_version:
            ref_errors.append("missing_document_version")
        errors.extend(ref_errors)
        quote_checks.append({"quote": quote, "substring_ok": True,
                             "citation_number": n,
                             "char_start": pos, "char_end": pos + len(quote)})
        refs.append({
            "evidence_id": str(hit.get("id") or ""),
            "citation_number": n,
            "document_id": str(payload.get("document_id") or ""),
            "document_version": str(doc_version),
            "block_id": str(block_id),
            "block_id_source": hit.get("block_id_source") or "",
            "source_hash": source_hash,
            # Offsets are within the evidence (block/unit) text the model
            # was shown; quote_spans pin the exact located span.
            "char_start": pos,
            "char_end": pos + len(quote),
            "quote_spans": [{
                "start": pos, "end": pos + len(quote), "text": quote,
                "hash": hashlib.sha256(quote.encode("utf-8")).hexdigest(),
            }],
        })

    return {
        "fact_type": fact_type,
        "fact_text": raw.get("fact_text", ""),
        "derivation": raw.get("derivation", ""),
        "inference_basis": raw.get("inference_basis", ""),
        "uncertainty": raw.get("uncertainty", ""),
        "citation_numbers": cites,
        "evidence_refs": refs,
        "quote_checks": quote_checks,
        "validation_status": "INVALID" if errors else "VALID",
        "validation_errors": errors,
        "raw_line": raw.get("raw_line", ""),
    }


def assess_answer_facts(answer: str, evidence: list[dict]) -> dict:
    """Full M5-1 assessment for one answer: parse + validate + distribution.

    The result is what the API returns, the frontend renders, and Trace
    persists -- one object, so the three cannot drift apart.
    """
    raw_facts, parse_errors = parse_fact_block(answer)
    facts = []
    for i, raw in enumerate(raw_facts, 1):
        fact = validate_fact(raw, evidence)
        fact["fact_id"] = f"F{i}"
        facts.append(fact)
    total_quotes = sum(len(f["quote_checks"]) for f in facts)
    ok_quotes = sum(1 for f in facts for c in f["quote_checks"]
                    if c["substring_ok"])
    return {
        "schema": "fea-m5-1-v1",
        "facts": facts,
        "parse_errors": parse_errors,
        "invalid_facts": [f["fact_id"] for f in facts
                          if f["validation_status"] == "INVALID"],
        "quote_substring_check": {
            "checked": total_quotes, "passed": ok_quotes,
            "rate": round(ok_quotes / total_quotes, 4) if total_quotes else None,
        },
        "distribution": fact_distribution(facts),
    }


def fact_distribution(facts: list[dict]) -> dict:
    """Grading distribution with the provisional observation line (sec.12.2).

    UNCONFIRMED must not be filled by INFERENCE: both counts are reported
    separately so substitution is visible, not hidden in a merged bucket.
    """
    counts = Counter(f.get("fact_type", "") for f in facts)
    total = len(facts)
    valid = sum(1 for f in facts if f.get("validation_status") == "VALID")
    dd = counts.get("DIRECT", 0) + counts.get("DERIVED", 0)
    share = round(dd / total, 4) if total else None
    return {
        "total": total,
        "by_type": {t: counts.get(t, 0) for t in FACT_TYPES},
        "valid": valid,
        "invalid": total - valid,
        "direct_derived_share": share,
        "observation_line_provisional": {
            "direct_derived_share_min": PROVISIONAL_DIRECT_DERIVED_SHARE_OBSERVATION,
            "status": "provisional_not_a_gate",
            "meets_observation": (share is not None and share >=
                                  PROVISIONAL_DIRECT_DERIVED_SHARE_OBSERVATION),
        },
    }
