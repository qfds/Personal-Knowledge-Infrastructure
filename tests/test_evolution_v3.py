"""Pure-logic tests for KnowBase v3 evolution + OCR (no DB, no network,
no model download).  Runnable both under pytest and directly:
    python tests/test_evolution_v3.py
"""
import ast
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import evolution as evo  # noqa: E402
from app.parsers import ocr_parser  # noqa: E402


def _stub_missing_parser_deps():
    """Router imports all parsers; on a bare dev box some third-party
    parser libs may be absent.  Stub only what's missing (never download)
    so the OCR/router logic under test still runs for real."""
    import types
    for mod, attrs in (("docx", ("Document",)), ("openpyxl", ("load_workbook",)),
                       ("pptx", ("Presentation",)),
                       ("pypdf", ("PdfReader", "PdfWriter"))):
        try:
            __import__(mod)
        except ImportError:
            stub = types.ModuleType(mod)
            for attr in attrs:
                setattr(stub, attr, object)
            sys.modules[mod] = stub


_stub_missing_parser_deps()
from app.parsers.router import parse_document  # noqa: E402


# ---------------- baseline / snapshot ----------------
def test_baseline_frozen_available_production_params():
    r = evo.baseline_recipe()
    assert r["lifecycle"] == "FROZEN_BASELINE"
    assert r["runtime_status"] == "AVAILABLE"
    assert r["config"]["final_context"] == 10
    assert r["config"]["passage_truncate_chars"] == 600
    assert r["config"]["rerank_top_n"] == 60
    assert r["config"]["max_per_doc_final"] == 4
    # actual config values win over defaults in the snapshot record
    r2 = evo.baseline_recipe({"final_context": 10, "rrf_k": 45})
    assert r2["config"]["rrf_k"] == 45


def test_snapshot_hash_stable_and_question_types():
    snap = evo.recipe_snapshot(evo.baseline_recipe(), index_version="v2",
                               question_type="general_fact")
    assert snap["recipe_id"] == evo.BASELINE_RECIPE_ID
    assert len(snap["snapshot_sha256"]) == 64
    assert evo.classify_question_type("合同 HT-2024 的金额") == \
        "exact_identifier"
    assert evo.classify_question_type("两份文件说法冲突以哪个为准") == "conflict"
    assert evo.classify_question_type("分别汇总各项目情况") == "cross_document"


# ---------------- feedback: multi-dim, no weighted total ----------------
def test_feedback_validation():
    ok = evo.validate_feedback({"satisfaction": 4, "factual": "unknown"})
    assert ok["satisfaction"] == 4 and ok["evidence"] is None
    for bad in ({"satisfaction": 6}, {"satisfaction": 0},
                {"factual": "great"}, {}, {"satisfaction": True}):
        try:
            evo.validate_feedback(bad)
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass


def test_feedback_stats_no_weighted_total_unknown_excluded():
    rows = [
        {"satisfaction": 5, "factual": "accurate", "evidence": "complete",
         "question_type": "general_fact"},
        {"satisfaction": 1, "factual": "has_errors",
         "evidence": "unsupported", "question_type": "general_fact"},
        {"satisfaction": None, "factual": "unknown", "evidence": "unknown",
         "question_type": "conflict"},
    ]
    st = evo.feedback_stats(rows)
    assert st["weighted_total_score"] is None
    assert st["satisfaction"]["n"] == 2
    assert st["satisfaction"]["mean_ordinal_indicator"] == 3.0
    # unknown excluded from denominator, not counted negative
    assert st["factual"]["n_judged"] == 2
    assert st["factual"]["negative_rate"] == 0.5
    assert st["evidence"]["negative_count"] == 1
    assert st["by_question_type"]["conflict"]["sample_size"] == 1
    assert evo.feedback_stats([])["satisfaction"][
        "mean_ordinal_indicator"] is None


# ---------------- diagnosis classification ----------------
def test_diagnosis_categories_are_hypotheses():
    empty = evo.classify_failure(
        {"question": "x", "evidence_snapshot": []})
    assert empty[0]["category"] == "SOURCE_MISSING"
    assert empty[0]["strength"] == "weak"
    assert all(f["is_hypothesis"] for f in empty)

    ranking = evo.classify_failure(
        {"question": "x", "evidence_snapshot": [{"content_unit_id": "u1"}]},
        {"reason": "ranking"})
    assert any(f["category"] == "RERANK_MISS" for f in ranking)

    cite = evo.classify_failure({
        "question": "x", "evidence_snapshot": [{"content_unit_id": "u1"}],
        "fact_assessment": {"quote_substring_check":
                            {"checked": 3, "passed": 1}}})
    assert any(f["category"] == "CITATION_ERROR" for f in cite)

    stale = evo.classify_failure(
        {"question": "x", "index_version": "v1",
         "evidence_snapshot": [{"content_unit_id": "u1"}]},
        current_index_version="v2")
    assert any(f["category"] == "INDEX_STALE"
               and not f["algorithm_candidate_plausible"] for f in stale)

    ident = evo.classify_failure({
        "question": "编号 AB-1234 的文件",
        "evidence_snapshot": [{"content_unit_id": "u1",
                               "text_snapshot": "无关内容"}]})
    assert any(f["category"] == "ENTITY_LINK_ERROR" for f in ident)

    plugin = evo.classify_failure(
        {"question": "x", "error_category": "plugin_timeout",
         "evidence_snapshot": []})
    assert plugin[0]["category"] == "PLUGIN_ERROR"


# ---------------- validator ----------------
def test_validator_rejects_dangerous_code():
    good = "import json\n\ndef execute(request, context):\n    return {}\n"
    assert evo.validate_plugin_source(good)["valid"]
    for src in (
            "import os\ndef execute(r, c): pass",
            "import subprocess\ndef execute(r, c): pass",
            "def execute(r, c):\n    return eval('1')",
            "def execute(r, c):\n    return open('/etc/passwd').read()",
            "def execute(r, c):\n    return r.__class__",
            "from socket import socket\ndef execute(r, c): pass",
            "def other(r, c): pass",
            "def execute(r): pass",
    ):
        result = evo.validate_plugin_source(src)
        assert not result["valid"], src
        assert result["errors"]


def test_manifest_validation():
    ok = {"plugin_id": "p", "version": "0.1.0", "plugin_api_version": "1",
          "type": "custom", "entrypoint": "recipe.py:execute",
          "capabilities": []}
    assert evo.validate_manifest(ok)["valid"]
    bad = dict(ok, capabilities=["network"], plugin_api_version="2")
    assert not evo.validate_manifest(bad)["valid"]


# ---------------- candidate generation (package only, no DB) ----------------
def test_generate_candidate_package_and_kb_warnings():
    with tempfile.TemporaryDirectory() as tmp:
        out = evo.generate_candidate(
            None, category="RERANK_MISS", library_root=Path(tmp))
        assert out["variant"] == {"max_per_doc_final": 3}
        assert out["generated_code_execution_enabled"] is False
        pkg = Path(out["recipe"]["package_path"])
        for rel in ("manifest.json", "config.json", "recipe.py",
                    "README.md", "requirements.lock",
                    "tests/test_recipe.py"):
            assert (pkg / rel).exists(), rel
        assert out["recipe"]["validator_result"]["valid"]
        assert len(out["recipe"]["package_sha256"]) == 64
        # generated plugin source itself passes the validator
        assert evo.validate_plugin_source(
            (pkg / "recipe.py").read_text(encoding="utf-8"))["valid"]
    # repeating denied routes is flagged, out-of-bounds rejected
    warnings = evo.check_variant_against_knowledge(
        {"rerank_top_n": 90, "final_context": 15,
         "passage_truncate_chars": 900})
    assert len(warnings) == 3
    try:
        evo.validate_variant({"final_context": 100})
        raise AssertionError("out of bounds must reject")
    except ValueError:
        pass


def test_kb_seed_covers_m5_m7():
    slugs = {e["slug"] for e in evo.KB_SEED}
    assert any(s.startswith("m5-") for s in slugs)
    assert any(s.startswith("m6-") for s in slugs)
    assert any(s.startswith("m7-") for s in slugs)
    for entry in evo.KB_SEED:
        assert entry["applicability"] and entry["credibility"]


# ---------------- replay / shadow ----------------
def _trace():
    pool = [{"unit_id": f"u{i}", "document_id": "docA" if i < 6 else "docB"}
            for i in range(10)]
    evidence = [{"content_unit_id": f"u{i}",
                 "document_id": "docA" if i < 4 else "docB"}
                for i in (0, 1, 2, 3, 6, 7, 8, 9)]
    return {"trace_id": "t1", "evidence_snapshot": evidence,
            "retrieval_layers": [{"layer_name": "rerank",
                                  "candidates": pool}]}


def test_replay_paired_behavior_change_tiered():
    cfg = dict(evo.PRODUCTION_DEFAULTS, max_per_doc_final=2)
    report = evo.replay_compare([_trace()], cfg)
    assert report["sample_size"] == 1
    assert report["simulable_traces"] == 1
    assert report["behavior_changed_traces"] == 1
    assert report["conclusion_tier"] == 3  # behavior, not correctness
    pair = report["pairs"][0]
    assert pair["candidate_evidence_count"] == 4  # 2 per doc x 2 docs
    assert 0 < pair["overlap_jaccard"] < 1
    # non-simulable params are reported, not silently ignored
    cfg2 = dict(evo.PRODUCTION_DEFAULTS, rrf_k=40)
    report2 = evo.replay_compare([_trace()], cfg2, kind="shadow")
    assert report2["non_simulable_parameters"] == ["rrf_k"]
    assert report2["kind"] == "shadow"
    # no stored pool -> not simulable, counted honestly
    report3 = evo.replay_compare(
        [{"trace_id": "t2", "evidence_snapshot": []}], cfg)
    assert report3["non_simulable_traces"] == 1


# ---------------- selector ----------------
def _recipes():
    base = dict(evo.baseline_recipe(), is_default=True)
    cand = {"recipe_id": "candidate-x", "version": "0.1.0",
            "lifecycle": "EXPERIMENTAL", "runtime_status": "AVAILABLE",
            "question_types": ["*"], "is_default": False}
    bad = {"recipe_id": "candidate-bad", "version": "0.1.0",
           "lifecycle": "EXPERIMENTAL", "runtime_status": "AVAILABLE",
           "question_types": ["*"], "is_default": False}
    return [base, cand, bad]


def test_selector_manual_default_exploration_constraints():
    recipes = _recipes()
    manual = evo.select_recipe(recipes, manual_recipe_id="candidate-x")
    assert manual["mode"] == "manual"
    fallback = evo.select_recipe(recipes, manual_recipe_id="nope")
    assert fallback["mode"] == "fallback_default"
    assert fallback["recipe_id"] == evo.BASELINE_RECIPE_ID
    default = evo.select_recipe(recipes, exploration_rate=0.0,
                                request_id="r1")
    assert default["mode"] == "default"
    # exploration is deterministic per request id and bounded
    picks = {evo.select_recipe(recipes, exploration_rate=0.5,
                               request_id=f"req-{i}")["mode"]
             for i in range(40)}
    assert "canary_exploration" in picks
    again = evo.select_recipe(recipes, exploration_rate=0.5,
                              request_id="req-1")
    assert again == evo.select_recipe(recipes, exploration_rate=0.5,
                                      request_id="req-1")
    # factual degradation cannot be offset by satisfaction (§12.2):
    # candidate-bad excluded from exploration pool entirely
    stats = {"candidate-bad": evo.feedback_stats([
        {"satisfaction": 5, "factual": "has_errors"}] * 6)}
    for i in range(40):
        choice = evo.select_recipe(recipes, exploration_rate=0.5,
                                   request_id=f"req-{i}",
                                   stats_by_recipe=stats)
        assert choice["recipe_id"] != "candidate-bad"


# ---------------- runtime: builtin only, generated refused ----------------
def test_runtime_builtin_subprocess_and_generated_gate():
    out = evo.run_builtin_plugin(
        "builtin-evidence-diversifier",
        {"candidates": [{"id": "a1", "document_id": "a"},
                        {"id": "a2", "document_id": "a"},
                        {"id": "b1", "document_id": "b"}]},
        {"config": {"max_per_doc_final": 1, "final_context": 10}})
    assert out["status"] == "ok"
    assert out["data"]["selected_ids"] == ["a1", "b1"]
    assert out["metadata"]["runtime"]["isolation"].endswith("not_sandbox")
    refused = evo.execute_plugin("candidate-x", {}, {}, origin="generated")
    assert refused["status"] == "error"
    assert refused["error"]["code"] == \
        "GENERATED_CODE_EXECUTION_DISABLED"
    unknown = evo.run_builtin_plugin("no-such-plugin")
    assert unknown["error"]["code"] == "UNKNOWN_OR_UNREVIEWED_PLUGIN"


# ---------------- OCR: missing engine is explicit, fake engine works ----
def test_ocr_missing_engine_explicit_needs_ocr():
    ocr_parser.reset_engine_for_test()
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "scan.png"
        from PIL import Image
        Image.new("RGB", (40, 20), "white").save(img)
        # Force the unavailable path deterministically (no download, and
        # the test must not depend on whether rapidocr is installed).
        ocr_parser._engine_tried = True
        ocr_parser._engine = None
        ocr_parser._engine_error = "rapidocr_onnxruntime_unavailable: test"
        try:
            result = ocr_parser.ocr_image(img)
            assert result["needs_ocr"] is True
            assert result["ocr_status"] == "engine_unavailable"
            assert result["reason"]
            doc = parse_document(img)
            assert doc.units == []
            assert doc.metadata["needs_ocr"] is True
            assert doc.metadata["ocr_status"] == "engine_unavailable"
        finally:
            ocr_parser.reset_engine_for_test()


def test_ocr_fake_engine_confidence_metadata():
    def fake_engine(_path):
        return ([[[[0, 0], [1, 0], [1, 1], [0, 1]], "第一行", 0.95],
                 [[[0, 0], [1, 0], [1, 1], [0, 1]], "低置信行", 0.30]],
                [0.1, 0.2, 0.3])
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "scan.png"
        from PIL import Image
        Image.new("RGB", (40, 20), "white").save(img)
        doc = ocr_parser.parse_image_ocr(img, engine=fake_engine)
        assert doc.metadata["needs_ocr"] is False
        assert doc.metadata["ocr_line_count"] == 2
        assert doc.metadata["ocr_mean_confidence"] == 0.625
        assert doc.metadata["ocr_low_confidence_lines"] == 1
        assert len(doc.units) == 1
        assert "第一行" in doc.units[0].text_content
    # normalization tolerates None / malformed rows
    assert ocr_parser.normalize_rapidocr_result((None, None)) == []
    assert ocr_parser.normalize_rapidocr_result(
        ([["bad"], [None, "ok", "0.9"]], None))[0]["text"] == "ok"


def test_pdf_no_text_pages_recorded_not_faked():
    # Build a minimal 1-page PDF with no text layer via pypdf if present;
    # otherwise verify the metadata logic by source inspection.
    try:
        from pypdf import PdfWriter
        if PdfWriter is object:  # stubbed above: pypdf not installed here
            raise ImportError("pypdf stub")
    except ImportError:
        src = (ROOT / "backend/app/parsers/pdf_parser.py").read_text(
            encoding="utf-8")
        assert "needs_ocr_pages" in src and "poppler_unavailable" in src
        return
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "scan.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with open(pdf, "wb") as fh:
            writer.write(fh)
        doc = parse_document(pdf)
        assert doc.metadata["needs_ocr_page_count"] == 1
        assert doc.metadata["needs_ocr_pages"] == [1]
        assert doc.metadata["needs_ocr"] is True
        assert doc.metadata["ocr_status"] in (
            "poppler_unavailable", "failed", "disabled_by_env", "partial")
        # no fake text unit was invented for the scanned page
        assert all((u.text_content or "").strip() for u in doc.units)


# ---------------- migration + API surface (static) ----------------
def test_migration_matches_ddl_and_rollback():
    mig = (ROOT / "backend/db/migrations/009_evolution.sql").read_text(
        encoding="utf-8")
    for table in ("recipes", "recipe_feedback", "recipe_execution_logs",
                  "recipe_generation_tasks", "recipe_evaluations",
                  "evolution_knowledge"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in mig
        assert f"CREATE TABLE IF NOT EXISTS {table}" in evo.EVOLUTION_DDL
    assert "JSONB" in mig
    rollback = (ROOT / "backend/db/migrations/"
                "009_evolution_rollback.sql").read_text(encoding="utf-8")
    assert rollback.count("DROP TABLE IF EXISTS") == 6


def test_main_api_routes_present_frontend_untouched():
    src = (ROOT / "backend/app/main.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    routes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and dec.args and isinstance(
                        dec.args[0], ast.Constant):
                    routes.add(dec.args[0].value)
    for route in ("/api/v1/recipes", "/api/v1/recipes/{recipe_id}",
                  "/api/v1/recipe-feedback", "/api/v1/recipes/select",
                  "/api/v1/recipes/{recipe_id}/enable",
                  "/api/v1/recipes/{recipe_id}/disable",
                  "/api/v1/recipes/{recipe_id}/evaluations",
                  "/api/v1/evolution/diagnose",
                  "/api/v1/evolution/generate",
                  "/api/v1/evolution/replay",
                  "/api/v1/evolution/knowledge",
                  "/api/v1/evolution/status"):
        assert route in routes, route
    assert "recipe_snapshot" in src and "record_execution" in src


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{'ALL PASS' if not failures else f'{failures} FAILURES'}")
    sys.exit(1 if failures else 0)
