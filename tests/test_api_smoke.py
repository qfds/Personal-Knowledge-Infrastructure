"""Live API smoke test against PostgreSQL + Qdrant (run inside WSL)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


def main():
    with TestClient(app) as c:
        h = c.get("/api/v1/health").json()
        print("HEALTH:", h)
        assert h["postgres"] is True
        assert h["qdrant"] is True
        assert h["worker_running"] is True

        docs = c.get("/api/v1/documents?page=1&page_size=10").json()
        print("DOCS:", docs["total"], "summary:", docs["summary"])
        assert docs["total"] >= 4

        doc_with_units = next((d for d in docs["documents"] if (d.get("unit_count") or 0) > 0), docs["documents"][0])
        doc_id = doc_with_units["id"]
        detail = c.get(f"/api/v1/documents/{doc_id}").json()
        print("DETAIL:", detail["file_name"], "units:", detail["unit_count"])

        assert detail.get("units_preview"), "expected units_preview on indexed document"
        uid = detail["units_preview"][0]["id"]
        cit = c.get(f"/api/v1/citations/{uid}").json()
        assert cit["kind"] == "unit"
        print("CITATION OK:", cit["unit"]["file_name"], "neighbors:", len(cit["neighbors"]))

        # Test sensitivity toggle & restore
        orig_sens = detail["sensitivity"]
        new_sens = "L3" if orig_sens != "L3" else "L2"
        r_upd = c.patch(f"/api/v1/documents/{doc_id}", json={"sensitivity": new_sens})
        assert r_upd.status_code == 200 and r_upd.json()["sensitivity"] == new_sens
        c.patch(f"/api/v1/documents/{doc_id}", json={"sensitivity": orig_sens})
        print("SENSITIVITY TOGGLE OK:", orig_sens, "->", new_sens, "->", orig_sens)

        scan = c.post("/api/v1/documents/scan").json()
        print("SCAN:", scan["counts"])

        models = c.get("/api/v1/models").json()
        for k, v in models["providers"].items():
            assert "api_key" not in v, f"raw api_key leaked in {k}"
        print("MODELS MASKING OK, active:", models["active"])

        jobs = c.get("/api/v1/jobs").json()
        print("JOBS COUNTS:", jobs["counts"])

        ui = c.get("/")
        assert ui.status_code == 200 and "KnowBase" in ui.text
        print("UI SERVING OK")


if __name__ == "__main__":
    main()
