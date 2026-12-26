"""API integration tests covering Design, Analyze, Review, and static frontend serving."""

from __future__ import annotations

from fastapi.testclient import TestClient

from dar.main import app

client = TestClient(app)


def test_health_and_frontend_root():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    index = client.get("/")
    assert index.status_code == 200
    assert "Design · Analyze · Review" in index.text


def test_families_endpoint():
    resp = client.get("/api/design/families")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 18
    ids = {item["id"] for item in data}
    assert "t_independent" in ids
    assert "anova_rcbd" in ids
    assert "anova_rm_within" in ids
    assert "correlation_spearman" in ids
    assert "chi_square" in ids
    assert "mann_whitney" in ids
    assert "wilcoxon_signed" in ids
    assert "logistic_regression" in ids
    assert "cluster_rct" in ids
    assert "survival_logrank" in ids
    assert "tost_equivalence" in ids


def test_power_bundle_and_review_exports():
    payload = {
        "test_family": "anova_one_way",
        "mode": "a_priori",
        "alpha": 0.05,
        "effect_size": 0.25,
        "target_power": 0.80,
        "num_groups": 3,
        "attrition_rate": 0.10,
    }
    resp = client.post("/api/design/power", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["result"]["total_n"] == 159
    assert body["result"]["recruitment_total_n"] == 177
    assert "a priori power analysis" in body["narrative"].lower()
    assert "<table" in body["tables"]["html"]
    assert "\\toprule" in body["tables"]["latex"]
    assert len(body["result"]["curves"]) >= 3
    assert len(body["result"]["sensitivity_table"]) >= 3

    # Vector SVG export
    svg_resp = client.post("/api/review/power-curve?format=svg", json=payload)
    assert svg_resp.status_code == 200
    assert svg_resp.headers["content-type"].startswith("image/svg+xml")
    assert "<svg" in svg_resp.text

    # 300-DPI PNG export
    png_resp = client.post("/api/review/power-curve?format=png&dpi=300", json=payload)
    assert png_resp.status_code == 200
    assert png_resp.headers["content-type"] == "image/png"
    assert png_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # APA reports (HTML, LaTeX, Markdown)
    for fmt, marker in (("html", "<!DOCTYPE html>"), ("tex", "\\begin{table}"), ("md", "# Power & Sample Size")):
        rep = client.post(f"/api/review/apa-report?format={fmt}", json=payload)
        assert rep.status_code == 200
        assert marker in rep.text


def test_validation_errors():
    # Pearson r >= 1 must fail cleanly with 422
    bad_r = client.post(
        "/api/design/power",
        json={"test_family": "correlation_pearson", "mode": "a_priori", "effect_size": 1.2, "target_power": 0.8},
    )
    assert bad_r.status_code == 422

    # target_power <= alpha must fail cleanly with 422
    bad_pwr = client.post(
        "/api/design/power",
        json={"test_family": "t_paired", "mode": "a_priori", "alpha": 0.05, "effect_size": 0.5, "target_power": 0.04},
    )
    assert bad_pwr.status_code == 422


def test_analyze_status_endpoint():
    resp = client.get("/api/analyze/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "active"
