"""Tests covering Priorities 1-4: bugfixes, Analyze completeness, Review bundles/.docx/styles, and hosted hardening."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dar.engine.analyze.datasets import DatasetStore, StoredDataset
from dar.main import app

client = TestClient(app)


def _load_sample(sample_id: str, headers: dict[str, str] | None = None) -> str:
    resp = client.post(f"/api/analyze/datasets/sample/{sample_id}", headers=headers or {})
    assert resp.status_code == 200
    return resp.json()["dataset_id"]


def test_legacy_xls_rejected_cleanly():
    resp = client.post(
        "/api/analyze/datasets/upload",
        files={"file": ("legacy.xls", b"dummy binary xls bytes", "application/vnd.ms-excel")},
    )
    assert resp.status_code == 422
    assert ".xlsx" in resp.json()["detail"]


def test_dataset_delete_and_session_isolation():
    h1 = {"X-DAR-Session": "sess-alpha-1"}
    h2 = {"X-DAR-Session": "sess-beta-2"}

    csv_a = b"x,y\n1,2\n3,4\n5,6\n"
    r_up = client.post("/api/analyze/datasets/upload", files={"file": ("a.csv", csv_a, "text/csv")}, headers=h1)
    assert r_up.status_code == 200
    ds_id = r_up.json()["dataset_id"]

    # Session 1 can read it, session 2 cannot
    assert client.get(f"/api/analyze/datasets/{ds_id}", headers=h1).status_code == 200
    assert client.get(f"/api/analyze/datasets/{ds_id}", headers=h2).status_code == 404

    # Delete removes it from session 1
    r_del = client.delete(f"/api/analyze/datasets/{ds_id}", headers=h1)
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"
    assert client.get(f"/api/analyze/datasets/{ds_id}", headers=h1).status_code == 404


def test_upload_size_limit_returns_413(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DAR_MAX_UPLOAD_MB", "0.001")  # ~1 KB limit
    big_csv = ("a,b\n" + "1,2\n" * 500).encode("utf-8")
    resp = client.post(
        "/api/analyze/datasets/upload",
        files={"file": ("too_big.csv", big_csv, "text/csv")},
        headers={"X-DAR-Session": "sess-limit"},
    )
    assert resp.status_code == 413


def test_dataset_store_lru_eviction():
    store = DatasetStore(max_datasets_per_session=2, max_sessions=2)
    df = pd.DataFrame({"a": [1, 2, 3]})
    store.put(StoredDataset("d1", "d1.csv", "csv", df), session_id="s1")
    store.put(StoredDataset("d2", "d2.csv", "csv", df), session_id="s1")
    store.put(StoredDataset("d3", "d3.csv", "csv", df), session_id="s1")
    ids = [s["dataset_id"] for s in store.list_summaries(session_id="s1")]
    assert ids == ["d2", "d3"]


def test_ancova_emms_and_value_labels():
    ds_id = _load_sample("clinical_trial")

    # ANCOVA with covariate must emit covariate-adjusted EMM table & EMM pairwise contrasts
    r = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": ds_id,
            "analysis_type": "anova",
            "outcome": "post_score",
            "categorical_predictors": ["treatment"],
            "covariates": ["baseline_score"],
            "posthoc": "tukey",
        },
    )
    assert r.status_code == 200, r.text
    titles = [t["title"] for t in r.json()["result"]["tables"]]
    assert any("Estimated Marginal Means (EMMs)" in t for t in titles)
    assert any("Pairwise EMM Contrasts" in t for t in titles)

    # Value labels from sample dataset (remission: 0=No Remission, 1=Remission) must appear in tables
    r_t = client.post(
        "/api/analyze/run",
        json={"dataset_id": ds_id, "analysis_type": "t_independent", "outcome": "post_score", "group_var": "remission"},
    )
    assert r_t.status_code == 200, r_t.text
    md = r_t.json()["tables"]["markdown"]
    assert "No Remission" in md and "Remission" in md


def test_rm_anova_within_and_mixed_with_design_bridge():
    ds_id = _load_sample("longitudinal_growth")

    # Pure within-subjects RM-ANOVA
    p_within = {
        "dataset_id": ds_id,
        "analysis_type": "rm_anova",
        "outcome": "outcome",
        "cluster_var": "subject_id",
        "time_var": "time",
    }
    r1 = client.post("/api/analyze/run", json=p_within)
    assert r1.status_code == 200, r1.text
    res1 = r1.json()["result"]
    assert res1["design_bridge"]["test_family"] == "anova_rm_within"
    assert res1["design_bridge"]["extra_params"]["num_measurements"] == 4
    assert any("Mauchly" in a["name"] for a in res1["assumptions"])
    assert "p (GG)" in res1["tables"][0]["columns"]

    # Mixed RM-ANOVA (group x time) + SVG plot
    p_mixed = {**p_within, "between_var": "group"}
    r2 = client.post("/api/analyze/run", json=p_mixed)
    assert r2.status_code == 200, r2.text
    res2 = r2.json()["result"]
    assert res2["design_bridge"]["extra_params"]["num_groups"] == 2
    assert any("Interaction: group × time" in row[0] for row in res2["tables"][0]["rows"])
    svg = client.post("/api/review/analysis-plot?format=svg", json=p_mixed)
    assert svg.status_code == 200 and "<svg" in svg.text


def test_correlation_matrix_and_heatmap_plus_new_model_plots():
    ds_id = _load_sample("clinical_trial")

    # 3+ variables -> Correlation matrix + heatmap
    p_mat = {
        "dataset_id": ds_id,
        "analysis_type": "correlation",
        "outcomes": ["age", "baseline_score", "post_score", "biomarker_b"],
        "corr_method": "spearman",
    }
    r_mat = client.post("/api/analyze/run", json=p_mat)
    assert r_mat.status_code == 200, r_mat.text
    assert r_mat.json()["result"]["plot_data"]["type"] == "heatmap"
    assert len(r_mat.json()["result"]["tables"]) == 2
    svg_hm = client.post("/api/review/analysis-plot?format=svg", json=p_mat)
    assert svg_hm.status_code == 200 and "<svg" in svg_hm.text

    # 2 variables via outcomes -> bivariate scatter + design bridge
    r_biv = client.post(
        "/api/analyze/run",
        json={"dataset_id": ds_id, "analysis_type": "correlation", "outcomes": ["baseline_score", "post_score"]},
    )
    assert r_biv.status_code == 200
    assert r_biv.json()["result"]["plot_data"]["type"] == "scatter"
    assert r_biv.json()["result"]["design_bridge"]["test_family"] == "correlation_pearson"

    # Models that previously lacked plots now all render SVG figures cleanly
    plot_cases = [
        {"analysis_type": "descriptives", "outcomes": ["age", "baseline_score", "post_score"]},
        {"analysis_type": "chi_square", "var1": "treatment", "var2": "remission"},
        {"analysis_type": "reliability", "items": ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"]},
        {"analysis_type": "manova", "outcomes": ["post_score", "biomarker_b"], "predictors": ["treatment"]},
        {"analysis_type": "multinomial_logit", "outcome": "treatment", "predictors": ["post_score", "biomarker_b"]},
    ]
    for cfg in plot_cases:
        payload = {"dataset_id": ds_id, **cfg}
        r = client.post("/api/analyze/run", json=payload)
        assert r.status_code == 200, f"{cfg}: {r.text}"
        assert r.json()["result"]["plot_data"] is not None, f"Missing plot_data for {cfg['analysis_type']}"
        svg = client.post("/api/review/analysis-plot?format=svg", json=payload)
        assert svg.status_code == 200 and "<svg" in svg.text, f"SVG failed for {cfg['analysis_type']}"


def test_offset_inflation_predictors_gee_time_and_force_categorical():
    clin = _load_sample("clinical_trial")
    long_id = _load_sample("longitudinal_growth")

    # Force integer-coded column (improvement_ordinal) as categorical predictor in OLS
    r_cat = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "ols",
            "outcome": "post_score",
            "predictors": ["improvement_ordinal", "age"],
            "categorical_predictors": ["improvement_ordinal"],
        },
    )
    assert r_cat.status_code == 200, r_cat.text
    terms = [row[0] for row in r_cat.json()["result"]["tables"][0]["rows"]]
    assert sum("improvement_ordinal" in t for t in terms) >= 3

    # Offset in Poisson GLM (using baseline_score scaled/positive as exposure offset)
    r_off = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "glm",
            "outcome": "adverse_events",
            "predictors": ["treatment", "age"],
            "glm_family": "poisson",
            "glm_link": "log",
            "offset_var": "scale_item1",
        },
    )
    assert r_off.status_code == 200, r_off.text
    assert "Offset: scale_item1" in r_off.json()["result"]["tables"][0]["note"]

    # Zero-inflated with explicit inflation_predictors + offset
    r_zi = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "zero_inflated",
            "outcome": "adverse_events",
            "predictors": ["treatment", "age"],
            "inflation_predictors": ["age"],
            "offset_var": "scale_item1",
        },
    )
    assert r_zi.status_code == 200, r_zi.text
    infl_terms = [row[0] for row in r_zi.json()["result"]["tables"][1]["rows"]]
    assert "age" in infl_terms

    # GEE AR(1) with explicit time_var ordering
    r_gee = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": long_id,
            "analysis_type": "gee",
            "outcome": "binary_success",
            "cluster_var": "subject_id",
            "time_var": "time",
            "predictors": ["time", "group"],
            "glm_family": "binomial",
            "gee_cov_struct": "ar1",
        },
    )
    assert r_gee.status_code == 200, r_gee.text
    assert "Ordered by = time" in r_gee.json()["result"]["tables"][0]["note"]


def test_review_customization_docx_bundle_codegen_and_html_escape():
    design_payload = {
        "test_family": "t_independent",
        "mode": "a_priori",
        "alpha": 0.05,
        "effect_size": 0.5,
        "target_power": 0.80,
    }
    # Customized power curve SVG & PNG
    svg_custom = client.post(
        "/api/review/power-curve?format=svg&title=Custom+Power+Title&palette=grayscale&width=8.0&height=4.5",
        json=design_payload,
    )
    assert svg_custom.status_code == 200
    assert "<svg" in svg_custom.text

    png_custom = client.post(
        "/api/review/power-curve?format=png&dpi=150&palette=viridis",
        json=design_payload,
    )
    assert png_custom.status_code == 200
    assert png_custom.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Design & Analyze .docx exports produce valid OOXML zip archives
    docx_design = client.post("/api/review/apa-report?format=docx", json=design_payload)
    assert docx_design.status_code == 200
    with zipfile.ZipFile(io.BytesIO(docx_design.content)) as zf:
        assert "word/document.xml" in zf.namelist()
        xml_txt = zf.read("word/document.xml").decode("utf-8")
        assert "Power Analysis Summary" in xml_txt

    # Upload dataset with XSS-like filename to verify HTML escaping in report export
    csv_bytes = b"g,y\nA,10\nA,12\nA,11\nB,15\nB,16\nB,14\n"
    up = client.post(
        "/api/analyze/datasets/upload",
        files={"file": ("study<img onerror=1>.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200
    xss_ds = up.json()["dataset_id"]
    an_payload = {"dataset_id": xss_ds, "analysis_type": "t_independent", "outcome": "y", "group_var": "g"}

    html_rep = client.post("/api/review/analysis-report?format=html", json=an_payload)
    assert html_rep.status_code == 200
    assert "<img onerror=1>" not in html_rep.text
    assert "&lt;img onerror=1&gt;" in html_rep.text

    docx_an = client.post("/api/review/analysis-report?format=docx", json=an_payload)
    assert docx_an.status_code == 200
    with zipfile.ZipFile(io.BytesIO(docx_an.content)) as zf:
        assert "word/document.xml" in zf.namelist()

    # Combined Pinned Manuscript Bundle in all 4 formats
    r_des = client.post("/api/design/power", json=design_payload).json()
    r_an = client.post("/api/analyze/run", json=an_payload).json()
    bundle_req = {
        "title": "Study 1 Manuscript",
        "subtitle": "Author Draft",
        "items": [
            {
                "source": "design",
                "title": r_des["result"]["test_label"],
                "narrative": r_des["narrative"],
                "tables_html": r_des["tables"]["html"],
                "tables_markdown": r_des["tables"]["markdown"],
                "tables_latex": r_des["tables"]["latex"],
                "raw_tables": [{"title": "Power Summary", "columns": ["Param", "Val"], "rows": [["N", "128"]]}],
            },
            {
                "source": "analyze",
                "title": r_an["result"]["analysis_label"],
                "narrative": r_an["result"]["narrative"],
                "tables_html": r_an["tables"]["html"],
                "tables_markdown": r_an["tables"]["markdown"],
                "tables_latex": r_an["tables"]["latex"],
                "raw_tables": r_an["result"]["tables"],
            },
        ],
    }
    for fmt, marker in (("html", "Study 1 Manuscript"), ("tex", "\\section{"), ("md", "# Study 1 Manuscript")):
        rb = client.post(f"/api/review/manuscript-bundle?format={fmt}", json=bundle_req)
        assert rb.status_code == 200, rb.text
        assert marker in rb.text
    rb_docx = client.post("/api/review/manuscript-bundle?format=docx", json=bundle_req)
    assert rb_docx.status_code == 200
    with zipfile.ZipFile(io.BytesIO(rb_docx.content)) as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "Study 1 Manuscript" in doc_xml
        assert "Methods —" in doc_xml and "Results —" in doc_xml

    # Reproducible Python codegen produces valid Python syntax
    c_des = client.post("/api/review/code/design", json=design_payload)
    assert c_des.status_code == 200
    compile(c_des.json()["code"], "<design_script>", "exec")

    c_an = client.post("/api/review/code/analyze", json=an_payload)
    assert c_an.status_code == 200
    compile(c_an.json()["code"], "<analyze_script>", "exec")
