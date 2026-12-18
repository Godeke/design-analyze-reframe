"""Pass 2 integration tests: M4 Generalized Linear & Esoteric Models (GLM matrix, Tweedie, Ordinal, MNLogit, ZIP/ZINB, GEE)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from dar.main import app

client = TestClient(app)


def _load_sample(sample_id: str) -> str:
    resp = client.post(f"/api/analyze/datasets/sample/{sample_id}")
    assert resp.status_code == 200
    return resp.json()["dataset_id"]


def test_glm_full_family_link_matrix():
    ds_id = _load_sample("clinical_trial")

    # Binomial: logit (with OR), probit, cloglog
    for link in ("logit", "probit", "cloglog"):
        r = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": ds_id,
                "analysis_type": "glm",
                "outcome": "remission",
                "predictors": ["treatment", "baseline_score", "age"],
                "glm_family": "binomial",
                "glm_link": link,
            },
        )
        assert r.status_code == 200, f"Binomial {link} failed: {r.text}"
        if link == "logit":
            assert "OR" in r.json()["result"]["tables"][0]["columns"]

    # Poisson & Negative Binomial on counts
    for fam in ("poisson", "negative_binomial"):
        r = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": ds_id,
                "analysis_type": "glm",
                "outcome": "adverse_events",
                "predictors": ["treatment", "age"],
                "glm_family": fam,
                "glm_link": "log",
            },
        )
        assert r.status_code == 200, f"{fam} failed: {r.text}"
        assert "IRR" in r.json()["result"]["tables"][0]["columns"]

    # Gamma & Inverse Gaussian on strictly positive outcomes
    for fam in ("gamma", "inverse_gaussian"):
        r = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": ds_id,
                "analysis_type": "glm",
                "outcome": "post_score",
                "predictors": ["treatment", "baseline_score"],
                "glm_family": fam,
                "glm_link": "log",
            },
        )
        assert r.status_code == 200, f"{fam} failed: {r.text}"

    # Tweedie compound Poisson-Gamma on zero-mass + skewed healthcare_cost
    r_tw = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": ds_id,
            "analysis_type": "glm",
            "outcome": "healthcare_cost",
            "predictors": ["treatment", "age"],
            "glm_family": "tweedie",
            "glm_link": "log",
            "tweedie_var_power": 1.5,
        },
    )
    assert r_tw.status_code == 200, r_tw.text
    assert "Tweedie" in r_tw.json()["result"]["analysis_label"]
    assert any("Zero Mass" in a["name"] for a in r_tw.json()["result"]["assumptions"])


def test_ordinal_and_multinomial_models():
    ds_id = _load_sample("clinical_trial")

    for link in ("logit", "probit"):
        r_ord = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": ds_id,
                "analysis_type": "ordinal_reg",
                "outcome": "improvement_ordinal",
                "predictors": ["treatment", "baseline_score"],
                "ordinal_link": link,
            },
        )
        assert r_ord.status_code == 200, r_ord.text
        assert len(r_ord.json()["result"]["tables"]) == 2  # Slopes + Cutpoints

    r_mn = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": ds_id,
            "analysis_type": "multinomial_logit",
            "outcome": "treatment",
            "predictors": ["post_score", "biomarker_b"],
        },
    )
    assert r_mn.status_code == 200, r_mn.text
    assert "RRR" in r_mn.json()["tables"]["markdown"]


def test_zero_inflated_zip_and_zinb():
    ds_id = _load_sample("clinical_trial")
    for dist in ("poisson", "negative_binomial"):
        r = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": ds_id,
                "analysis_type": "zero_inflated",
                "outcome": "adverse_events",
                "predictors": ["treatment", "age"],
                "zero_inflated_dist": dist,
            },
        )
        assert r.status_code == 200, f"ZI {dist} failed: {r.text}"
        body = r.json()
        assert len(body["result"]["tables"]) == 2  # Count + Zero-Inflation components
        assert "IRR" in body["tables"]["markdown"]


def test_gee_panel_models_and_exports():
    ds_id = _load_sample("longitudinal_growth")
    for cov in ("exchangeable", "ar1", "independence"):
        payload = {
            "dataset_id": ds_id,
            "analysis_type": "gee",
            "outcome": "binary_success",
            "cluster_var": "subject_id",
            "predictors": ["time", "group", "covariate"],
            "glm_family": "binomial",
            "gee_cov_struct": cov,
        }
        r = client.post("/api/analyze/run", json=payload)
        assert r.status_code == 200, f"GEE {cov} failed: {r.text}"
        assert "Robust SE" in r.json()["tables"]["markdown"]

    # Verify Review publication SVG export works on GEE
    svg = client.post("/api/review/analysis-plot?format=svg", json=payload)
    assert svg.status_code == 200
    assert "<svg" in svg.text
