"""Pass 1 integration & statistical accuracy tests: M1 Data (CSV/XLSX/SPSS/SAS/Stata), M2 Standard, M3 GLMs."""

from __future__ import annotations

import io
import os
import tempfile

import pandas as pd
import pyreadstat
import pytest
from fastapi.testclient import TestClient

from dar.main import app

client = TestClient(app)


def _load_sample(sample_id: str) -> str:
    resp = client.post(f"/api/analyze/datasets/sample/{sample_id}")
    assert resp.status_code == 200
    return resp.json()["dataset_id"]


class TestM1DataWorkspaceFormats:
    """Verify upload & metadata preservation for CSV, Excel, SPSS (.sav), Stata (.dta), and SAS (.xpt)."""

    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "grp": [1, 1, 1, 2, 2, 2],
                "score": [10.5, 12.0, 11.2, 15.1, 16.4, 14.8],
                "cov": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            }
        )

    def test_csv_and_excel_uploads(self):
        df = self._sample_df()
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        r_csv = client.post("/api/analyze/datasets/upload", files={"file": ("study.csv", csv_bytes, "text/csv")})
        assert r_csv.status_code == 200
        assert r_csv.json()["source_format"] == "csv"
        assert r_csv.json()["n_rows"] == 6

        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        r_xlsx = client.post(
            "/api/analyze/datasets/upload",
            files={"file": ("study.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert r_xlsx.status_code == 200
        assert r_xlsx.json()["source_format"] == "excel"
        assert r_xlsx.json()["n_rows"] == 6

    def test_spss_stata_sas_uploads_with_labels(self):
        df = self._sample_df()
        col_labels = {"grp": "Treatment Group", "score": "Outcome Score", "cov": "Baseline Covariate"}
        val_labels = {"grp": {1: "Control", 2: "Intervention"}}

        with tempfile.TemporaryDirectory() as tmpdir:
            # SPSS .sav
            sav_path = os.path.join(tmpdir, "study.sav")
            pyreadstat.write_sav(df, sav_path, column_labels=col_labels, variable_value_labels=val_labels)
            with open(sav_path, "rb") as f:
                r_sav = client.post("/api/analyze/datasets/upload", files={"file": ("study.sav", f.read())})
            assert r_sav.status_code == 200
            sav_vars = {v["name"]: v for v in r_sav.json()["variables"]}
            assert sav_vars["score"]["label"] == "Outcome Score"
            assert sav_vars["grp"]["value_labels"].get("1") == "Control" or sav_vars["grp"]["value_labels"].get("1.0") == "Control"

            # Stata .dta
            dta_path = os.path.join(tmpdir, "study.dta")
            pyreadstat.write_dta(df, dta_path, column_labels=col_labels, variable_value_labels=val_labels)
            with open(dta_path, "rb") as f:
                r_dta = client.post("/api/analyze/datasets/upload", files={"file": ("study.dta", f.read())})
            assert r_dta.status_code == 200
            assert r_dta.json()["source_format"] == "stata"
            dta_vars = {v["name"]: v for v in r_dta.json()["variables"]}
            assert dta_vars["score"]["label"] == "Outcome Score"

            # SAS XPORT .xpt
            xpt_path = os.path.join(tmpdir, "study.xpt")
            pyreadstat.write_xport(df, xpt_path, column_labels=col_labels)
            with open(xpt_path, "rb") as f:
                r_xpt = client.post("/api/analyze/datasets/upload", files={"file": ("study.xpt", f.read())})
            assert r_xpt.status_code == 200
            assert r_xpt.json()["source_format"] == "sas_xport"
            xpt_vars = {v["name"]: v for v in r_xpt.json()["variables"]}
            assert xpt_vars["score"]["label"] == "Outcome Score"


class TestM2StandardAnalyses:
    def test_standard_parametric_and_nonparametric_suite(self):
        ds_id = _load_sample("clinical_trial")

        cases = [
            {"analysis_type": "descriptives", "outcomes": ["baseline_score", "post_score"]},
            {"analysis_type": "descriptives", "outcomes": ["age", "baseline_score", "post_score"], "group_var": "treatment"},
            {"analysis_type": "t_independent", "outcome": "post_score", "group_var": "site", "equal_var": False},
            {"analysis_type": "t_independent", "outcome": "post_score", "group_var": "site", "equal_var": True},
            {"analysis_type": "t_paired", "var1": "post_score", "var2": "baseline_score"},
            {"analysis_type": "t_one_sample", "outcome": "post_score", "mu0": 50.0},
            {"analysis_type": "mann_whitney", "outcome": "post_score", "group_var": "site"},
            {"analysis_type": "wilcoxon", "var1": "post_score", "var2": "baseline_score"},
            {"analysis_type": "kruskal_wallis", "outcome": "post_score", "group_var": "treatment"},
            {"analysis_type": "correlation", "var1": "baseline_score", "var2": "post_score", "corr_method": "pearson"},
            {"analysis_type": "correlation", "var1": "baseline_score", "var2": "post_score", "corr_method": "spearman"},
            {"analysis_type": "correlation", "var1": "baseline_score", "var2": "post_score", "corr_method": "kendall"},
            {"analysis_type": "chi_square", "var1": "site", "var2": "remission"},
            {"analysis_type": "reliability", "items": ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"]},
        ]

        for cfg in cases:
            resp = client.post("/api/analyze/run", json={"dataset_id": ds_id, **cfg})
            assert resp.status_code == 200, f"Failed {cfg}: {resp.text}"
            body = resp.json()
            assert body["result"]["n_used"] > 0
            assert len(body["result"]["tables"]) >= 1
            assert "<table" in body["tables"]["html"]
            assert "\\toprule" in body["tables"]["latex"]
            assert len(body["result"]["narrative"]) > 20

        # Regression: multi-variable stratified descriptives must include all variables × strata + render multi-panel SVG
        strat_payload = {
            "dataset_id": ds_id,
            "analysis_type": "descriptives",
            "outcomes": ["age", "baseline_score", "post_score"],
            "group_var": "treatment",
        }
        r_strat = client.post("/api/analyze/run", json=strat_payload)
        assert r_strat.status_code == 200
        strat_rows = r_strat.json()["result"]["tables"][0]["rows"]
        assert len(strat_rows) == 9  # 3 variables × 3 treatment arms
        svg_strat = client.post("/api/review/analysis-plot?format=svg", json=strat_payload)
        assert svg_strat.status_code == 200
        assert "<svg" in svg_strat.text


class TestM3GeneralLinearModels:
    def test_ols_anova_ancova_manova_rlm_quantile_wls(self):
        ds_id = _load_sample("clinical_trial")

        # OLS with VIF + Design bridge
        r_ols = client.post(
            "/api/analyze/run",
            json={"dataset_id": ds_id, "analysis_type": "ols", "outcome": "post_score", "predictors": ["baseline_score", "treatment", "age"]},
        )
        assert r_ols.status_code == 200
        assert r_ols.json()["result"]["design_bridge"]["test_family"] == "regression_linear"

        # Factorial ANCOVA Type III + Tukey / Games-Howell / Holm
        for ph in ("tukey", "games_howell", "holm"):
            r_aov = client.post(
                "/api/analyze/run",
                json={
                    "dataset_id": ds_id,
                    "analysis_type": "anova",
                    "outcome": "post_score",
                    "categorical_predictors": ["treatment", "site"],
                    "covariates": ["baseline_score"],
                    "ss_type": 3,
                    "include_interactions": True,
                    "posthoc": ph,
                },
            )
            assert r_aov.status_code == 200
            aov_body = r_aov.json()["result"]
            assert len(aov_body["tables"]) == 5  # ANCOVA + EMMs + Pairwise EMM contrasts for BOTH treatment and site
            assert aov_body["design_bridge"]["extra_params"]["num_groups"] == 6  # 3 treatment × 2 site cells
            assert aov_body["plot_data"]["type"] == "group_means_multi"
            assert len(aov_body["plot_data"]["panels"]) == 2

        # MANOVA
        r_man = client.post(
            "/api/analyze/run",
            json={"dataset_id": ds_id, "analysis_type": "manova", "outcomes": ["post_score", "biomarker_b"], "predictors": ["treatment", "baseline_score"]},
        )
        assert r_man.status_code == 200
        assert "Pillai" in r_man.json()["tables"]["markdown"]

        # Robust RLM (Huber & Tukey) should detect injected outliers
        r_rlm = client.post(
            "/api/analyze/run",
            json={"dataset_id": ds_id, "analysis_type": "robust_lm", "outcome": "post_score", "predictors": ["baseline_score", "treatment"], "robust_norm": "tukey"},
        )
        assert r_rlm.status_code == 200
        assert "Down-Weighted" in r_rlm.json()["result"]["kpis"][1]["label"]

        # Quantile Regression
        r_qr = client.post(
            "/api/analyze/run",
            json={"dataset_id": ds_id, "analysis_type": "quantile_reg", "outcome": "post_score", "predictors": ["baseline_score", "treatment"], "quantiles": [0.25, 0.50, 0.75]},
        )
        assert r_qr.status_code == 200
        assert "τ = 0.50" in r_qr.json()["tables"]["markdown"]

        # WLS (automatic FGLS)
        r_wls = client.post(
            "/api/analyze/run",
            json={"dataset_id": ds_id, "analysis_type": "wls", "outcome": "post_score", "predictors": ["baseline_score", "treatment"]},
        )
        assert r_wls.status_code == 200

    def test_mixed_lm_random_intercept_and_slope(self):
        ds_id = _load_sample("longitudinal_growth")
        payload = {
            "dataset_id": ds_id,
            "analysis_type": "mixed_lm",
            "outcome": "outcome",
            "cluster_var": "subject_id",
            "predictors": ["time", "group", "covariate"],
            "random_slope_var": "time",
            "include_interactions": False,
        }
        resp = client.post("/api/analyze/run", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["result"]["tables"]) == 2  # Fixed + Random variance components
        assert "ICC" in body["result"]["narrative"]

        # Verify Review SVG, PNG, and APA exports on this MixedLM model
        svg = client.post("/api/review/analysis-plot?format=svg", json=payload)
        assert svg.status_code == 200
        assert "<svg" in svg.text

        png = client.post("/api/review/analysis-plot?format=png&dpi=150", json=payload)
        assert png.status_code == 200
        assert png.content[:8] == b"\x89PNG\r\n\x1a\n"

        for fmt in ("html", "tex", "md"):
            rep = client.post(f"/api/review/analysis-report?format={fmt}", json=payload)
            assert rep.status_code == 200


def test_multi_input_completeness_across_models():
    """Verify multi-predictor, multi-outcome, and multi-item models report EVERY selected variable."""
    clin = _load_sample("clinical_trial")

    # OLS, RLM, QuantReg, WLS, GLM with 3 predictors -> every predictor name must appear in Table 1
    preds = ["baseline_score", "age", "treatment"]
    for cfg in (
        {"analysis_type": "ols", "outcome": "post_score", "predictors": preds},
        {"analysis_type": "robust_lm", "outcome": "post_score", "predictors": preds},
        {"analysis_type": "quantile_reg", "outcome": "post_score", "predictors": preds, "quantiles": [0.25, 0.75]},
        {"analysis_type": "wls", "outcome": "post_score", "predictors": preds},
        {"analysis_type": "glm", "outcome": "remission", "predictors": preds, "glm_family": "binomial"},
        {"analysis_type": "ordinal_reg", "outcome": "improvement_ordinal", "predictors": preds},
    ):
        r = client.post("/api/analyze/run", json={"dataset_id": clin, **cfg})
        assert r.status_code == 200, f"Failed {cfg}: {r.text}"
        md = r.json()["tables"]["markdown"]
        for p in preds:
            assert p in md, f"Predictor '{p}' missing from {cfg['analysis_type']} output"

    # MANOVA with 3 outcomes and 2 predictors -> all 3 outcomes in Table 2, both predictors in Table 1
    r_man = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "manova",
            "outcomes": ["post_score", "biomarker_b", "age"],
            "predictors": ["treatment", "site"],
        },
    )
    assert r_man.status_code == 200
    t1_effects = {row[0] for row in r_man.json()["result"]["tables"][0]["rows"]}
    t2_outcomes = {row[0] for row in r_man.json()["result"]["tables"][1]["rows"]}
    assert {"treatment", "site"} <= t1_effects
    assert t2_outcomes == {"post_score", "biomarker_b", "age"}

    # Reliability with 5 items -> all 5 items appear in Item-Total table
    items = ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"]
    r_rel = client.post("/api/analyze/run", json={"dataset_id": clin, "analysis_type": "reliability", "items": items})
    assert r_rel.status_code == 200
    rel_items = [row[0] for row in r_rel.json()["result"]["tables"][0]["rows"]]
    assert rel_items == items

    # Multi-outcome batch means tests (t_independent, t_one_sample, mann_whitney, kruskal_wallis)
    batch_outcomes = ["age", "baseline_score", "post_score"]
    for cfg in (
        {"analysis_type": "t_independent", "outcomes": batch_outcomes, "group_var": "site"},
        {"analysis_type": "t_one_sample", "outcomes": batch_outcomes, "mu0": 50.0},
        {"analysis_type": "mann_whitney", "outcomes": batch_outcomes, "group_var": "site"},
        {"analysis_type": "kruskal_wallis", "outcomes": batch_outcomes, "group_var": "treatment"},
    ):
        rb = client.post("/api/analyze/run", json={"dataset_id": clin, **cfg})
        assert rb.status_code == 200, f"Batch failed {cfg}: {rb.text}"
        t1 = rb.json()["result"]["tables"][0]
        assert len(t1["rows"]) == 3
        assert "p (Holm)" in t1["columns"]
        assert [row[0] for row in t1["rows"]] == batch_outcomes
        if cfg["analysis_type"] == "t_independent":
            assert rb.json()["result"]["plot_data"]["type"] == "group_means_multi"
            svg = client.post("/api/review/analysis-plot?format=svg", json={"dataset_id": clin, **cfg})
            assert svg.status_code == 200
            assert "<svg" in svg.text

    # Ungrouped fallback (group_var=None) across t_independent, mann_whitney, kruskal_wallis
    for atype in ("t_independent", "mann_whitney", "kruskal_wallis"):
        ru = client.post(
            "/api/analyze/run",
            json={"dataset_id": clin, "analysis_type": atype, "outcomes": batch_outcomes, "group_var": None},
        )
        assert ru.status_code == 200, f"Ungrouped fallback failed for {atype}: {ru.text}"
        res_u = ru.json()["result"]
        assert "Ungrouped" in res_u["analysis_label"]
        assert len(res_u["tables"][0]["rows"]) == 3
        assert len(res_u["notes"]) >= 1

    # SPSS Define Groups: compare any 2 levels of a 3-level variable (treatment: Control vs Drug_High)
    for atype in ("t_independent", "mann_whitney"):
        rd = client.post(
            "/api/analyze/run",
            json={
                "dataset_id": clin,
                "analysis_type": atype,
                "outcomes": batch_outcomes,
                "group_var": "treatment",
                "group_level_1": "Control",
                "group_level_2": "Drug_High",
            },
        )
        assert rd.status_code == 200, f"Define Groups failed for {atype}: {rd.text}"
        res_d = rd.json()["result"]
        assert len(res_d["tables"][0]["rows"]) == 3
        assert "Control" in res_d["tables"][0]["title"] and "Drug_High" in res_d["tables"][0]["title"]
        assert res_d["n_used"] == 100  # 50 Control + 50 Drug_High (excluding 50 Drug_Low)


def test_crosstabs_nominal_and_ordinal_modes():
    """Verify Crosstabs Row×Col matrix, all-pairs mode, 3-way layers, ordinal measures, and SVG plot."""
    clin = _load_sample("clinical_trial")

    # 1. Row × Column matrix (2 rows × 2 cols = 4 tables + 1 Master Summary = 5 tables)
    r_mat = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "crosstabs",
            "row_vars": ["treatment", "site"],
            "col_vars": ["remission", "improvement_ordinal"],
            "crosstab_cells": ["row_pct", "expected", "std_resid"],
        },
    )
    assert r_mat.status_code == 200, r_mat.text
    res_m = r_mat.json()["result"]
    assert len(res_m["tables"]) == 5  # Master summary + 4 contingency tables
    assert len(res_m["tables"][0]["rows"]) == 4
    assert "p (Holm)" in res_m["tables"][0]["columns"]
    assert "Gamma (γ)" in res_m["tables"][0]["columns"]

    # 2. All-pairs mode (only row_vars given: 4 nominal/ordinal vars -> C(4,2) = 6 pairs)
    r_all = client.post(
        "/api/analyze/run",
        json={
            "dataset_id": clin,
            "analysis_type": "crosstabs",
            "row_vars": ["treatment", "site", "remission", "improvement_ordinal"],
            "col_vars": [],
            "crosstab_cells": ["row_pct", "col_pct"],
        },
    )
    assert r_all.status_code == 200, r_all.text
    res_a = r_all.json()["result"]
    assert len(res_a["tables"][0]["rows"]) == 6
    # Ordinal × binary pair (remission × improvement_ordinal) must report numeric Kendall's tau_b & Gamma
    ord_row = next(row for row in res_a["tables"][0]["rows"] if "remission" in row[0] and "improvement_ordinal" in row[0])
    assert ord_row[8] != "—"  # Kendall's tau_b
    assert ord_row[9] != "—"  # Goodman-Kruskal Gamma

    # 3. 3-way Layer stratification (treatment × remission stratified by site = 2 strata tables + summary)
    layer_payload = {
        "dataset_id": clin,
        "analysis_type": "crosstabs",
        "row_vars": ["treatment"],
        "col_vars": ["remission"],
        "layer_var": "site",
        "crosstab_cells": ["row_pct"],
    }
    r_lay = client.post("/api/analyze/run", json=layer_payload)
    assert r_lay.status_code == 200, r_lay.text
    res_l = r_lay.json()["result"]
    assert len(res_l["tables"][0]["rows"]) == 2  # Rural + Urban layers
    svg = client.post("/api/review/analysis-plot?format=svg", json=layer_payload)
    assert svg.status_code == 200
    assert "<svg" in svg.text


