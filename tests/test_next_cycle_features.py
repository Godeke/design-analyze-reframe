"""Tests covering Next-Cycle Priorities 1-4:
P1: Non-destructive Data Prep Pipeline & Reference-Level Picker
P2: Interaction Plots, Raincloud Plots & Regression Residual Diagnostics
P3: EFA/PCA, McDonald's Omega, Kaplan-Meier/Log-Rank & Cox PH
P4: 6 Expanded Design Power Families & Full Analyze -> Design Bridges
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from dar.engine.design.models import CalculationMode, PowerRequest, TestFamily
from dar.engine.design.power import run_power_analysis
from dar.main import app

client = TestClient(app)


def _load_sample(sample_id: str, session: str = "next-cycle-test") -> tuple[str, dict[str, str]]:
    hdrs = {"X-DAR-Session": session}
    resp = client.post(f"/api/analyze/datasets/sample/{sample_id}", headers=hdrs)
    assert resp.status_code == 200
    return resp.json()["dataset_id"], hdrs


# =============================================================================
# Priority 1: Non-destructive Data Prep Pipeline & Reference-Level Picker
# =============================================================================
def test_p1_data_prep_pipeline_and_codegen():
    ds_id, hdrs = _load_sample("clinical_trial", session="p1-prep")

    # 1. Compute composite mean score across 5 scale items
    r1 = client.post(
        f"/api/analyze/datasets/{ds_id}/transforms",
        headers=hdrs,
        json={
            "op": "compute",
            "new_column": "sat_mean",
            "formula_kind": "mean_score",
            "columns": ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"],
        },
    )
    assert r1.status_code == 200, r1.text
    s1 = r1.json()
    assert any(v["name"] == "sat_mean" for v in s1["variables"])
    assert len(s1["transforms"]) == 1

    # 2. Reverse-code scale_item1 (1..5 -> 6 - x)
    r2 = client.post(
        f"/api/analyze/datasets/{ds_id}/transforms",
        headers=hdrs,
        json={"op": "compute", "new_column": "item1_rev", "formula_kind": "reverse_code", "column": "scale_item1", "scale_min": 1, "scale_max": 5},
    )
    assert r2.status_code == 200, r2.text
    assert any(v["name"] == "item1_rev" for v in r2.json()["variables"])

    # 3. Filter rows: age >= 40
    r3 = client.post(
        f"/api/analyze/datasets/{ds_id}/transforms",
        headers=hdrs,
        json={"op": "filter", "column": "age", "operator": ">=", "value": "40"},
    )
    assert r3.status_code == 200, r3.text
    s3 = r3.json()
    assert s3["raw_n_rows"] == 150
    assert 0 < s3["n_rows"] < 150

    # 4. Recode treatment into binary Active vs Control
    r4 = client.post(
        f"/api/analyze/datasets/{ds_id}/transforms",
        headers=hdrs,
        json={"op": "recode", "column": "treatment", "new_column": "arm_bin", "mapping": {"Drug_Low": "Active", "Drug_High": "Active"}},
    )
    assert r4.status_code == 200, r4.text
    arm_var = next(v for v in r4.json()["variables"] if v["name"] == "arm_bin")
    assert set(arm_var["levels"]) == {"Active", "Control"}

    # 5. Mark sentinel values as missing on a custom uploaded CSV
    csv_bytes = b"g,x\nA,10\nA,-99\nA,12\nB,20\nB,999\nB,22\n"
    up = client.post("/api/analyze/datasets/upload", files={"file": ("miss.csv", csv_bytes, "text/csv")}, headers=hdrs)
    m_id = up.json()["dataset_id"]
    rm = client.post(
        f"/api/analyze/datasets/{m_id}/transforms",
        headers=hdrs,
        json={"op": "missing_values", "columns": ["x"], "values": ["-99", "999"]},
    )
    assert rm.status_code == 200, rm.text
    x_info = next(v for v in rm.json()["variables"] if v["name"] == "x")
    assert x_info["n_missing"] == 2

    # 6. Run OLS using newly computed column + check reproducible Python code includes apply_transforms
    an_payload = {"dataset_id": ds_id, "analysis_type": "ols", "outcome": "sat_mean", "predictors": ["arm_bin", "age"]}
    r_ols = client.post("/api/analyze/run", json=an_payload, headers=hdrs)
    assert r_ols.status_code == 200, r_ols.text

    code_resp = client.post("/api/review/code/analyze", json=an_payload, headers=hdrs)
    assert code_resp.status_code == 200
    script = code_resp.json()["code"]
    assert "apply_transforms" in script
    compile(script, "<prep_script>", "exec")

    # 7. Remove one step (the filter step at index 2) -> rows restore to 150 while keeping computed/recoded cols!
    r_rm = client.delete(f"/api/analyze/datasets/{ds_id}/transforms/2", headers=hdrs)
    assert r_rm.status_code == 200
    assert r_rm.json()["n_rows"] == 150
    assert len(r_rm.json()["transforms"]) == 3

    # 8. Reset all transforms -> back to original 150 rows and no sat_mean
    r_rst = client.delete(f"/api/analyze/datasets/{ds_id}/transforms", headers=hdrs)
    assert r_rst.status_code == 200
    assert r_rst.json()["transforms"] == []
    assert not any(v["name"] == "sat_mean" for v in r_rst.json()["variables"])


def test_p1_reference_level_picker_ols_and_mnlogit():
    ds_id, hdrs = _load_sample("clinical_trial", session="p1-ref")

    # OLS with Drug_High as reference -> terms must contrast Control & Drug_Low against Drug_High
    r_ols = client.post(
        "/api/analyze/run",
        headers=hdrs,
        json={
            "dataset_id": ds_id,
            "analysis_type": "ols",
            "outcome": "post_score",
            "predictors": ["treatment", "baseline_score"],
            "reference_levels": {"treatment": "Drug_High"},
        },
    )
    assert r_ols.status_code == 200, r_ols.text
    terms = [row[0] for row in r_ols.json()["result"]["tables"][0]["rows"]]
    assert any("Control" in t for t in terms)
    assert any("Drug_Low" in t for t in terms)
    assert not any("Drug_High" in t for t in terms)

    # MNLogit with Drug_High as reference outcome
    r_mn = client.post(
        "/api/analyze/run",
        headers=hdrs,
        json={
            "dataset_id": ds_id,
            "analysis_type": "multinomial_logit",
            "outcome": "treatment",
            "predictors": ["post_score", "biomarker_b"],
            "reference_levels": {"treatment": "Drug_High"},
        },
    )
    assert r_mn.status_code == 200, r_mn.text
    assert "Reference Outcome: Drug_High" in r_mn.json()["result"]["tables"][0]["title"]


# =============================================================================
# Priority 2: Interaction, Raincloud & Regression Diagnostic Plots
# =============================================================================
def test_p2_interaction_raincloud_and_diagnostic_plots():
    ds_id, hdrs = _load_sample("clinical_trial", session="p2-plots")

    # 1. OLS -> regression_diagnostics secondary plot (Residuals vs Fitted + Q-Q)
    ols_payload = {"dataset_id": ds_id, "analysis_type": "ols", "outcome": "post_score", "predictors": ["baseline_score", "treatment", "age"]}
    r_ols = client.post("/api/analyze/run", json=ols_payload, headers=hdrs)
    assert r_ols.status_code == 200
    assert r_ols.json()["result"]["diagnostic_plot_data"]["type"] == "regression_diagnostics"
    svg_diag = client.post("/api/review/analysis-plot?format=svg&plot_kind=diagnostic", json=ols_payload, headers=hdrs)
    assert svg_diag.status_code == 200 and "<svg" in svg_diag.text

    # 2. Factorial ANOVA with interactions -> interaction_plot secondary figure
    int_payload = {
        "dataset_id": ds_id,
        "analysis_type": "anova",
        "outcome": "post_score",
        "categorical_predictors": ["treatment", "site"],
        "include_interactions": True,
    }
    r_int = client.post("/api/analyze/run", json=int_payload, headers=hdrs)
    assert r_int.status_code == 200
    assert r_int.json()["result"]["diagnostic_plot_data"]["type"] == "interaction_plot"
    svg_int = client.post("/api/review/analysis-plot?format=svg&plot_kind=diagnostic", json=int_payload, headers=hdrs)
    assert svg_int.status_code == 200 and "<svg" in svg_int.text

    # 3. Independent t-test -> raincloud secondary plot; Mann-Whitney & Kruskal-Wallis -> raincloud primary plot
    t_payload = {"dataset_id": ds_id, "analysis_type": "t_independent", "outcome": "post_score", "group_var": "site"}
    r_t = client.post("/api/analyze/run", json=t_payload, headers=hdrs)
    assert r_t.json()["result"]["diagnostic_plot_data"]["type"] == "raincloud"
    svg_rc = client.post("/api/review/analysis-plot?format=svg&plot_kind=diagnostic", json=t_payload, headers=hdrs)
    assert svg_rc.status_code == 200 and "<svg" in svg_rc.text

    for cfg in (
        {"analysis_type": "mann_whitney", "outcome": "post_score", "group_var": "site"},
        {"analysis_type": "kruskal_wallis", "outcome": "post_score", "group_var": "treatment"},
    ):
        p = {"dataset_id": ds_id, **cfg}
        rr = client.post("/api/analyze/run", json=p, headers=hdrs)
        assert rr.status_code == 200
        assert rr.json()["result"]["plot_data"]["type"] == "raincloud"
        svg_p = client.post("/api/review/analysis-plot?format=svg", json=p, headers=hdrs)
        assert svg_p.status_code == 200 and "<svg" in svg_p.text


# =============================================================================
# Priority 3: EFA / PCA, McDonald's Omega, Kaplan-Meier / Log-Rank & Cox PH
# =============================================================================
def test_p3_psychometrics_omega_efa_pca_and_survival():
    ds_id, hdrs = _load_sample("clinical_trial", session="p3-psych-surv")

    # 1. Reliability now reports McDonald's omega alongside Cronbach's alpha
    r_rel = client.post(
        "/api/analyze/run",
        headers=hdrs,
        json={"dataset_id": ds_id, "analysis_type": "reliability", "items": [f"scale_item{i}" for i in range(1, 6)]},
    )
    assert r_rel.status_code == 200, r_rel.text
    assert any("McDonald" in k["label"] for k in r_rel.json()["result"]["kpis"])
    assert "ω" in r_rel.json()["result"]["narrative"]

    # 2. EFA & PCA (with Varimax rotation, KMO, Bartlett, Scree plot & Loadings Heatmap)
    for ext in ("pca", "efa"):
        efa_payload = {
            "dataset_id": ds_id,
            "analysis_type": "efa_pca",
            "items": ["age", "baseline_score", "post_score", "biomarker_b", "scale_item1", "scale_item2", "scale_item3"],
            "extraction": ext,
            "rotation": "varimax",
            "n_factors": 2,
        }
        r_ef = client.post("/api/analyze/run", json=efa_payload, headers=hdrs)
        assert r_ef.status_code == 200, r_ef.text
        res = r_ef.json()["result"]
        assert len(res["tables"]) == 2
        assert any("KMO" in a["name"] for a in res["assumptions"])
        assert any("Bartlett" in a["name"] for a in res["assumptions"])
        assert res["plot_data"]["type"] == "scree"
        assert res["diagnostic_plot_data"]["type"] == "heatmap"
        assert client.post("/api/review/analysis-plot?format=svg", json=efa_payload, headers=hdrs).status_code == 200
        assert client.post("/api/review/analysis-plot?format=svg&plot_kind=diagnostic", json=efa_payload, headers=hdrs).status_code == 200

    # 3. Kaplan-Meier + Log-Rank Test + KM curve SVG + survival_logrank Design bridge
    km_payload = {
        "dataset_id": ds_id,
        "analysis_type": "survival_km",
        "duration_var": "followup_days",
        "event_var": "event_occurred",
        "group_var": "treatment",
    }
    r_km = client.post("/api/analyze/run", json=km_payload, headers=hdrs)
    assert r_km.status_code == 200, r_km.text
    km_res = r_km.json()["result"]
    assert km_res["plot_data"]["type"] == "km_curve"
    assert km_res["design_bridge"]["test_family"] == "survival_logrank"
    assert len(km_res["tables"]) == 2  # Summary + Pairwise Holm Log-Rank (3 arms)
    svg_km = client.post("/api/review/analysis-plot?format=svg", json=km_payload, headers=hdrs)
    assert svg_km.status_code == 200 and "<svg" in svg_km.text

    # 4. Cox Proportional Hazards regression
    cox_payload = {
        "dataset_id": ds_id,
        "analysis_type": "cox_ph",
        "duration_var": "followup_days",
        "event_var": "event_occurred",
        "predictors": ["treatment", "age", "baseline_score"],
        "reference_levels": {"treatment": "Control"},
    }
    r_cox = client.post("/api/analyze/run", json=cox_payload, headers=hdrs)
    assert r_cox.status_code == 200, r_cox.text
    cox_res = r_cox.json()["result"]
    assert "Hazard Ratio (HR)" in cox_res["tables"][0]["columns"]
    assert any("Concordance" in k["label"] for k in cox_res["kpis"])
    svg_cox = client.post("/api/review/analysis-plot?format=svg", json=cox_payload, headers=hdrs)
    assert svg_cox.status_code == 200 and "<svg" in svg_cox.text


# =============================================================================
# Priority 4: 6 Expanded Design Power Families & Full Analyze -> Design Bridges
# =============================================================================
@pytest.mark.parametrize(
    "family,es,extra",
    [
        (TestFamily.MANN_WHITNEY, 0.50, {}),
        (TestFamily.WILCOXON_SIGNED, 0.50, {}),
        (TestFamily.LOGISTIC_REGRESSION, 2.0, {"base_prob": 0.25, "r_sq_other": 0.10}),
        (TestFamily.CLUSTER_RCT, 0.50, {"cluster_size": 10, "icc": 0.05}),
        (TestFamily.SURVIVAL_LOGRANK, 1.60, {"event_prob": 0.70}),
        (TestFamily.TOST_EQUIVALENCE, 0.50, {}),
    ],
)
def test_p4_new_design_power_families_roundtrip(family: TestFamily, es: float, extra: dict):
    # A priori
    ap = run_power_analysis(
        PowerRequest(test_family=family, mode=CalculationMode.A_PRIORI, effect_size=es, target_power=0.80, **extra)
    )
    assert ap.total_n >= 4
    assert ap.achieved_power >= 0.80

    # Post-hoc at solved N must match achieved_power
    ph = run_power_analysis(
        PowerRequest(test_family=family, mode=CalculationMode.POST_HOC, effect_size=es, total_n=ap.total_n, **extra)
    )
    assert math.isclose(ph.achieved_power, ap.achieved_power, abs_tol=1e-4)

    # Sensitivity at solved N must give MDE <= es
    sens = run_power_analysis(
        PowerRequest(test_family=family, mode=CalculationMode.SENSITIVITY, total_n=ap.total_n, target_power=0.80, **extra)
    )
    assert sens.effect_size <= es + 1e-4

    # API + SVG export check
    resp = client.post(
        "/api/design/power",
        json={"test_family": family.value, "mode": "a_priori", "effect_size": es, "target_power": 0.80, **extra},
    )
    assert resp.status_code == 200, resp.text


def test_p4_benchmark_sanity_and_analyze_bridges():
    # Mann-Whitney N must be ~4.7% larger than parametric independent t-test (ARE = 3/pi -> ~134 vs 128)
    t_res = run_power_analysis(PowerRequest(test_family=TestFamily.T_INDEPENDENT, effect_size=0.5, target_power=0.80))
    mw_res = run_power_analysis(PowerRequest(test_family=TestFamily.MANN_WHITNEY, effect_size=0.5, target_power=0.80))
    assert mw_res.total_n > t_res.total_n
    assert 132 <= mw_res.total_n <= 138

    # Cluster RCT with DEFF = 1 + 9*0.05 = 1.45 must require larger N than unclustered t-test
    cl_res = run_power_analysis(
        PowerRequest(test_family=TestFamily.CLUSTER_RCT, effect_size=0.5, target_power=0.80, cluster_size=10, icc=0.05)
    )
    assert cl_res.total_n > t_res.total_n * 1.35

    # TOST equivalence at delta=0.5, alpha=0.05, power=0.80 matches Lakens TOSTER (~138 total N)
    tost_res = run_power_analysis(PowerRequest(test_family=TestFamily.TOST_EQUIVALENCE, effect_size=0.5, target_power=0.80))
    assert 134 <= tost_res.total_n <= 144

    # Verify new Analyze -> Design bridges on Mann-Whitney, Wilcoxon, MixedLM, and Binomial GLM
    clin, hdrs = _load_sample("clinical_trial", session="p4-bridges")
    longi, _ = _load_sample("longitudinal_growth", session="p4-bridges")
    bridge_checks = [
        (clin, {"analysis_type": "mann_whitney", "outcome": "post_score", "group_var": "site"}, "mann_whitney"),
        (clin, {"analysis_type": "wilcoxon", "var1": "post_score", "var2": "baseline_score"}, "wilcoxon_signed"),
        (longi, {"analysis_type": "mixed_lm", "outcome": "outcome", "cluster_var": "subject_id", "predictors": ["time", "group"]}, "cluster_rct"),
        (clin, {"analysis_type": "glm", "outcome": "remission", "predictors": ["treatment", "age"], "glm_family": "binomial"}, "logistic_regression"),
    ]
    for ds_id, cfg, expected_fam in bridge_checks:
        r = client.post("/api/analyze/run", json={"dataset_id": ds_id, **cfg}, headers=hdrs)
        assert r.status_code == 200, r.text
        bridge = r.json()["result"]["design_bridge"]
        assert bridge is not None and bridge["test_family"] == expected_fam
