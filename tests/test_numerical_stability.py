"""Optional Numerical Stability & Cross-Software Validity Suite.

Skipped during default fast `pytest` runs. Execute with:
    pytest --run-stability -v

Covers four established validation pillars:
1. NIST StRD certified datasets (NumAcc1-4, SmLs high-offset ANOVA, Longley, Wampler1/3)
2. Leland Wilkinson's Statistics Quiz (shift/scale invariance, degenerate inputs, zero NaN/Inf JSON)
3. Published SPSS / R / GLM reference benchmarks (unbalanced Type III ANOVA, MANOVA eigenvalues,
   McCullagh & Nelder Gamma GLM, Spector & Mazzeo Logit/Probit, extreme G*Power corners)
4. Hypothesis property-based fuzzing (monotonicity, exact solver optimality, round-trip invertibility)
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dar.engine.analyze.datasets import StoredDataset, build_sample_dataset
from dar.engine.analyze.glm_general import run_anova_ancova, run_manova, run_ols
from dar.engine.analyze.glm_generalized import run_glm
from dar.engine.analyze.models import AnalyzeRequest
from dar.engine.analyze.runner import ANALYSIS_CATALOG, run_analysis
from dar.engine.analyze.standard import run_descriptives, run_t_independent
from dar.engine.design.models import CalculationMode, PowerRequest, TailType, TestFamily
from dar.engine.design.power import evaluate_power, run_power_analysis
from dar.main import app

pytestmark = pytest.mark.stability

client = TestClient(app)


def _ds(df: pd.DataFrame, name: str = "test_ds") -> StoredDataset:
    return StoredDataset(dataset_id="mem", name=name, source_format="memory", df=df)


def _lre(computed: float, certified: float) -> float:
    """NIST Log Relative Error: approximate digits of numerical agreement."""
    if certified == 0.0:
        return 15.0 if computed == 0.0 else -math.log10(abs(computed))
    rel_err = abs(computed - certified) / abs(certified)
    if rel_err == 0.0:
        return 15.0
    return -math.log10(rel_err)


def _assert_strict_json(obj: object) -> None:
    """Ensure no NaN, Infinity, or -Infinity ever leaks into API JSON responses."""
    raw = json.dumps(obj, allow_nan=False)
    assert "NaN" not in raw
    assert "Infinity" not in raw


# =============================================================================
# 1. NIST StRD Certified Reference Datasets
# =============================================================================
class TestNISTStRD:
    """NIST Statistical Reference Datasets (https://www.itl.nist.gov/div898/strd/)."""

    @pytest.mark.parametrize(
        "name,values,cert_mean,cert_sd",
        [
            ("NumAcc1", [10000002.0, 10000001.0, 10000003.0], 10000002.0, 1.0),
            ("NumAcc2", [1.2] + [1.1] * 500 + [1.3] * 500, 1.2, 0.1),
            ("NumAcc3", [1000000.2] + [1000000.1] * 500 + [1000000.3] * 500, 1000000.2, 0.1),
            ("NumAcc4", [10000000.2] + [10000000.1] * 500 + [10000000.3] * 500, 10000000.2, 0.1),
        ],
    )
    def test_nist_numacc1_to_numacc4_descriptives(self, name: str, values: list[float], cert_mean: float, cert_sd: float):
        ds = _ds(pd.DataFrame({"x": values}), name=f"NIST_{name}")
        res = run_descriptives(ds, AnalyzeRequest(dataset_id="mem", analysis_type="descriptives", outcomes=["x"]))
        row = res.tables[0].rows[0]
        got_mean = float(row[2])
        got_sd = float(row[3])
        assert _lre(got_mean, cert_mean) >= 5.0
        assert got_sd == pytest.approx(cert_sd, abs=1e-3), f"{name}: SD catastrophic cancellation ({got_sd} vs {cert_sd})"
        _assert_strict_json(res.model_dump())

    @pytest.mark.parametrize("offset", [0.0, 1e5, 1e7])
    def test_nist_smls_high_offset_one_way_anova(self, offset: float):
        """NIST SmLs-style catastrophic-cancellation test for One-Way ANOVA sums of squares.

        3 groups of n=10 with exact deviations [-1,-1,-1,-1,-1, 1,1,1,1,1] around means [offset, offset+2, offset+4].
        Analytical truth:
          SS_between = 10*((-2)^2 + 0^2 + 2^2) = 80.0
          SS_within  = 3 * 10 * 1^2 = 30.0
          df1 = 2, df2 = 27 -> MS_b = 40.0, MS_w = 30/27 = 1.111111..., F = 36.0 exactly, partial eta^2 = 80/110.
        """
        dev = np.array([-1.0] * 5 + [1.0] * 5)
        y = np.concatenate([offset + 0.0 + dev, offset + 2.0 + dev, offset + 4.0 + dev])
        grp = np.repeat(["G1", "G2", "G3"], 10)
        ds = _ds(pd.DataFrame({"y": y, "grp": grp}), name=f"SmLs_offset_{offset:g}")

        res = run_anova_ancova(
            ds,
            AnalyzeRequest(
                dataset_id="mem",
                analysis_type="anova",
                outcome="y",
                categorical_predictors=["grp"],
                ss_type=3,
                posthoc="none",
            ),
        )
        aov_row = res.tables[0].rows[0]
        f_got = float(aov_row[4])
        eta2_got = float(aov_row[6])
        assert _lre(f_got, 36.0) >= 3.5, f"Offset {offset:g} broke ANOVA F: {f_got}"
        assert eta2_got == pytest.approx(80.0 / 110.0, abs=1e-3)
        _assert_strict_json(res.model_dump())

    def test_nist_longley_multicollinear_ols(self):
        """NIST StRD Longley dataset (Higher Difficulty) with 15-digit certified coefficients."""
        longley = sm.datasets.longley.load_pandas().data
        ds = _ds(longley, name="NIST_Longley")
        preds = ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]
        res = run_ols(ds, AnalyzeRequest(dataset_id="mem", analysis_type="ols", outcome="TOTEMP", predictors=preds))

        certified = {
            "Intercept": -3482258.63459582,
            "GNPDEFL": 15.0618722713733,
            "GNP": -0.0358191792925910,
            "UNEMP": -2.02022980381683,
            "ARMED": -1.03322686717359,
            "POP": -0.0511041056535807,
            "YEAR": 1829.15146461355,
        }
        got = {row[0]: float(row[1]) for row in res.tables[0].rows}
        for term, cert_val in certified.items():
            # Formatted to 3 decimal places in APA table
            assert got[term] == pytest.approx(cert_val, abs=2e-3), f"Longley mismatch on {term}: {got[term]} vs {cert_val}"

        # Severe multicollinearity must be flagged by our VIF check
        vif_checks = [a for a in res.assumptions if "VIF" in a.name]
        assert vif_checks and vif_checks[0].status == "warning"
        _assert_strict_json(res.model_dump())

    @pytest.mark.parametrize("noise_scale", [0.0, 1.0])
    def test_nist_wampler_polynomial_ols(self, noise_scale: float):
        """NIST Wampler1 (exact) & Wampler3 (orthogonal noise): exact beta = [1, 1, 1, 1, 1, 1]."""
        x = np.arange(0, 21, dtype=float)
        # Wampler's exact orthogonal residual vector (orthogonal to 1, x, x^2, x^3, x^4, x^5 on 0..20)
        delta = np.array(
            [1, -4, 6, -4, 1, -1, -2, 6, -2, -1, 1, -4, 6, -4, 1, -1, -2, 6, -2, -1, 1],
            dtype=float,
        )
        # Project out any tiny polynomial component so exact OLS beta is strictly [1..1]
        X_poly = np.column_stack([x**k for k in range(6)])
        delta_orth = delta - X_poly @ np.linalg.lstsq(X_poly, delta, rcond=None)[0]
        y = np.sum(X_poly, axis=1) + noise_scale * delta_orth

        df = pd.DataFrame({"y": y, "x1": x, "x2": x**2, "x3": x**3, "x4": x**4, "x5": x**5})
        res = run_ols(
            _ds(df, name=f"NIST_Wampler_{noise_scale}"),
            AnalyzeRequest(dataset_id="mem", analysis_type="ols", outcome="y", predictors=["x1", "x2", "x3", "x4", "x5"]),
        )
        for row in res.tables[0].rows:
            assert float(row[1]) == pytest.approx(1.0, abs=2e-3), f"Wampler coef drift on {row[0]}: {row[1]}"
        _assert_strict_json(res.model_dump())


# =============================================================================
# 2. Leland Wilkinson's Statistics Quiz (Invariance & Adversarial Edge Cases)
# =============================================================================
class TestWilkinsonInvarianceAndEdgeCases:
    def test_location_shift_and_scale_invariance(self):
        """Shifting Y -> Y + 1e7 and scaling Y -> 1e4 * Y must preserve t, F, p, R^2, and Cohen's d."""
        rng = np.random.default_rng(123)
        n = 60
        grp = np.repeat(["A", "B"], n // 2)
        x = rng.normal(0, 2, n)
        y = 10.0 + 2.5 * (grp == "B") + 1.4 * x + rng.normal(0, 3.0, n)

        base_df = pd.DataFrame({"y": y, "grp": grp, "x": x})
        shifted_df = pd.DataFrame({"y": y + 1e7, "grp": grp, "x": x})
        scaled_df = pd.DataFrame({"y": y * 1e4, "grp": grp, "x": x})

        # Independent t-test invariance
        t_base = run_t_independent(_ds(base_df), AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="grp"))
        t_shift = run_t_independent(_ds(shifted_df), AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="grp"))
        t_scale = run_t_independent(_ds(scaled_df), AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="grp"))
        assert t_base.kpis[0].value == t_shift.kpis[0].value == t_scale.kpis[0].value  # t-stat
        assert t_base.kpis[2].value == t_shift.kpis[2].value == t_scale.kpis[2].value  # Cohen's d

        # OLS R^2 & F invariance
        o_base = run_ols(_ds(base_df), AnalyzeRequest(dataset_id="m", analysis_type="ols", outcome="y", predictors=["x", "grp"]))
        o_shift = run_ols(_ds(shifted_df), AnalyzeRequest(dataset_id="m", analysis_type="ols", outcome="y", predictors=["x", "grp"]))
        o_scale = run_ols(_ds(scaled_df), AnalyzeRequest(dataset_id="m", analysis_type="ols", outcome="y", predictors=["x", "grp"]))
        assert o_base.kpis[0].value == o_shift.kpis[0].value == o_scale.kpis[0].value  # R^2
        assert o_base.kpis[1].value == o_shift.kpis[1].value == o_scale.kpis[1].value  # F-stat

    def test_degenerate_wilkinson_inputs_handle_gracefully(self):
        """Zero variance, exact collinearity, single-level factor, and heavy NaNs must never 500 or leak NaN."""
        # Constant outcome & collinear predictor
        df = pd.DataFrame(
            {
                "const_y": [5.0] * 20,
                "x1": np.linspace(1, 20, 20),
                "x2": np.linspace(2, 40, 20),  # Exact 2 * x1
                "y": np.linspace(1, 20, 20) + np.sin(np.arange(20)),
                "one_grp": ["Only"] * 20,
                "two_grp": ["A"] * 10 + ["B"] * 10,
                "nan_heavy": [np.nan] * 14 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        ds = _ds(df, "wilkinson_torture")

        # Descriptives on constant column -> valid JSON, SD = 0.000
        d_res = run_descriptives(ds, AnalyzeRequest(dataset_id="m", analysis_type="descriptives", outcomes=["const_y", "nan_heavy"]))
        assert float(d_res.tables[0].rows[0][3]) == 0.0
        _assert_strict_json(d_res.model_dump())

        # Single-level group on t-test -> clean ValueError (422 in API)
        with pytest.raises(ValueError, match="exactly 2 groups"):
            run_t_independent(ds, AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="one_grp"))

        # Exact collinearity in OLS -> statsmodels pseudoinverse solves cleanly, strictly finite JSON
        o_res = run_ols(ds, AnalyzeRequest(dataset_id="m", analysis_type="ols", outcome="y", predictors=["x1", "x2"]))
        _assert_strict_json(o_res.model_dump())

    def test_strict_json_finiteness_across_all_models_and_power_families(self):
        """Verify every single Analyze model and Design family emits strictly finite JSON (no NaN/Inf)."""
        # All 18 Design families
        for fam in TestFamily:
            if fam == TestFamily.REGRESSION_LINEAR:
                es = 0.15
            elif fam in (TestFamily.LOGISTIC_REGRESSION, TestFamily.SURVIVAL_LOGRANK):
                es = 2.0
            else:
                es = 0.25
            res = run_power_analysis(PowerRequest(test_family=fam, mode=CalculationMode.A_PRIORI, effect_size=es, target_power=0.80))
            _assert_strict_json(res.model_dump())

        # Spot-check all catalog Analyze models via API
        clin = client.post("/api/analyze/datasets/sample/clinical_trial").json()["dataset_id"]
        longi = client.post("/api/analyze/datasets/sample/longitudinal_growth").json()["dataset_id"]

        configs = [
            (clin, {"analysis_type": "descriptives", "outcomes": ["post_score", "age"]}),
            (clin, {"analysis_type": "crosstabs", "row_vars": ["treatment", "site"], "col_vars": ["remission", "improvement_ordinal"]}),
            (clin, {"analysis_type": "t_independent", "outcome": "post_score", "group_var": "site"}),
            (clin, {"analysis_type": "t_paired", "var1": "post_score", "var2": "baseline_score"}),
            (clin, {"analysis_type": "t_one_sample", "outcome": "post_score", "mu0": 50.0}),
            (clin, {"analysis_type": "mann_whitney", "outcome": "post_score", "group_var": "site"}),
            (clin, {"analysis_type": "wilcoxon", "var1": "post_score", "var2": "baseline_score"}),
            (clin, {"analysis_type": "kruskal_wallis", "outcome": "post_score", "group_var": "treatment"}),
            (clin, {"analysis_type": "correlation", "var1": "baseline_score", "var2": "post_score", "corr_method": "spearman"}),
            (clin, {"analysis_type": "chi_square", "var1": "treatment", "var2": "remission"}),
            (clin, {"analysis_type": "reliability", "items": ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"]}),
            (clin, {"analysis_type": "efa_pca", "items": ["scale_item1", "scale_item2", "scale_item3", "scale_item4", "scale_item5"]}),
            (clin, {"analysis_type": "survival_km", "duration_var": "followup_days", "event_var": "event_occurred", "group_var": "treatment"}),
            (clin, {"analysis_type": "ols", "outcome": "post_score", "predictors": ["baseline_score", "treatment", "age"]}),
            (clin, {"analysis_type": "anova", "outcome": "post_score", "categorical_predictors": ["treatment", "site"], "include_interactions": True}),
            (longi, {"analysis_type": "rm_anova", "outcome": "outcome", "cluster_var": "subject_id", "time_var": "time", "between_var": "group"}),
            (clin, {"analysis_type": "manova", "outcomes": ["post_score", "biomarker_b"], "predictors": ["treatment"]}),
            (longi, {"analysis_type": "mixed_lm", "outcome": "outcome", "cluster_var": "subject_id", "predictors": ["time", "group"]}),
            (clin, {"analysis_type": "robust_lm", "outcome": "post_score", "predictors": ["baseline_score", "treatment"]}),
            (clin, {"analysis_type": "quantile_reg", "outcome": "post_score", "predictors": ["baseline_score", "treatment"]}),
            (clin, {"analysis_type": "wls", "outcome": "post_score", "predictors": ["baseline_score", "treatment"]}),
            (clin, {"analysis_type": "glm", "outcome": "healthcare_cost", "predictors": ["treatment", "age"], "glm_family": "tweedie"}),
            (clin, {"analysis_type": "ordinal_reg", "outcome": "improvement_ordinal", "predictors": ["treatment", "baseline_score"]}),
            (clin, {"analysis_type": "multinomial_logit", "outcome": "treatment", "predictors": ["post_score", "biomarker_b"]}),
            (clin, {"analysis_type": "zero_inflated", "outcome": "adverse_events", "predictors": ["treatment", "age"]}),
            (longi, {"analysis_type": "gee", "outcome": "binary_success", "cluster_var": "subject_id", "predictors": ["time", "group"], "glm_family": "binomial"}),
            (clin, {"analysis_type": "cox_ph", "duration_var": "followup_days", "event_var": "event_occurred", "predictors": ["treatment", "age"]}),
        ]
        assert len(configs) == len(ANALYSIS_CATALOG)
        for ds_id, cfg in configs:
            resp = client.post("/api/analyze/run", json={"dataset_id": ds_id, **cfg})
            assert resp.status_code == 200, f"Failed {cfg}: {resp.text}"
            _assert_strict_json(resp.json())


# =============================================================================
# 3. Cross-Software Published Reference Benchmarks (SPSS / R / McCullagh-Nelder)
# =============================================================================
class TestCrossSoftwareParity:
    def test_unbalanced_type_iii_anova_matches_spss_and_r_car(self):
        """Unbalanced 2x2 factorial ANOVA: Type III SS with sum contrasts must match SPSS GLM & R car::Anova.

        Exact unbalanced cell counts: (A1,B1)=3, (A1,B2)=2, (A2,B1)=2, (A2,B2)=4.
        Verify our Type III SS equals exact drop-one-term sum-to-zero contrast SS, NOT naive treatment coding!
        """
        df = pd.DataFrame(
            {
                "A": ["A1", "A1", "A1", "A1", "A1", "A2", "A2", "A2", "A2", "A2", "A2"],
                "B": ["B1", "B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2", "B2", "B2"],
                "y": [10.0, 12.0, 11.0, 14.0, 16.0, 20.0, 22.0, 30.0, 32.0, 28.0, 34.0],
            }
        )
        # Exact analytical Type III SS for an unbalanced 2x2 factorial design:
        # Cell means: m11=11 (n=3), m12=15 (n=2), m21=21 (n=2), m22=31 (n=4)
        # Harmonic mean weight w = 1 / (1/3 + 1/2 + 1/2 + 1/4) = 1 / (19/12) = 12/19
        # Main effect A contrast: ((m11+m12)/2 - (m21+m22)/2)^2 * 4 * w = (13 - 26)^2 * 4 * 12/19 = 169 * 48 / 19
        # Main effect B contrast: ((m11+m21)/2 - (m12+m22)/2)^2 * 4 * w = (16 - 23)^2 * 4 * 12/19 = 49 * 48 / 19
        # Interaction A*B:        ((m11-m12) - (m21-m22))^2 * w = (-4 - (-10))^2 * 12/19 = 36 * 12 / 19? Wait: (m11-m12-m21+m22)^2 * w = 6^2 * 12/19 = 432/19?
        # Wait: Var(m11 - m12 - m21 + m22) = sigma^2 * (1/3 + 1/2 + 1/2 + 1/4) = sigma^2 / w -> SS_AB = (6)^2 * w = 36 * 12/19 = 22.7368
        # Var((m11+m12)/2 - (m21+m22)/2) = (sigma^2 / 4) * (1/w) -> SS_A = 13^2 * 4 * w = 426.9474
        # Var((m11+m21)/2 - (m12+m22)/2) = (sigma^2 / 4) * (1/w) -> SS_B = 7^2 * 4 * w = 123.7895
        w = 1.0 / (1.0 / 3.0 + 1.0 / 2.0 + 1.0 / 2.0 + 1.0 / 4.0)
        ss_a_exact = (13.0**2) * 4.0 * w
        ss_b_exact = (7.0**2) * 4.0 * w
        ss_ab_exact = (6.0**2) * w
        ss_res_exact = (1 + 1 + 0) + (1 + 1) + (1 + 1) + (1 + 1 + 9 + 9)  # = 26.0

        res = run_anova_ancova(
            _ds(df, "unbalanced_2x2"),
            AnalyzeRequest(
                dataset_id="m",
                analysis_type="anova",
                outcome="y",
                categorical_predictors=["A", "B"],
                ss_type=3,
                include_interactions=True,
                posthoc="none",
            ),
        )
        by_src = {row[0]: float(row[1]) for row in res.tables[0].rows}
        assert by_src["A"] == pytest.approx(ss_a_exact, abs=0.02)
        assert by_src["B"] == pytest.approx(ss_b_exact, abs=0.02)
        assert by_src["A:B"] == pytest.approx(ss_ab_exact, abs=0.02)
        assert by_src["Residual"] == pytest.approx(ss_res_exact, abs=0.02)

    def test_manova_exact_eigenvalue_criteria(self):
        """Verify all 4 MANOVA criteria (Pillai, Wilks, Hotelling-Lawley, Roy) against exact E^-1 H eigenvalues."""
        rng = np.random.default_rng(7)
        n_per = 25
        grp = np.repeat(["G1", "G2", "G3"], n_per)
        y1 = np.concatenate([rng.normal(10, 2, n_per), rng.normal(12, 2, n_per), rng.normal(15, 2, n_per)])
        y2 = np.concatenate([rng.normal(20, 3, n_per), rng.normal(24, 3, n_per), rng.normal(22, 3, n_per)])
        df = pd.DataFrame({"grp": grp, "y1": y1, "y2": y2})

        # Compute exact H (between-group SSP) and E (within-group SSP) matrices
        Y = df[["y1", "y2"]].to_numpy()
        grand = Y.mean(axis=0)
        H = np.zeros((2, 2))
        E = np.zeros((2, 2))
        for _, g in df.groupby("grp"):
            Yg = g[["y1", "y2"]].to_numpy()
            mg = Yg.mean(axis=0)
            diff = (mg - grand).reshape(-1, 1)
            H += len(Yg) * (diff @ diff.T)
            centered = Yg - mg
            E += centered.T @ centered
        eigs = np.sort(np.real(np.linalg.eigvals(np.linalg.inv(E) @ H)))[::-1]
        pillai_exact = float(np.sum(eigs / (1.0 + eigs)))
        wilks_exact = float(np.prod(1.0 / (1.0 + eigs)))
        hl_exact = float(np.sum(eigs))
        roy_exact = float(eigs[0])

        res = run_manova(_ds(df, "manova_exact"), AnalyzeRequest(dataset_id="m", analysis_type="manova", outcomes=["y1", "y2"], predictors=["grp"]))
        got = {row[1]: float(row[2]) for row in res.tables[0].rows}
        assert got["Pillai's trace"] == pytest.approx(pillai_exact, abs=1e-4)
        assert got["Wilks' lambda"] == pytest.approx(wilks_exact, abs=1e-4)
        assert got["Hotelling-Lawley trace"] == pytest.approx(hl_exact, abs=1e-4)
        assert got["Roy's greatest root"] == pytest.approx(roy_exact, abs=1e-4)

    def test_spector_mazzeo_binomial_logit_benchmark(self):
        """Spector & Mazzeo (1980) classic logistic regression benchmark (SPSS/Stata/R/statsmodels)."""
        sp = sm.datasets.spector.load_pandas().data
        res = run_glm(
            _ds(sp, "Spector_1980"),
            AnalyzeRequest(
                dataset_id="m",
                analysis_type="glm",
                outcome="GRADE",
                predictors=["GPA", "TUCE", "PSI"],
                glm_family="binomial",
                glm_link="logit",
            ),
        )
        got = {row[0]: float(row[1]) for row in res.tables[0].rows}
        assert got["Intercept"] == pytest.approx(-13.021, abs=2e-3)
        assert got["GPA"] == pytest.approx(2.826, abs=2e-3)
        assert got["TUCE"] == pytest.approx(0.095, abs=2e-3)
        assert got["PSI"] == pytest.approx(2.379, abs=2e-3)

    def test_mccullagh_nelder_clotting_gamma_glm(self):
        """McCullagh & Nelder (1989, p. 300) blood clotting times Gamma GLM benchmark."""
        df = pd.DataFrame(
            {
                "log_u": np.log([5, 10, 15, 20, 30, 40, 60, 80, 100]),
                "lot1": [118.0, 58.0, 42.0, 35.0, 27.0, 25.0, 21.0, 19.0, 18.0],
            }
        )
        res = run_glm(
            _ds(df, "McCullagh_Nelder_Clotting"),
            AnalyzeRequest(
                dataset_id="m",
                analysis_type="glm",
                outcome="lot1",
                predictors=["log_u"],
                glm_family="gamma",
                glm_link="inverse",
            ),
        )
        got = {row[0]: float(row[1]) for row in res.tables[0].rows}
        # Published McCullagh & Nelder (1989) Lot 1 inverse-link Gamma MLEs: Intercept = -0.01655, log_u = 0.01534
        assert got["Intercept"] == pytest.approx(-0.017, abs=2e-3)
        assert got["log_u"] == pytest.approx(0.015, abs=2e-3)

    def test_extreme_gpower_corners(self):
        """Extreme alpha, power, allocation, and nonsphericity corners across power families."""
        # Very strict alpha=0.001, high power=0.99, small d=0.2 -> large N, strictly finite & valid
        r1 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.T_INDEPENDENT,
                alpha=0.001,
                effect_size=0.20,
                target_power=0.99,
                allocation_ratio=5.0,
                include_curve=True,
                include_sensitivity_table=False,
            )
        )
        assert r1.achieved_power >= 0.99
        assert r1.group_sizes is not None and r1.group_sizes[1] == 5 * r1.group_sizes[0]
        _assert_strict_json(r1.model_dump())

        # RM-ANOVA at exact lower bound of nonsphericity eps = 1 / (m - 1)
        r2 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_RM_WITHIN,
                effect_size=0.25,
                target_power=0.90,
                num_groups=2,
                num_measurements=5,
                corr_among_measures=0.60,
                nonsphericity_eps=0.25,
                include_curve=True,
                include_sensitivity_table=False,
            )
        )
        assert r2.achieved_power >= 0.90
        assert r2.total_n % 2 == 0
        _assert_strict_json(r2.model_dump())


# =============================================================================
# 4. Hypothesis Property-Based Fuzzing (Mathematical Invariants)
# =============================================================================
class TestHypothesisPowerAndAnalyzeInvariants:
    @settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        fam=st.sampled_from(list(TestFamily)),
        alpha=st.floats(min_value=0.001, max_value=0.15, allow_nan=False, allow_infinity=False),
        target_power=st.floats(min_value=0.55, max_value=0.97, allow_nan=False, allow_infinity=False),
        es_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        tails=st.sampled_from([TailType.TWO_SIDED, TailType.ONE_SIDED]),
    )
    def test_power_solver_optimality_monotonicity_and_roundtrip(
        self,
        fam: TestFamily,
        alpha: float,
        target_power: float,
        es_frac: float,
        tails: TailType,
    ):
        """Fuzz all 11 test families verifying optimality, monotonicity, round-trip invertibility, and finiteness."""
        # Map es_frac into realistic range for each family so N stays well under MAX_SOLVE_N
        if fam in (TestFamily.CORRELATION_PEARSON, TestFamily.CORRELATION_SPEARMAN):
            es = 0.15 + es_frac * 0.65  # [0.15, 0.80]
        elif fam == TestFamily.REGRESSION_LINEAR:
            es = 0.05 + es_frac * 0.55  # f^2 in [0.05, 0.60]
        elif fam in (TestFamily.LOGISTIC_REGRESSION, TestFamily.SURVIVAL_LOGRANK):
            es = 1.25 + es_frac * 2.50  # OR / HR in [1.25, 3.75]
        else:
            es = 0.18 + es_frac * 1.10  # d, f, h, w in [0.18, 1.28]

        req = PowerRequest(
            test_family=fam,
            mode=CalculationMode.A_PRIORI,
            alpha=round(alpha, 4),
            tails=tails,
            effect_size=round(es, 4),
            target_power=round(target_power, 4),
            include_curve=False,
            include_sensitivity_table=False,
        )
        ap = run_power_analysis(req)

        # 1. Target power met & finite
        assert math.isfinite(ap.achieved_power)
        assert ap.achieved_power >= req.target_power - 1e-6

        # 2. Monotonicity in N: adding 10 participants never reduces power
        ev_more = evaluate_power(req, req.effect_size, ap.total_n + 10)
        assert math.isfinite(ev_more.power)
        assert ev_more.power >= ap.achieved_power - 1e-6

        # 3. Monotonicity in effect size: +0.05 effect size never reduces power
        bumped_es = min(req.effect_size + 0.05, 0.95) if fam in (TestFamily.CORRELATION_PEARSON, TestFamily.CORRELATION_SPEARMAN) else req.effect_size + 0.05
        ev_bigger = evaluate_power(req, bumped_es, ap.total_n)
        assert math.isfinite(ev_bigger.power)
        assert ev_bigger.power >= ap.achieved_power - 1e-6

        # 4. Round-trip invertibility via Sensitivity mode (when achieved_power < 0.999)
        if ap.achieved_power < 0.999:
            sens = run_power_analysis(
                req.model_copy(
                    update={
                        "mode": CalculationMode.SENSITIVITY,
                        "effect_size": None,
                        "total_n": ap.total_n,
                        "target_power": ap.achieved_power,
                    }
                )
            )
            assert sens.effect_size == pytest.approx(req.effect_size, rel=2e-3, abs=2e-3)

    @settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        shift=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        scale=st.floats(min_value=1e-3, max_value=1e4, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=1, max_value=10_000),
    )
    def test_hypothesis_t_test_shift_and_scale_invariance(self, shift: float, scale: float, seed: int):
        """Fuzz arbitrary affine transforms Y' = scale * Y + shift; Welch t and |d| must stay invariant."""
        rng = np.random.default_rng(seed)
        y = np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(0.8, 1.3, 20)])
        grp = ["A"] * 20 + ["B"] * 20

        r_orig = run_t_independent(_ds(pd.DataFrame({"y": y, "grp": grp})), AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="grp"))
        r_xform = run_t_independent(_ds(pd.DataFrame({"y": y * scale + shift, "grp": grp})), AnalyzeRequest(dataset_id="m", analysis_type="t_independent", outcome="y", group_var="grp"))

        assert float(r_orig.kpis[0].value) == pytest.approx(float(r_xform.kpis[0].value), abs=1e-2)
        assert float(r_orig.kpis[2].value) == pytest.approx(float(r_xform.kpis[2].value), abs=1e-2)
        _assert_strict_json(r_xform.model_dump())
