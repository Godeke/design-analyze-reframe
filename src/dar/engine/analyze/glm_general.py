"""M3 General Linear Models: OLS, Type I/II/III ANOVA/ANCOVA, MANOVA, MixedLM, RLM, QuantReg, WLS."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from dar.engine.analyze._helpers import (
    build_formula_rhs,
    build_treatment_rhs,
    clean_term_name,
    coerce_numeric,
    fmt_num,
    fmt_p,
    holm_adjust,
    levene_check,
    q,
    require_columns,
    shapiro_check,
)
from dar.engine.analyze.datasets import StoredDataset
from dar.engine.analyze.models import (
    AnalysisResult,
    AnalyzeRequest,
    AssumptionCheck,
    DesignBridgeSpec,
    KpiMetric,
    ResultTable,
)


def _coef_plot_data(title: str, terms: list[str], ests: list[float], lows: list[float], highs: list[float], x_label: str = "Estimate (95% CI)") -> dict[str, Any]:
    items = []
    for t, e, lo, hi in zip(terms, ests, lows, highs):
        if t.lower() == "intercept":
            continue
        if math.isfinite(e) and math.isfinite(lo) and math.isfinite(hi):
            items.append({"label": t, "estimate": round(e, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    return {
        "type": "coefficients",
        "title": title,
        "x_label": x_label,
        "ref_line": 0.0,
        "terms": items[:30],
    }


def _games_howell(sub: pd.DataFrame, outcome: str, group_var: str, alpha: float = 0.05) -> ResultTable:
    """Exact Games-Howell unequal-variance pairwise post-hoc test using studentized range."""
    groups = [(str(k), g[outcome].to_numpy(dtype=float)) for k, g in sub.groupby(group_var, observed=False)]
    k = len(groups)
    rows: list[list[Any]] = []
    for (g1, x1), (g2, x2) in itertools.combinations(groups, 2):
        n1, n2 = len(x1), len(x2)
        if n1 < 2 or n2 < 2:
            continue
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
        diff = m1 - m2
        se = math.sqrt(v1 / n1 + v2 / n2)
        if se <= 0:
            continue
        t_val = abs(diff) / se
        q_val = t_val * math.sqrt(2.0)
        df_num = (v1 / n1 + v2 / n2) ** 2
        df_den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        df = df_num / df_den if df_den > 0 else float(n1 + n2 - 2)
        p_val = float(stats.studentized_range.sf(q_val, k, df))
        q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df))
        half = (q_crit / math.sqrt(2.0)) * se
        rows.append(
            [
                f"{g1} − {g2}",
                fmt_num(diff, 3),
                fmt_num(se, 3),
                fmt_num(df, 1),
                fmt_num(t_val, 3),
                fmt_p(p_val),
                f"[{diff - half:.3f}, {diff + half:.3f}]",
            ]
        )
    return ResultTable(
        title=f"Games–Howell Post-Hoc Pairwise Comparisons ({group_var})",
        columns=["Contrast", "Mean Diff", "SE", "Welch df", "t", "p (adj)", "95% CI"],
        rows=rows,
        align=["left"] + ["right"] * 6,
        note="Does not assume equal variances across groups (Welch–Satterthwaite df + studentized range distribution).",
    )


def _holm_pairwise(sub: pd.DataFrame, outcome: str, group_var: str) -> ResultTable:
    groups = [(str(k), g[outcome].to_numpy(dtype=float)) for k, g in sub.groupby(group_var, observed=False)]
    pairs: list[tuple[str, str, float, float, float, float]] = []
    raw_ps: list[float] = []
    for (g1, x1), (g2, x2) in itertools.combinations(groups, 2):
        res = stats.ttest_ind(x1, x2, equal_var=False)
        pairs.append((g1, g2, float(np.mean(x1) - np.mean(x2)), float(res.statistic), float(res.df), float(res.pvalue)))
        raw_ps.append(float(res.pvalue))
    adj_ps = holm_adjust(raw_ps)
    rows = [
        [f"{g1} − {g2}", fmt_num(diff, 3), fmt_num(t, 3), fmt_num(df, 1), fmt_p(pr), fmt_p(pa)]
        for (g1, g2, diff, t, df, pr), pa in zip(pairs, adj_ps)
    ]
    return ResultTable(
        title=f"Holm–Bonferroni Pairwise Welch t-Tests ({group_var})",
        columns=["Contrast", "Mean Diff", "t", "df", "p (raw)", "p (Holm)"],
        rows=rows,
        align=["left"] + ["right"] * 5,
    )


def run_ols(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("OLS linear regression requires 'outcome' and at least one predictor.")
    cols = list(dict.fromkeys([req.outcome, *req.predictors]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used <= len(req.predictors) + 2:
        raise ValueError("Insufficient complete observations to estimate OLS regression.")

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions)
    formula = f"{q(req.outcome)} ~ {rhs}"
    fit = smf.ols(formula, data=sub).fit()

    conf = fit.conf_int(alpha=req.alpha)
    exog = np.asarray(fit.model.exog, dtype=float)
    endog_sd = float(np.std(fit.model.endog, ddof=1))

    coef_rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    vif_max = 1.0
    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        t_val = float(fit.tvalues.iloc[idx])
        p_val = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])

        # Standardized beta & VIF for non-intercept columns
        if str(name) == "Intercept":
            std_b = "—"
            vif_str = "—"
        else:
            x_sd = float(np.std(exog[:, idx], ddof=1))
            std_b = fmt_num(est * x_sd / endog_sd, 3) if endog_sd > 0 and x_sd > 0 else "—"
            if exog.shape[1] > 2:
                try:
                    vif = float(variance_inflation_factor(exog, idx))
                    vif_max = max(vif_max, vif)
                    vif_str = fmt_num(vif, 2)
                except Exception:
                    vif_str = "—"
            else:
                vif_str = "1.00"

        coef_rows.append([lbl, fmt_num(est), fmt_num(se), std_b, fmt_num(t_val), fmt_p(p_val), f"[{lo:.3f}, {hi:.3f}]", vif_str])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    # Residual diagnostics
    resid = np.asarray(fit.resid, dtype=float)
    assumptions = [shapiro_check(resid, "Residual Normality (Shapiro–Wilk)")]
    try:
        bp_lm, bp_p, _, _ = het_breuschpagan(resid, exog)
        bp_lm_f, bp_p_f = float(bp_lm), float(bp_p)
        if math.isfinite(bp_lm_f) and math.isfinite(bp_p_f):
            assumptions.append(
                AssumptionCheck(
                    name="Homoscedasticity (Breusch–Pagan)",
                    statistic=f"LM = {bp_lm_f:.3f}",
                    p_value=bp_p_f,
                    status="ok" if bp_p_f >= 0.05 else "warning",
                    detail=(
                        "Constant residual variance assumption appears reasonable."
                        if bp_p_f >= 0.05
                        else "Heteroscedasticity detected (p < .05); consider WLS or Robust Regression (RLM)."
                    ),
                )
            )
    except Exception:
        pass
    if exog.shape[1] > 2:
        assumptions.append(
            AssumptionCheck(
                name="Multicollinearity (Max VIF)",
                statistic=f"Max VIF = {vif_max:.2f}",
                status="ok" if vif_max < 5.0 else "warning",
                detail="No concerning collinearity (VIF < 5)." if vif_max < 5.0 else "Elevated VIF (≥ 5); inspect correlated predictors.",
            )
        )

    r2 = float(fit.rsquared)
    adj_r2 = float(fit.rsquared_adj)
    f_stat = float(fit.fvalue) if fit.fvalue is not None else float("nan")
    f_p = float(fit.f_pvalue) if fit.f_pvalue is not None else float("nan")
    f2_obs = r2 / max(1.0 - r2, 1e-6)

    tables = [
        ResultTable(
            title=f"OLS Linear Regression Coefficients (Outcome: {req.outcome})",
            columns=["Term", "B", "SE", "β (Std.)", "t", "p", "95% CI", "VIF"],
            rows=coef_rows,
            align=["left"] + ["right"] * 7,
            note=f"Model fit: R² = {r2:.3f}, Adjusted R² = {adj_r2:.3f}, F({int(fit.df_model)}, {int(fit.df_resid)}) = {f_stat:.2f}, p {fmt_p(f_p)}, AIC = {fit.aic:.1f}, BIC = {fit.bic:.1f}.",
        )
    ]
    kpis = [
        KpiMetric(label="R² / Adj. R²", value=f"{r2:.3f}", sub=f"Adjusted R² = {adj_r2:.3f}"),
        KpiMetric(label="Omnibus F", value=f"{f_stat:.2f}", sub=f"df=({int(fit.df_model)}, {int(fit.df_resid)}), p {fmt_p(f_p)}"),
        KpiMetric(label="Cohen's f²", value=f"{f2_obs:.3f}", sub=f"RMSE = {math.sqrt(float(fit.mse_resid)):.3f}"),
        KpiMetric(label="AIC / BIC", value=f"{fit.aic:.1f}", sub=f"BIC = {fit.bic:.1f} · N = {n_used}"),
    ]
    narrative = (
        f"An ordinary least squares regression predicted {req.outcome} from {', '.join(req.predictors)} (N = {n_used}). "
        f"The model explained {r2 * 100:.1f}% of the variance (R² = {r2:.3f}, Adjusted R² = {adj_r2:.3f}), "
        f"F({int(fit.df_model)}, {int(fit.df_resid)}) = {f_stat:.2f}, p {('= ' + fmt_p(f_p)) if f_p >= 0.001 else fmt_p(f_p)}, "
        f"Cohen's f² = {f2_obs:.3f}."
    )
    bridge = DesignBridgeSpec(
        test_family="regression_linear",
        total_n=n_used,
        effect_size=round(min(max(f2_obs, 0.02), 5.0), 3),
        effect_label=f"Observed f² = {f2_obs:.3f}",
        extra_params={"num_predictors": max(1, int(fit.df_model)), "tested_predictors": max(1, int(fit.df_model))},
    )
    return AnalysisResult(
        analysis_type="ols",
        analysis_label="Ordinary Least Squares (OLS) Regression",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data=_coef_plot_data(f"OLS Regression Estimates: {req.outcome}", terms_clean, ests, lows, highs),
        design_bridge=bridge,
    )


def run_anova_ancova(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    factors = list(req.categorical_predictors)
    if req.group_var and req.group_var not in factors:
        factors.insert(0, req.group_var)
    covariates = [c for c in req.covariates if c not in factors]
    if not req.outcome or not factors:
        raise ValueError("ANOVA / ANCOVA requires 'outcome' and at least one grouping factor.")

    all_preds = factors + covariates
    cols = list(dict.fromkeys([req.outcome, *all_preds]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    for cov in covariates:
        sub[cov] = coerce_numeric(sub[cov], cov)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used < 4:
        raise ValueError("Insufficient complete observations for ANOVA/ANCOVA.")

    # Use Sum contrasts for exact SPSS Type III sums of squares!
    factor_terms = [f"C({q(f)}, Sum)" for f in factors]
    if req.include_interactions and len(factor_terms) >= 2:
        factor_rhs = " * ".join(factor_terms)
    else:
        factor_rhs = " + ".join(factor_terms)
    cov_rhs = " + ".join(q(c) for c in covariates)
    rhs = f"{factor_rhs} + {cov_rhs}" if cov_rhs else factor_rhs
    formula = f"{q(req.outcome)} ~ {rhs}"

    fit = smf.ols(formula, data=sub).fit()
    aov = anova_lm(fit, typ=req.ss_type)

    ss_resid = float(aov.loc["Residual", "sum_sq"])
    df_resid = float(aov.loc["Residual", "df"])
    ms_resid = ss_resid / df_resid if df_resid > 0 else float("nan")
    ss_total = float(aov["sum_sq"].drop(index=["Intercept"], errors="ignore").sum())

    aov_rows: list[list[Any]] = []
    primary_eta2 = 0.0
    primary_f = float("nan")
    primary_p = float("nan")
    primary_df1 = 1
    primary_term_name = factors[0]

    for term, row in aov.iterrows():
        t_str = str(term)
        if t_str == "Intercept":
            continue
        ss = float(row["sum_sq"])
        df = float(row["df"])
        ms = ss / df if df > 0 else float("nan")
        f_val = float(row["F"]) if "F" in row and pd.notna(row["F"]) else None
        p_val = float(row["PR(>F)"]) if "PR(>F)" in row and pd.notna(row["PR(>F)"]) else None
        if t_str == "Residual":
            eta_p2_str, omega2_str = "—", "—"
        else:
            eta_p2 = ss / (ss + ss_resid) if (ss + ss_resid) > 0 else 0.0
            omega2 = max(0.0, (ss - df * ms_resid) / (ss_total + ms_resid)) if (ss_total + ms_resid) > 0 else 0.0
            eta_p2_str = fmt_num(eta_p2, 3)
            omega2_str = fmt_num(omega2, 3)
            if primary_eta2 == 0.0 and factors[0] in t_str:
                primary_eta2 = eta_p2
                primary_f = f_val if f_val is not None else float("nan")
                primary_p = p_val if p_val is not None else float("nan")
                primary_df1 = int(df)
                primary_term_name = clean_term_name(t_str)

        aov_rows.append(
            [
                clean_term_name(t_str),
                fmt_num(ss, 2),
                int(df),
                fmt_num(ms, 2),
                fmt_num(f_val, 3),
                fmt_p(p_val),
                eta_p2_str,
                omega2_str,
            ]
        )

    tables: list[ResultTable] = [
        ResultTable(
            title=f"{'ANCOVA' if covariates else 'ANOVA'} Summary Table (Type {req.ss_type} Sums of Squares)",
            columns=["Source", "SS", "df", "MS", "F", "p", "Partial η²", "ω²"],
            rows=aov_rows,
            align=["left"] + ["right"] * 7,
            note=f"Type {req.ss_type} sums of squares with sum-to-zero contrasts (matching SPSS GLM defaults). R² = {fit.rsquared:.3f}, Adj. R² = {fit.rsquared_adj:.3f}.",
        )
    ]

    # Group means, post-hoc comparisons, and plot panels across ALL selected grouping factors
    factor_panels: list[dict[str, Any]] = []
    for fac in factors:
        fac_groups: list[dict[str, Any]] = []
        for name, g in sub.groupby(fac, observed=False):
            arr = g[req.outcome].to_numpy(dtype=float)
            m = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ci_h = float(stats.t.ppf(0.975, len(arr) - 1) * sd / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            fac_groups.append(
                {
                    "label": str(name),
                    "mean": round(m, 4),
                    "ci_low": round(m - ci_h, 4),
                    "ci_high": round(m + ci_h, 4),
                    "n": len(arr),
                }
            )
        factor_panels.append({"variable": f"{req.outcome} by {fac}", "groups": fac_groups})

        if req.posthoc != "none" and len(fac_groups) >= 2:
            if req.posthoc == "tukey":
                tk = pairwise_tukeyhsd(endog=sub[req.outcome].to_numpy(dtype=float), groups=sub[fac].astype(str), alpha=req.alpha)
                tk_rows = [
                    [f"{r[0]} − {r[1]}", fmt_num(float(r[2]), 3), fmt_p(float(r[3])), f"[{float(r[4]):.3f}, {float(r[5]):.3f}]", "Yes" if bool(r[6]) else "No"]
                    for r in tk._results_table.data[1:]
                ]
                tables.append(
                    ResultTable(
                        title=f"Tukey HSD Post-Hoc Comparisons ({fac})",
                        columns=["Contrast", "Mean Diff", "p (adj)", "95% CI", "Reject H₀"],
                        rows=tk_rows,
                        align=["left", "right", "right", "right", "right"],
                    )
                )
            elif req.posthoc == "games_howell":
                tables.append(_games_howell(sub, req.outcome, fac, alpha=req.alpha))
            elif req.posthoc == "holm":
                tables.append(_holm_pairwise(sub, req.outcome, fac))

    # Levene's homogeneity test across full factorial cells (matching SPSS GLM)
    cell_arrays = [g[req.outcome].to_numpy(dtype=float) for _, g in sub.groupby(factors if len(factors) > 1 else factors[0], observed=False)]
    levene_scope = " × ".join(factors)
    assumptions = [
        levene_check(cell_arrays, f"Homogeneity of Variance ({levene_scope} cells, Levene)"),
        shapiro_check(np.asarray(fit.resid, dtype=float), "Residual Normality (Shapiro–Wilk)"),
    ]

    cohens_f = math.sqrt(primary_eta2 / max(1.0 - primary_eta2, 1e-6))
    label = "ANCOVA" if covariates else ("Factorial ANOVA" if len(factors) > 1 else "One-Way ANOVA")
    kpis = [
        KpiMetric(label=f"F ({primary_term_name})", value=f"{primary_f:.2f}", sub=f"df = ({primary_df1}, {int(df_resid)})"),
        KpiMetric(label="p-value", value=fmt_p(primary_p), sub=f"Type {req.ss_type} SS"),
        KpiMetric(label="Partial η²", value=f"{primary_eta2:.3f}", sub=f"Cohen's f = {cohens_f:.3f}"),
        KpiMetric(label="Model R²", value=f"{fit.rsquared:.3f}", sub=f"N = {n_used} · Post-hoc: {req.posthoc}"),
    ]
    narrative = (
        f"A {label} (Type {req.ss_type} sums of squares) tested the effect of {', '.join(factors)}"
        f"{(' controlling for ' + ', '.join(covariates)) if covariates else ''} on {req.outcome} (N = {n_used}). "
        f"The main effect of {primary_term_name} was F({primary_df1}, {int(df_resid)}) = {primary_f:.2f}, "
        f"p {('= ' + fmt_p(primary_p)) if primary_p >= 0.001 else fmt_p(primary_p)}, partial η² = {primary_eta2:.3f} (Cohen's f = {cohens_f:.3f})."
    )
    is_one_way = len(factors) == 1 and not covariates
    bridge = DesignBridgeSpec(
        test_family="anova_one_way" if is_one_way else "anova_factorial",
        total_n=n_used,
        effect_size=round(min(max(cohens_f, 0.05), 3.0), 3),
        effect_label=f"Observed f = {cohens_f:.3f} (η²_p = {primary_eta2:.3f})",
        extra_params={"num_groups": max(2, len(cell_arrays)), "numerator_df": primary_df1},
    )
    if len(factor_panels) == 1:
        plot_data: dict[str, Any] = {
            "type": "group_means",
            "title": f"{req.outcome} by {factors[0]} (Mean ± 95% CI)",
            "y_label": req.outcome,
            "groups": factor_panels[0]["groups"],
        }
    else:
        plot_data = {
            "type": "group_means_multi",
            "title": f"{req.outcome} Group Means (95% CI) Across All Factors",
            "panels": factor_panels[:8],
        }
    return AnalysisResult(
        analysis_type="anova",
        analysis_label=f"{label} (Type {req.ss_type} SS)",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data=plot_data,
        design_bridge=bridge,
    )


def run_manova(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    outcomes = list(req.outcomes)
    predictors = list(req.predictors)
    if req.group_var and req.group_var not in predictors:
        predictors.insert(0, req.group_var)
    if len(outcomes) < 2 or not predictors:
        raise ValueError("MANOVA / MANCOVA requires at least 2 numeric outcomes and at least 1 predictor/factor.")

    cols = list(dict.fromkeys([*outcomes, *predictors]))
    require_columns(ds.df, cols)
    sub = ds.df[cols].copy()
    for y in outcomes:
        sub[y] = coerce_numeric(sub[y], y)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used < len(outcomes) + 5:
        raise ValueError("Insufficient observations for MANOVA.")

    lhs = " + ".join(q(y) for y in outcomes)
    rhs = build_formula_rhs(sub, predictors, req.categorical_predictors, req.include_interactions)
    mv = MANOVA.from_formula(f"{lhs} ~ {rhs}", data=sub)
    mv_res = mv.mv_test()

    mv_rows: list[list[Any]] = []
    pillai_headline = float("nan")
    pillai_f = float("nan")
    pillai_p = float("nan")
    pillai_term = ""

    for term, res_dict in mv_res.results.items():
        if str(term) == "Intercept":
            continue
        stat_df = res_dict["stat"]
        clean_t = clean_term_name(str(term))
        for test_name in ("Pillai's trace", "Wilks' lambda", "Hotelling-Lawley trace", "Roy's greatest root"):
            if test_name not in stat_df.index:
                continue
            r = stat_df.loc[test_name]
            val = float(r["Value"])
            f_v = float(r["F Value"])
            num_df = float(r["Num DF"])
            den_df = float(r["Den DF"])
            p_v = float(r["Pr > F"])
            mv_rows.append([clean_t, test_name, fmt_num(val, 4), fmt_num(f_v, 3), fmt_num(num_df, 1), fmt_num(den_df, 1), fmt_p(p_v)])
            if test_name == "Pillai's trace" and not pillai_term:
                pillai_headline, pillai_f, pillai_p, pillai_term = val, f_v, p_v, clean_t

    # Univariate follow-up summaries for each outcome
    uni_rows: list[list[Any]] = []
    for y in outcomes:
        u_fit = smf.ols(f"{q(y)} ~ {rhs}", data=sub).fit()
        uni_rows.append(
            [
                y,
                fmt_num(float(u_fit.rsquared), 3),
                fmt_num(float(u_fit.rsquared_adj), 3),
                fmt_num(float(u_fit.fvalue), 2),
                f"({int(u_fit.df_model)}, {int(u_fit.df_resid)})",
                fmt_p(float(u_fit.f_pvalue)),
            ]
        )

    tables = [
        ResultTable(
            title=f"Multivariate Tests (MANOVA / MANCOVA: {', '.join(outcomes)})",
            columns=["Effect", "Statistic", "Value", "Approx. F", "Num df", "Den df", "p"],
            rows=mv_rows,
            align=["left", "left", "right", "right", "right", "right", "right"],
            note="Pillai's trace is the most robust multivariate criterion under departures from homogeneity of covariance matrices.",
        ),
        ResultTable(
            title="Univariate Follow-Up Model Summaries",
            columns=["Outcome", "R²", "Adj. R²", "Model F", "df", "p"],
            rows=uni_rows,
            align=["left", "right", "right", "right", "right", "right"],
        ),
    ]
    kpis = [
        KpiMetric(label=f"Pillai's Trace ({pillai_term})", value=f"{pillai_headline:.3f}", sub=f"F = {pillai_f:.2f}"),
        KpiMetric(label="Multivariate p", value=fmt_p(pillai_p), sub="Pillai's trace criterion"),
        KpiMetric(label="Outcomes (p)", value=str(len(outcomes)), sub=", ".join(outcomes[:3])),
        KpiMetric(label="Complete Cases", value=str(n_used), sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"A multivariate analysis of variance (MANOVA) examined the joint effect of {', '.join(predictors)} on "
        f"{', '.join(outcomes)} (N = {n_used}). Using Pillai's trace, the multivariate effect of {pillai_term} was "
        f"V = {pillai_headline:.3f}, F = {pillai_f:.2f}, p {('= ' + fmt_p(pillai_p)) if pillai_p >= 0.001 else fmt_p(pillai_p)}."
    )
    return AnalysisResult(
        analysis_type="manova",
        analysis_label="Multivariate ANOVA / MANCOVA",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
    )


def run_mixed_lm(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors or not req.cluster_var:
        raise ValueError("Linear Mixed-Effects Model (MixedLM) requires 'outcome', 'predictors', and 'cluster_var'.")
    cols = list(dict.fromkeys([req.outcome, req.cluster_var, *req.predictors, *([req.random_slope_var] if req.random_slope_var else [])]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    if req.random_slope_var:
        sub[req.random_slope_var] = coerce_numeric(sub[req.random_slope_var], req.random_slope_var)
    sub = sub.dropna()
    n_used = len(sub)
    n_clusters = int(sub[req.cluster_var].nunique())
    if n_clusters < 3:
        raise ValueError("MixedLM requires at least 3 distinct clusters/subjects.")

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions)
    formula = f"{q(req.outcome)} ~ {rhs}"
    re_formula = f"~{q(req.random_slope_var)}" if req.random_slope_var else "~1"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.mixedlm(formula, data=sub, groups=sub[req.cluster_var], re_formula=re_formula)
        fit = model.fit(reml=True, method="lbfgs")

    fe_names = list(fit.fe_params.index)
    conf = fit.conf_int(alpha=req.alpha)
    fe_rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for name in fe_names:
        lbl = clean_term_name(str(name))
        est = float(fit.fe_params[name])
        se = float(fit.bse_fe[name])
        z_v = float(fit.tvalues[name])
        p_v = float(fit.pvalues[name])
        lo, hi = float(conf.loc[name, 0]), float(conf.loc[name, 1])
        fe_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), f"[{lo:.3f}, {hi:.3f}]"])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    # Random effects variance components & ICC
    cov_re = np.asarray(fit.cov_re, dtype=float)
    var_intercept = float(cov_re[0, 0]) if cov_re.size > 0 else 0.0
    var_resid = float(fit.scale)
    icc = var_intercept / (var_intercept + var_resid) if (var_intercept + var_resid) > 0 else 0.0

    re_rows = [
        [f"{req.cluster_var} (Random Intercept)", fmt_num(var_intercept, 4), fmt_num(math.sqrt(max(var_intercept, 0.0)), 4)],
    ]
    if req.random_slope_var and cov_re.shape[0] >= 2:
        var_slope = float(cov_re[1, 1])
        re_rows.append([f"{req.random_slope_var} (Random Slope)", fmt_num(var_slope, 4), fmt_num(math.sqrt(max(var_slope, 0.0)), 4)])
    re_rows.append(["Residual (Within-Cluster)", fmt_num(var_resid, 4), fmt_num(math.sqrt(max(var_resid, 0.0)), 4)])

    tables = [
        ResultTable(
            title=f"Linear Mixed-Effects Model — Fixed Effects (REML, Outcome: {req.outcome})",
            columns=["Fixed Effect", "Estimate", "SE", "z", "p", "95% CI"],
            rows=fe_rows,
            align=["left"] + ["right"] * 5,
            note=f"Log-Likelihood = {fit.llf:.2f}, Clusters ({req.cluster_var}) = {n_clusters}, Converged = {bool(fit.converged)}.",
        ),
        ResultTable(
            title="Random Effects Variance Components",
            columns=["Component", "Variance", "SD"],
            rows=re_rows,
            align=["left", "right", "right"],
            note=f"Intraclass Correlation Coefficient (ICC) = {icc:.3f} ({icc * 100:.1f}% of variance attributable to {req.cluster_var}).",
        ),
    ]
    kpis = [
        KpiMetric(label="Cluster ICC", value=f"{icc:.3f}", sub=f"{n_clusters} clusters ({req.cluster_var})"),
        KpiMetric(label="Log-Likelihood", value=f"{fit.llf:.1f}", sub="REML estimation"),
        KpiMetric(label="Residual SD (σ)", value=f"{math.sqrt(max(var_resid, 0.0)):.3f}", sub=f"Intercept SD = {math.sqrt(max(var_intercept, 0.0)):.3f}"),
        KpiMetric(label="Observations", value=f"{n_used:,}", sub="Converged" if fit.converged else "Check convergence"),
    ]
    notes = []
    if not fit.converged:
        notes.append("Optimizer reported a convergence warning; consider simplifying the random-slope structure or centering predictors.")
    narrative = (
        f"A linear mixed-effects model (REML) predicted {req.outcome} from {', '.join(req.predictors)} across "
        f"N = {n_used:,} observations nested within {n_clusters} levels of {req.cluster_var}"
        f"{(' with random slopes for ' + req.random_slope_var) if req.random_slope_var else ''}. "
        f"The random-intercept variance was {var_intercept:.3f} (SD = {math.sqrt(max(var_intercept, 0)):.3f}) "
        f"and residual variance was {var_resid:.3f}, yielding an intraclass correlation of ICC = {icc:.3f}."
    )
    return AnalysisResult(
        analysis_type="mixed_lm",
        analysis_label="Linear Mixed-Effects Model (MixedLM)",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        notes=notes,
        narrative=narrative,
        plot_data=_coef_plot_data(f"MixedLM Fixed Effects: {req.outcome}", terms_clean, ests, lows, highs),
    )


def run_robust_lm(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Robust regression (RLM) requires 'outcome' and at least one predictor.")
    cols = list(dict.fromkeys([req.outcome, *req.predictors]))
    require_columns(ds.df, cols)
    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    sub = sub.dropna()
    n_used = len(sub)

    norm_map = {
        "huber": ("Huber's T", sm.robust.norms.HuberT()),
        "tukey": ("Tukey's Biweight", sm.robust.norms.TukeyBiweight()),
        "andrew": ("Andrew's Wave", sm.robust.norms.AndrewWave()),
        "hampel": ("Hampel's 17A", sm.robust.norms.Hampel()),
    }
    norm_label, m_norm = norm_map[req.robust_norm]
    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions)
    formula = f"{q(req.outcome)} ~ {rhs}"

    fit = smf.rlm(formula, data=sub, M=m_norm).fit()
    ols_ref = smf.ols(formula, data=sub).fit()
    conf = fit.conf_int(alpha=req.alpha)

    weights = np.asarray(fit.weights, dtype=float)
    n_downweighted = int(np.sum(weights < 0.80))

    rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        z_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])
        ols_b = float(ols_ref.params.iloc[idx])
        rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), f"[{lo:.3f}, {hi:.3f}]", fmt_num(ols_b)])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    tables = [
        ResultTable(
            title=f"Robust Linear Model ({norm_label} M-Estimator) vs. OLS Benchmark",
            columns=["Term", "Robust B", "SE", "z", "p", "95% CI", "OLS B (Ref)"],
            rows=rows,
            align=["left"] + ["right"] * 6,
            note=f"IRLS scale = {fit.scale:.3f}; {n_downweighted} observation(s) received robust weight < 0.80 (down-weighted as potential outliers).",
        )
    ]
    kpis = [
        KpiMetric(label="M-Estimator", value=norm_label, sub="Iteratively reweighted LS"),
        KpiMetric(label="Down-Weighted Cases", value=str(n_downweighted), sub=f"{n_downweighted / max(n_used, 1) * 100:.1f}% with weight < 0.80"),
        KpiMetric(label="Robust Scale", value=f"{fit.scale:.3f}", sub=f"Min weight = {float(np.min(weights)):.3f}"),
        KpiMetric(label="Sample Size", value=f"{n_used:,}", sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"A robust linear regression using {norm_label} M-estimation predicted {req.outcome} from "
        f"{', '.join(req.predictors)} (N = {n_used}). {n_downweighted} observation(s) were down-weighted "
        f"(weight < 0.80) to mitigate outlier leverage relative to standard OLS."
    )
    return AnalysisResult(
        analysis_type="robust_lm",
        analysis_label=f"Robust Linear Regression ({norm_label})",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(f"Robust ({norm_label}) Estimates: {req.outcome}", terms_clean, ests, lows, highs),
    )


def run_quantile_reg(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Quantile regression requires 'outcome' and at least one predictor.")
    taus = [tau for tau in req.quantiles if 0.01 <= tau <= 0.99]
    if not taus:
        taus = [0.25, 0.50, 0.75]

    cols = list(dict.fromkeys([req.outcome, *req.predictors]))
    require_columns(ds.df, cols)
    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    sub = sub.dropna()
    n_used = len(sub)

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions)
    formula = f"{q(req.outcome)} ~ {rhs}"
    mod = smf.quantreg(formula, data=sub)

    rows: list[list[Any]] = []
    med_terms, med_ests, med_lows, med_highs = [], [], [], []
    median_pr2 = float("nan")
    primary_tau = 0.50 if 0.50 in taus else taus[len(taus) // 2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tau in taus:
            fit = mod.fit(q=tau, max_iter=2000)
            conf = fit.conf_int(alpha=req.alpha)
            if abs(tau - primary_tau) < 1e-6:
                median_pr2 = float(fit.prsquared)
            for idx, name in enumerate(fit.params.index):
                lbl = clean_term_name(str(name))
                est = float(fit.params.iloc[idx])
                se = float(fit.bse.iloc[idx])
                t_v = float(fit.tvalues.iloc[idx])
                p_v = float(fit.pvalues.iloc[idx])
                lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])
                rows.append([f"τ = {tau:.2f}", lbl, fmt_num(est), fmt_num(se), fmt_num(t_v), fmt_p(p_v), f"[{lo:.3f}, {hi:.3f}]", fmt_num(float(fit.prsquared), 3)])
                if abs(tau - primary_tau) < 1e-6:
                    med_terms.append(lbl)
                    med_ests.append(est)
                    med_lows.append(lo)
                    med_highs.append(hi)

    tables = [
        ResultTable(
            title=f"Quantile Regression Across Conditional Quantiles ({req.outcome})",
            columns=["Quantile (τ)", "Term", "Estimate", "SE", "t", "p", "95% CI", "Pseudo R²"],
            rows=rows,
            align=["left", "left"] + ["right"] * 6,
            note="Estimates conditional quantiles without assuming Gaussian errors or homoscedasticity.",
        )
    ]
    kpis = [
        KpiMetric(label="Quantiles Modeled", value=", ".join(f"{t:.2f}" for t in taus), sub=f"Primary τ = {primary_tau:.2f}"),
        KpiMetric(label=f"Pseudo R² (τ={primary_tau:.2f})", value=f"{median_pr2:.3f}", sub="Koenker–Machado R¹"),
        KpiMetric(label="Sample Size", value=f"{n_used:,}", sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"Quantile regression modeled the {', '.join(f'{int(t * 100)}th' for t in taus)} conditional percentiles "
        f"of {req.outcome} as a function of {', '.join(req.predictors)} (N = {n_used}). At τ = {primary_tau:.2f}, "
        f"pseudo-R² = {median_pr2:.3f}."
    )
    return AnalysisResult(
        analysis_type="quantile_reg",
        analysis_label="Quantile Regression (QuantReg)",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(f"Quantile Regression (τ = {primary_tau:.2f}): {req.outcome}", med_terms, med_ests, med_lows, med_highs),
    )


def run_wls(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Weighted Least Squares (WLS) requires 'outcome' and at least one predictor.")
    cols = list(dict.fromkeys([req.outcome, *req.predictors, *([req.weight_var] if req.weight_var else [])]))
    require_columns(ds.df, cols)
    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    if req.weight_var:
        sub[req.weight_var] = coerce_numeric(sub[req.weight_var], req.weight_var)
    sub = sub.dropna()
    n_used = len(sub)

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions)
    formula = f"{q(req.outcome)} ~ {rhs}"

    if req.weight_var:
        weights = sub[req.weight_var].to_numpy(dtype=float)
        if np.any(weights <= 0):
            raise ValueError(f"Weight variable '{req.weight_var}' must be strictly positive.")
        weight_desc = f"User weights ({req.weight_var})"
    else:
        # Automatic two-stage feasible WLS: estimate variance function from log(e^2) ~ X
        ols_stage1 = smf.ols(formula, data=sub).fit()
        log_e2 = np.log(np.maximum(np.asarray(ols_stage1.resid, dtype=float) ** 2, 1e-8))
        var_fit = sm.OLS(log_e2, ols_stage1.model.exog).fit()
        weights = 1.0 / np.exp(var_fit.fittedvalues)
        weight_desc = "Feasible GLS (inverse modeled residual variance)"

    fit = smf.wls(formula, data=sub, weights=weights).fit()
    conf = fit.conf_int(alpha=req.alpha)
    rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        t_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])
        rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(t_v), fmt_p(p_v), f"[{lo:.3f}, {hi:.3f}]"])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    tables = [
        ResultTable(
            title=f"Weighted Least Squares (WLS) Regression ({req.outcome})",
            columns=["Term", "B", "SE", "t", "p", "95% CI"],
            rows=rows,
            align=["left"] + ["right"] * 5,
            note=f"Weighting: {weight_desc}. Weighted R² = {fit.rsquared:.3f}, F({int(fit.df_model)}, {int(fit.df_resid)}) = {fit.fvalue:.2f}, p {fmt_p(float(fit.f_pvalue))}.",
        )
    ]
    kpis = [
        KpiMetric(label="Weighted R²", value=f"{fit.rsquared:.3f}", sub=f"Adj. R² = {fit.rsquared_adj:.3f}"),
        KpiMetric(label="Model F", value=f"{fit.fvalue:.2f}", sub=f"p {fmt_p(float(fit.f_pvalue))}"),
        KpiMetric(label="Weight Scheme", value="Custom" if req.weight_var else "FGLS", sub=weight_desc),
        KpiMetric(label="Sample Size", value=f"{n_used:,}", sub=f"AIC = {fit.aic:.1f}"),
    ]
    narrative = (
        f"A weighted least squares (WLS) regression ({weight_desc}) predicted {req.outcome} from "
        f"{', '.join(req.predictors)} (N = {n_used}), explaining {fit.rsquared * 100:.1f}% of weighted variance "
        f"(F({int(fit.df_model)}, {int(fit.df_resid)}) = {fit.fvalue:.2f}, p {('= ' + fmt_p(float(fit.f_pvalue))) if float(fit.f_pvalue) >= 0.001 else fmt_p(float(fit.f_pvalue))})."
    )
    return AnalysisResult(
        analysis_type="wls",
        analysis_label="Weighted Least Squares (WLS / FGLS)",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(f"WLS Coefficient Estimates: {req.outcome}", terms_clean, ests, lows, highs),
    )
