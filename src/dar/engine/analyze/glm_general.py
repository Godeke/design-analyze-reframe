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
    fmt_ci,
    fmt_num,
    fmt_p,
    format_level_label,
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


def _regression_diag_plot(
    title: str,
    fitted: np.ndarray,
    resid: np.ndarray,
    cooks_d: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Build Residuals vs. Fitted + Normal Q-Q diagnostic payload with high Cook's D highlighting."""
    f_arr = np.asarray(fitted, dtype=float)
    r_arr = np.asarray(resid, dtype=float)
    mask = np.isfinite(f_arr) & np.isfinite(r_arr)
    f_arr, r_arr = f_arr[mask], r_arr[mask]
    n = len(f_arr)
    if n < 4:
        return None
    r_sd = float(np.std(r_arr, ddof=1))
    std_r = (r_arr - float(np.mean(r_arr))) / r_sd if r_sd > 0 else np.zeros_like(r_arr)

    infl_mask = np.zeros(n, dtype=bool)
    if cooks_d is not None:
        c_arr = np.asarray(cooks_d, dtype=float)[mask]
        thresh = 4.0 / max(n, 1)
        infl_mask = np.isfinite(c_arr) & (c_arr > thresh)

    # Cap plotted points at 400 while always keeping influential points
    if n > 400:
        infl_idx = np.where(infl_mask)[0]
        other_idx = np.where(~infl_mask)[0]
        keep_n = max(1, 400 - len(infl_idx))
        sampled = other_idx[np.linspace(0, len(other_idx) - 1, min(len(other_idx), keep_n), dtype=int)]
        keep = np.sort(np.concatenate([infl_idx, sampled]))
    else:
        keep = np.arange(n)

    kept_infl = [int(i) for i, orig_i in enumerate(keep) if infl_mask[orig_i]]
    return {
        "type": "regression_diagnostics",
        "title": title,
        "fitted": [round(float(f_arr[i]), 4) for i in keep],
        "resid": [round(float(r_arr[i]), 4) for i in keep],
        "std_resid": [round(float(std_r[i]), 4) for i in keep],
        "influential_idx": kept_infl[:30],
    }


def _interaction_plot_data(
    sub: pd.DataFrame,
    outcome: str,
    fac_x: str,
    fac_line: str,
    value_labels: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build 2-way Factorial ANOVA/ANCOVA cell means ± 95% CI interaction line plot payload."""
    x_raw = sorted(sub[fac_x].dropna().unique().tolist(), key=lambda x: str(x))
    line_raw = sorted(sub[fac_line].dropna().unique().tolist(), key=lambda x: str(x))
    x_labels = [format_level_label(fac_x, lv, value_labels) for lv in x_raw]
    series: list[dict[str, Any]] = []
    for l_val in line_raw:
        means, ci_lo, ci_hi = [], [], []
        for x_val in x_raw:
            arr = sub.loc[(sub[fac_x] == x_val) & (sub[fac_line] == l_val), outcome].to_numpy(dtype=float)
            if len(arr) == 0:
                means.append(float("nan"))
                ci_lo.append(float("nan"))
                ci_hi.append(float("nan"))
            else:
                m = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                ci_h = float(stats.t.ppf(0.975, len(arr) - 1) * sd / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                means.append(round(m, 4))
                ci_lo.append(round(m - ci_h, 4))
                ci_hi.append(round(m + ci_h, 4))
        series.append(
            {
                "name": format_level_label(fac_line, l_val, value_labels),
                "means": means,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
            }
        )
    return {
        "type": "interaction_plot",
        "title": f"Interaction Profile: {outcome} by {fac_x} × {fac_line} (Mean ± 95% CI)",
        "x_label": fac_x,
        "y_label": outcome,
        "legend_title": fac_line,
        "x_levels": x_labels,
        "series": series,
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
                fmt_ci(diff - half, diff + half, 3),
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

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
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

        coef_rows.append([lbl, fmt_num(est), fmt_num(se), std_b, fmt_num(t_val), fmt_p(p_val), fmt_ci(lo, hi), vif_str])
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
            note=f"Model fit: R² = {fmt_num(r2, 3)}, Adjusted R² = {fmt_num(adj_r2, 3)}, F({int(fit.df_model)}, {int(fit.df_resid)}) = {fmt_num(f_stat, 2)}, p {fmt_p(f_p)}, AIC = {fmt_num(float(fit.aic), 1)}, BIC = {fmt_num(float(fit.bic), 1)}.",
        )
    ]
    kpis = [
        KpiMetric(label="R² / Adj. R²", value=fmt_num(r2, 3), sub=f"Adjusted R² = {fmt_num(adj_r2, 3)}"),
        KpiMetric(label="Omnibus F", value=fmt_num(f_stat, 2), sub=f"df=({int(fit.df_model)}, {int(fit.df_resid)}), p {fmt_p(f_p)}"),
        KpiMetric(label="Cohen's f²", value=fmt_num(f2_obs, 3), sub=f"RMSE = {fmt_num(math.sqrt(max(float(fit.mse_resid), 0.0)), 3)}"),
        KpiMetric(label="AIC / BIC", value=fmt_num(float(fit.aic), 1), sub=f"BIC = {fmt_num(float(fit.bic), 1)} · N = {n_used}"),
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
    cooks_d = None
    try:
        cooks_d = fit.get_influence().cooks_distance[0]
    except Exception:
        pass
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
        diagnostic_plot_data=_regression_diag_plot(
            f"OLS Residual Diagnostics: {req.outcome}",
            np.asarray(fit.fittedvalues, dtype=float),
            resid,
            cooks_d=cooks_d,
        ),
        design_bridge=bridge,
    )


def run_anova_ancova(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    factors = list(dict.fromkeys(req.categorical_predictors))
    if req.group_var and req.group_var not in factors:
        factors.insert(0, req.group_var)
    blocking = [b for b in dict.fromkeys(req.blocking_factors) if b not in factors and b != req.outcome]
    covariates = [c for c in dict.fromkeys(req.covariates) if c not in factors and c not in blocking and c != req.outcome]
    if not req.outcome or not factors:
        raise ValueError("ANOVA / ANCOVA requires 'outcome' and at least one grouping factor.")

    all_preds = factors + blocking + covariates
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

    # Use Sum contrasts for exact SPSS Type III sums of squares.
    # Blocking factors are ALWAYS entered additively (never crossed into interactions)
    # to prevent 0-df saturation on RCBD / Latin Square designs (Reynolds, 2026).
    factor_terms = [f"C({q(f)}, Sum)" for f in factors]
    if req.include_interactions and len(factor_terms) >= 2:
        factor_rhs = " * ".join(factor_terms)
    else:
        factor_rhs = " + ".join(factor_terms)
    rhs_parts = [factor_rhs]
    if blocking:
        rhs_parts.append(" + ".join(f"C({q(b)}, Sum)" for b in blocking))
    if covariates:
        rhs_parts.append(" + ".join(q(c) for c in covariates))
    rhs = " + ".join(rhs_parts)
    formula = f"{q(req.outcome)} ~ {rhs}"

    fit = smf.ols(formula, data=sub).fit()
    if float(fit.df_resid) < 1.0:
        raise ValueError(
            "Model has 0 residual degrees of freedom (saturated design). "
            "Disable factor interactions, assign nuisance controls to Blocking Factor(s) (additive), or collect additional replicates."
        )
    aov = anova_lm(fit, typ=req.ss_type)

    ss_resid = float(aov.loc["Residual", "sum_sq"])
    df_resid = float(aov.loc["Residual", "df"])
    ms_resid = ss_resid / df_resid if df_resid > 0 else float("nan")
    ss_total = float(aov["sum_sq"].drop(index=["Intercept"], errors="ignore").sum())

    blocking_set = set(blocking)
    aov_rows: list[list[Any]] = []
    primary_found = False
    primary_eta2 = 0.0
    primary_f = float("nan")
    primary_p = float("nan")
    primary_df1 = 1
    primary_term_name = factors[0]

    ss_blk = 0.0
    df_blk = 0.0
    df_trt = 0.0

    for term, row in aov.iterrows():
        t_str = str(term)
        if t_str == "Intercept":
            continue
        cleaned = clean_term_name(t_str)
        is_block_row = cleaned in blocking_set
        ss = float(row["sum_sq"])
        df = float(row["df"])
        ms = ss / df if df > 0 else float("nan")
        f_val = float(row["F"]) if "F" in row and pd.notna(row["F"]) else None
        p_val = float(row["PR(>F)"]) if "PR(>F)" in row and pd.notna(row["PR(>F)"]) else None
        if t_str == "Residual":
            eta_p2_str, omega2_str = "—", "—"
        else:
            if is_block_row:
                ss_blk += ss
                df_blk += df
            else:
                df_trt += df
            eta_p2 = ss / (ss + ss_resid) if (ss + ss_resid) > 0 else 0.0
            omega2 = max(0.0, (ss - df * ms_resid) / (ss_total + ms_resid)) if (ss_total + ms_resid) > 0 else 0.0
            eta_p2_str = fmt_num(eta_p2, 3)
            omega2_str = fmt_num(omega2, 3)
            if not primary_found and not is_block_row and (cleaned == factors[0] or factors[0] in t_str):
                primary_found = True
                primary_eta2 = eta_p2
                primary_f = f_val if f_val is not None else float("nan")
                primary_p = p_val if p_val is not None else float("nan")
                primary_df1 = int(df)
                primary_term_name = cleaned

        display_source = f"{cleaned} [Block]" if is_block_row else cleaned
        aov_rows.append(
            [
                display_source,
                fmt_num(ss, 2),
                int(df),
                fmt_num(ms, 2),
                fmt_num(f_val, 3),
                fmt_p(p_val),
                eta_p2_str,
                omega2_str,
            ]
        )

    block_note = (
        f" Blocking factor(s) ({', '.join(blocking)}) entered additively without interaction terms."
        if blocking
        else ""
    )
    tables: list[ResultTable] = [
        ResultTable(
            title=f"{'Blocked ' if blocking else ''}{'ANCOVA' if covariates else 'ANOVA'} Summary Table (Type {req.ss_type} Sums of Squares)",
            columns=["Source", "SS", "df", "MS", "F", "p", "Partial η²", "ω²"],
            rows=aov_rows,
            align=["left"] + ["right"] * 7,
            note=f"Type {req.ss_type} sums of squares with sum-to-zero contrasts (matching SPSS GLM defaults).{block_note} R² = {fit.rsquared:.3f}, Adj. R² = {fit.rsquared_adj:.3f}.",
        )
    ]

    # Empirical Blocking Relative Efficiency (Cochran & Cox / Fisher df-adjusted RE vs. unblocked CRD)
    re_raw: float | None = None
    re_fisher: float | None = None
    re_savings_note = ""
    if blocking and df_blk > 0 and df_resid > 0 and math.isfinite(ms_resid) and ms_resid > 0:
        ms_blk = ss_blk / df_blk
        denom_crd = df_blk + df_trt + df_resid
        ms_crd_est = (ss_blk + (df_trt + df_resid) * ms_resid) / denom_crd
        re_raw = ms_crd_est / ms_resid
        df_crd = df_blk + df_resid
        fisher_adj = ((df_resid + 1.0) * (df_crd + 3.0)) / ((df_resid + 3.0) * (df_crd + 1.0))
        re_fisher = re_raw * fisher_adj
        if re_fisher >= 1.0:
            pct_saved = (1.0 - 1.0 / re_fisher) * 100.0
            re_savings_note = f"{pct_saved:.1f}% fewer experimental units needed than an unblocked CRD"
        else:
            pct_loss = (1.0 / max(re_fisher, 1e-6) - 1.0) * 100.0
            re_savings_note = f"{pct_loss:.1f}% efficiency penalty vs. CRD (minimal block variance relative to df cost)"
        tables.append(
            ResultTable(
                title="Blocking Efficiency Summary (Relative Efficiency vs. Unblocked CRD)",
                columns=["Metric", "Estimate"],
                rows=[
                    ["Additive Blocking Factor(s)", ", ".join(blocking)],
                    ["Block Sums of Squares (SS / df / MS)", f"{ss_blk:.2f} / {int(df_blk)} / {ms_blk:.2f}"],
                    ["Blocked Residual Error (MS_error / df_error)", f"{ms_resid:.2f} (df = {int(df_resid)})"],
                    ["Estimated Unblocked CRD Error (MS_CRD / df_CRD)", f"{ms_crd_est:.2f} (df = {int(df_crd)})"],
                    ["Unadjusted Relative Efficiency (RE_raw)", f"{re_raw:.3f}×"],
                    ["Fisher df-Adjusted Relative Efficiency (RE)", f"{re_fisher:.3f}×"],
                    ["Effective Sample-Size Impact", re_savings_note],
                ],
                align=["left", "right"],
                note=(
                    "Cochran & Cox / Fisher df-adjusted Relative Efficiency compares this blocked design against a hypothetical unblocked CRD. "
                    "RE > 1.0 indicates blocking reduced error variance enough to outweigh the loss of residual df (Reynolds, 2026)."
                ),
            )
        )

    # Group means / Covariate-adjusted EMMs, post-hoc comparisons, and plot panels across ALL selected grouping factors
    factor_panels: list[dict[str, Any]] = []
    if covariates:
        # Compute exact covariate-adjusted Estimated Marginal Means (EMMs) evaluated at grand means of covariates
        # and equal weights across all other factor & blocking levels (matching SPSS UNIANOVA / R emmeans).
        import patsy

        design_info = patsy.dmatrix(f"1 + {rhs}", data=sub, return_type="dataframe").design_info
        cov_means = {c: float(sub[c].mean()) for c in covariates}
        cov_b = fit.cov_params().to_numpy(dtype=float)
        beta = fit.params.to_numpy(dtype=float)
        t_crit = float(stats.t.ppf(1.0 - req.alpha / 2.0, max(df_resid, 1.0)))
        all_cat = factors + blocking
        factor_levels = {f: sorted(sub[f].unique().tolist(), key=lambda x: str(x)) for f in all_cat}

        for fac in factors:
            other_factors = [f for f in factors if f != fac]
            # Blocking factors are strictly additive; include them in the grid when small, else average marginally
            grid_extra = list(other_factors) + list(blocking)
            combo_count = 1
            for gf in grid_extra:
                combo_count *= max(1, len(factor_levels[gf]))
            if combo_count <= 2000:
                other_combos = (
                    list(itertools.product(*[factor_levels[of] for of in grid_extra]))
                    if grid_extra
                    else [()]
                )
                grid_cols = grid_extra
            else:
                # Fall back to exact factor combos + first block level, then average additive block levels separately
                other_combos = (
                    list(itertools.product(*[factor_levels[of] for of in other_factors]))
                    if other_factors
                    else [()]
                )
                grid_cols = other_factors

            emm_rows: list[list[Any]] = []
            fac_groups: list[dict[str, Any]] = []
            emm_vecs: list[tuple[str, np.ndarray, float]] = []

            for lv in factor_levels[fac]:
                grid_rows = []
                for combo in other_combos:
                    row_d: dict[str, Any] = {fac: lv, **cov_means}
                    for of, ov in zip(grid_cols, combo):
                        row_d[of] = ov
                    for bf in blocking:
                        if bf not in row_d:
                            row_d[bf] = factor_levels[bf][0]
                    grid_rows.append(row_d)
                grid_df = pd.DataFrame(grid_rows)
                X_grid = np.asarray(patsy.build_design_matrices([design_info], grid_df)[0], dtype=float)
                c_vec = np.mean(X_grid, axis=0)
                if combo_count > 2000 and blocking:
                    # Zero out Sum-coded additive blocking columns (exact marginal average across all block levels)
                    col_names = list(design_info.column_names)
                    for idx, cname in enumerate(col_names):
                        if any(f'Q("{bf}")' in cname for bf in blocking):
                            c_vec[idx] = 0.0
                est = float(c_vec @ beta)
                se = float(math.sqrt(max(float(c_vec @ cov_b @ c_vec), 0.0)))
                lo, hi = est - t_crit * se, est + t_crit * se
                n_lv = int((sub[fac] == lv).sum())
                disp_lbl = format_level_label(fac, lv, ds.value_labels)
                emm_rows.append([disp_lbl, n_lv, fmt_num(est, 3), fmt_num(se, 3), fmt_ci(lo, hi, 3)])
                fac_groups.append(
                    {
                        "label": disp_lbl,
                        "mean": round(est, 4),
                        "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4),
                        "n": n_lv,
                    }
                )
                emm_vecs.append((disp_lbl, c_vec, est))

            cov_at_str = ", ".join(f"{c} = {cov_means[c]:.2f}" for c in covariates)
            tables.append(
                ResultTable(
                    title=f"Estimated Marginal Means (EMMs) for {fac} (Covariate-Adjusted)",
                    columns=[fac, "n", "Adj. Mean", "SE", "95% CI"],
                    rows=emm_rows,
                    align=["left", "right", "right", "right", "right"],
                    note=f"Covariates evaluated at grand means: {cov_at_str}.",
                )
            )
            factor_panels.append({"variable": f"{req.outcome} EMM by {fac}", "groups": fac_groups})

            if req.posthoc != "none" and len(emm_vecs) >= 2:
                # Exact pairwise EMM linear contrasts with Holm adjustment
                pair_info: list[tuple[str, float, float, float, float]] = []
                raw_ps: list[float] = []
                for (l1, c1, m1), (l2, c2, m2) in itertools.combinations(emm_vecs, 2):
                    cdiff = c1 - c2
                    diff = m1 - m2
                    se_d = float(math.sqrt(max(float(cdiff @ cov_b @ cdiff), 0.0)))
                    t_d = diff / se_d if se_d > 0 else 0.0
                    p_d = float(2.0 * stats.t.sf(abs(t_d), max(df_resid, 1.0)))
                    pair_info.append((f"{l1} − {l2}", diff, se_d, t_d, p_d))
                    raw_ps.append(p_d)
                adj_ps = holm_adjust(raw_ps)
                ph_rows = [
                    [
                        lbl,
                        fmt_num(diff, 3),
                        fmt_num(se_d, 3),
                        fmt_num(t_d, 3),
                        fmt_p(pr),
                        fmt_p(pa),
                        fmt_ci(diff - t_crit * se_d, diff + t_crit * se_d, 3),
                    ]
                    for (lbl, diff, se_d, t_d, pr), pa in zip(pair_info, adj_ps)
                ]
                tables.append(
                    ResultTable(
                        title=f"Pairwise EMM Contrasts ({fac}, Covariate-Adjusted, Holm)",
                        columns=["Contrast", "Adj. Diff", "SE", "t", "p (raw)", "p (Holm)", "95% CI (unadj.)"],
                        rows=ph_rows,
                        align=["left"] + ["right"] * 6,
                        note=f"Adjusted pairwise comparisons from the ANCOVA linear model (df = {int(df_resid)}); covariates held at grand means ({cov_at_str}).",
                    )
                )
    else:
        for fac in factors:
            fac_groups = []
            for name, g in sub.groupby(fac, observed=False):
                arr = g[req.outcome].to_numpy(dtype=float)
                m = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                ci_h = float(stats.t.ppf(0.975, len(arr) - 1) * sd / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                disp_lbl = format_level_label(fac, name, ds.value_labels)
                fac_groups.append(
                    {
                        "label": disp_lbl,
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
                        [
                            f"{format_level_label(fac, r[0], ds.value_labels)} − {format_level_label(fac, r[1], ds.value_labels)}",
                            fmt_num(float(r[2]), 3),
                            fmt_p(float(r[3])),
                            fmt_ci(float(r[4]), float(r[5]), 3),
                            "Yes" if bool(r[6]) else "No",
                        ]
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
    if blocking:
        if covariates:
            label = "Blocked ANCOVA"
        elif len(factors) > 1:
            label = "Blocked Factorial ANOVA"
        else:
            label = "Randomized Complete Block ANOVA (RCBD)"
    else:
        label = "ANCOVA" if covariates else ("Factorial ANOVA" if len(factors) > 1 else "One-Way ANOVA")

    kpis = [
        KpiMetric(label=f"F ({primary_term_name})", value=f"{primary_f:.2f}", sub=f"df = ({primary_df1}, {int(df_resid)})"),
        KpiMetric(label="p-value", value=fmt_p(primary_p), sub=f"Type {req.ss_type} SS"),
        KpiMetric(label="Partial η²", value=f"{primary_eta2:.3f}", sub=f"Cohen's f = {cohens_f:.3f}"),
    ]
    if re_fisher is not None:
        kpis.append(
            KpiMetric(
                label="Blocking RE",
                value=f"{re_fisher:.2f}×",
                sub=f"vs. CRD · Model R² = {fit.rsquared:.3f}",
            )
        )
    else:
        kpis.append(
            KpiMetric(label="Model R²", value=f"{fit.rsquared:.3f}", sub=f"N = {n_used} · Post-hoc: {req.posthoc}")
        )

    re_sentence = (
        f" Blocking on {', '.join(blocking)} yielded a Fisher df-adjusted Relative Efficiency of RE = {re_fisher:.2f}× "
        f"compared to an unblocked CRD ({re_savings_note})."
        if re_fisher is not None
        else ""
    )
    narrative = (
        f"A {label} (Type {req.ss_type} sums of squares) tested the effect of {', '.join(factors)}"
        f"{(' with additive blocking factor(s) ' + ', '.join(blocking)) if blocking else ''}"
        f"{(' controlling for ' + ', '.join(covariates)) if covariates else ''} on {req.outcome} (N = {n_used}). "
        f"The main effect of {primary_term_name} was F({primary_df1}, {int(df_resid)}) = {primary_f:.2f}, "
        f"p {('= ' + fmt_p(primary_p)) if primary_p >= 0.001 else fmt_p(primary_p)}, partial η² = {primary_eta2:.3f} (Cohen's f = {cohens_f:.3f})."
        f"{re_sentence}"
    )
    is_one_way = len(factors) == 1 and not covariates and not blocking
    is_rcbd = len(factors) == 1 and len(blocking) == 1 and not covariates
    if is_rcbd:
        obs_rho = round(min(max(1.0 - 1.0 / max(re_raw or 1.0, 1.0), 0.05), 0.90), 2)
        bridge = DesignBridgeSpec(
            test_family="anova_rcbd",
            total_n=n_used,
            effect_size=round(min(max(cohens_f, 0.05), 3.0), 3),
            effect_label=f"Observed f = {cohens_f:.3f} (RE = {re_fisher:.2f}×)" if re_fisher else f"Observed f = {cohens_f:.3f}",
            extra_params={"num_groups": max(2, len(cell_arrays)), "corr_among_measures": obs_rho},
        )
    else:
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

    # Diagnostic / Interaction / Raincloud secondary figure
    diag_plot: dict[str, Any] | None = None
    if len(factors) >= 2 and req.include_interactions:
        diag_plot = _interaction_plot_data(sub, req.outcome, factors[0], factors[1], ds.value_labels)
    elif is_one_way:
        rc_groups = []
        for g_name, g_df in sub.groupby(factors[0], observed=False):
            arr = g_df[req.outcome].to_numpy(dtype=float)
            idx_s = np.linspace(0, len(arr) - 1, min(len(arr), 250), dtype=int) if len(arr) else []
            rc_groups.append(
                {
                    "label": format_level_label(factors[0], g_name, ds.value_labels),
                    "values": [round(float(arr[i]), 4) for i in idx_s],
                    "n": int(len(arr)),
                }
            )
        diag_plot = {
            "type": "raincloud",
            "title": f"Distribution (Raincloud): {req.outcome} by {factors[0]}",
            "y_label": req.outcome,
            "groups": rc_groups,
        }
    else:
        diag_plot = _regression_diag_plot(
            f"{label} Residual Diagnostics: {req.outcome}",
            np.asarray(fit.fittedvalues, dtype=float),
            np.asarray(fit.resid, dtype=float),
        )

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
        diagnostic_plot_data=diag_plot,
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
    uni_bars: list[dict[str, Any]] = []
    for y in outcomes:
        u_fit = smf.ols(f"{q(y)} ~ {rhs}", data=sub).fit()
        r2_u = float(u_fit.rsquared)
        uni_rows.append(
            [
                y,
                fmt_num(r2_u, 3),
                fmt_num(float(u_fit.rsquared_adj), 3),
                fmt_num(float(u_fit.fvalue), 2),
                f"({int(u_fit.df_model)}, {int(u_fit.df_resid)})",
                fmt_p(float(u_fit.f_pvalue)),
            ]
        )
        if math.isfinite(r2_u):
            uni_bars.append({"label": y, "value": round(r2_u, 4)})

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
        KpiMetric(label=f"Pillai's Trace ({pillai_term})", value=fmt_num(pillai_headline, 3), sub=f"F = {fmt_num(pillai_f, 2)}"),
        KpiMetric(label="Multivariate p", value=fmt_p(pillai_p), sub="Pillai's trace criterion"),
        KpiMetric(label="Outcomes (p)", value=str(len(outcomes)), sub=", ".join(outcomes[:3])),
        KpiMetric(label="Complete Cases", value=str(n_used), sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"A multivariate analysis of variance (MANOVA) examined the joint effect of {', '.join(predictors)} on "
        f"{', '.join(outcomes)} (N = {n_used}). Using Pillai's trace, the multivariate effect of {pillai_term} was "
        f"V = {fmt_num(pillai_headline, 3)}, F = {fmt_num(pillai_f, 2)}, p {('= ' + fmt_p(pillai_p)) if math.isfinite(pillai_p) and pillai_p >= 0.001 else fmt_p(pillai_p)}."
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
        plot_data={
            "type": "bar",
            "title": f"MANOVA Univariate Variance Explained (R²) — {', '.join(predictors)}",
            "y_label": "Univariate R²",
            "bars": uni_bars,
            "y_lim": [0.0, 1.0],
        }
        if uni_bars
        else None,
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

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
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
        fe_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_ci(lo, hi)])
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
    total_sd = math.sqrt(max(var_intercept + var_resid, 1e-8))
    non_int_ests = [abs(e) for t, e in zip(terms_clean, ests) if t.lower() != "intercept" and math.isfinite(e)]
    obs_d_cluster = (max(non_int_ests) / total_sd) if non_int_ests else 0.5
    mean_m = max(2, int(round(n_used / max(n_clusters, 1))))
    mixed_bridge = DesignBridgeSpec(
        test_family="cluster_rct",
        total_n=n_used,
        effect_size=round(min(max(obs_d_cluster, 0.10), 2.5), 3),
        effect_label=f"Observed ICC = {icc:.3f}, m ≈ {mean_m}",
        extra_params={"icc": round(min(max(icc, 0.0), 0.90), 3), "cluster_size": mean_m},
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
        diagnostic_plot_data=_regression_diag_plot(
            f"MixedLM Residual Diagnostics: {req.outcome}",
            np.asarray(fit.fittedvalues, dtype=float),
            np.asarray(fit.resid, dtype=float),
        ),
        design_bridge=mixed_bridge,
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
    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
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
        rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_ci(lo, hi), fmt_num(ols_b)])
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

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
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
                rows.append([f"τ = {tau:.2f}", lbl, fmt_num(est), fmt_num(se), fmt_num(t_v), fmt_p(p_v), fmt_ci(lo, hi), fmt_num(float(fit.prsquared), 3)])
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

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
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
        rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(t_v), fmt_p(p_v), fmt_ci(lo, hi)])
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
        diagnostic_plot_data=_regression_diag_plot(
            f"WLS Residual Diagnostics: {req.outcome}",
            np.asarray(fit.fittedvalues, dtype=float),
            np.asarray(fit.resid, dtype=float),
        ),
    )


def _orthonormal_helmert(m: int) -> np.ndarray:
    """Return an (m-1) x m orthonormal contrast matrix orthogonal to the ones vector."""
    mat = np.zeros((m - 1, m), dtype=float)
    for j in range(m - 1):
        mat[j, : j + 1] = 1.0
        mat[j, j + 1] = -(j + 1.0)
        mat[j] /= math.sqrt((j + 1.0) * (j + 2.0))
    return mat


def run_rm_anova(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    """One-way Within-Subjects or Mixed (Between × Within) Repeated-Measures ANOVA."""
    if not req.outcome or not req.cluster_var or not req.time_var:
        raise ValueError(
            "Repeated-Measures ANOVA requires 'outcome', 'cluster_var' (Subject ID), and 'time_var' (Within-Subject Factor)."
        )
    between_var = req.between_var or None
    if between_var in (req.outcome, req.cluster_var, req.time_var):
        between_var = None

    cols = list(dict.fromkeys([req.outcome, req.cluster_var, req.time_var] + ([between_var] if between_var else [])))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    sub = sub.dropna()
    if len(sub) < 4:
        raise ValueError("Insufficient complete observations for Repeated-Measures ANOVA.")

    # Pivot to complete-case Subject x Within-Factor matrix (aggregating duplicate subject-wave cells by mean)
    piv = sub.pivot_table(index=req.cluster_var, columns=req.time_var, values=req.outcome, aggfunc="mean")
    complete_piv = piv.dropna(axis=0, how="any")
    n_subj, m = complete_piv.shape
    if m < 2:
        raise ValueError(f"Within-subject factor '{req.time_var}' must have at least 2 levels (found {m}).")
    if n_subj < 3:
        raise ValueError(f"Repeated-Measures ANOVA requires at least 3 complete subjects across all {m} waves (found {n_subj}).")

    wave_raw = list(complete_piv.columns)
    wave_labels = [format_level_label(req.time_var, w, ds.value_labels) for w in wave_raw]
    Y = complete_piv.to_numpy(dtype=float)

    # Align optional between-subjects grouping factor to complete subjects
    groups_series: pd.Series | None = None
    g_levels: list[Any] = []
    if between_var:
        subj_grp = sub.groupby(req.cluster_var)[between_var].first()
        groups_series = subj_grp.reindex(complete_piv.index)
        g_levels = sorted(groups_series.dropna().unique().tolist(), key=lambda x: str(x))
        if len(g_levels) < 2:
            raise ValueError(f"Between-subjects factor '{between_var}' must have at least 2 levels.")
        if n_subj <= len(g_levels):
            raise ValueError("Number of complete subjects must exceed the number of between-subjects groups.")

    g = len(g_levels) if between_var else 1
    df_subj_err = n_subj - g

    # Compute pooled within-group covariance matrix S (m x m) & average inter-wave correlation
    if between_var and groups_series is not None:
        residuals = np.zeros_like(Y)
        for lv in g_levels:
            mask = (groups_series == lv).to_numpy()
            residuals[mask] = Y[mask] - np.mean(Y[mask], axis=0, keepdims=True)
        S = (residuals.T @ residuals) / max(df_subj_err, 1)
    else:
        centered = Y - np.mean(Y, axis=0, keepdims=True)
        S = (centered.T @ centered) / max(df_subj_err, 1)

    # Sphericity diagnostics: Greenhouse-Geisser, Huynh-Feldt, and Mauchly's W
    helmert_mat = _orthonormal_helmert(m)
    A = helmert_mat @ S @ helmert_mat.T
    tr_A = float(np.trace(A))
    tr_A2 = float(np.trace(A @ A))
    min_eps = 1.0 / (m - 1)
    if tr_A2 > 0:
        eps_gg = float(np.clip((tr_A**2) / ((m - 1) * tr_A2), min_eps, 1.0))
    else:
        eps_gg = 1.0
    hf_denom = (m - 1) * (df_subj_err - (m - 1) * eps_gg)
    if hf_denom > 0:
        eps_hf = float(np.clip((n_subj * (m - 1) * eps_gg - 2.0) / hf_denom, eps_gg, 1.0))
    else:
        eps_hf = 1.0

    mauchly_w = float("nan")
    mauchly_p: float | None = None
    if m >= 3 and tr_A > 0:
        det_A = float(np.linalg.det(A))
        denom_w = (tr_A / (m - 1)) ** (m - 1)
        if det_A > 0 and denom_w > 0:
            mauchly_w = float(np.clip(det_A / denom_w, 1e-12, 1.0))
            p_dim = m - 1
            f_c = (2.0 * p_dim**2 + p_dim + 2.0) / (6.0 * p_dim * max(df_subj_err, 1))
            chi2_m = -(df_subj_err) * (1.0 - f_c) * math.log(mauchly_w)
            df_m = int(p_dim * (p_dim + 1) // 2 - 1)
            if df_m >= 1 and math.isfinite(chi2_m) and chi2_m >= 0:
                mauchly_p = float(stats.chi2.sf(chi2_m, df_m))

    # Average pairwise correlation among repeated measures (for Design bridge)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr_mat = np.corrcoef(Y, rowvar=False)
    off_diag = corr_mat[np.triu_indices(m, k=1)]
    finite_off = off_diag[np.isfinite(off_diag)]
    mean_corr = float(np.clip(np.mean(finite_off), 0.0, 0.95)) if len(finite_off) else 0.5

    # Exact Type III Sums of Squares via orthonormal within-subject contrasts Z = Y @ helmert_mat.T
    Z = Y @ helmert_mat.T  # shape (n_subj, m - 1)
    aov_rows: list[list[Any]] = []

    ss_within = 0.0
    ss_inter = 0.0
    ss_err_within = 0.0

    if between_var and groups_series is not None:
        # Between-subjects effect on subject totals / means (scaled by m)
        subj_means = np.mean(Y, axis=1)
        b_df = pd.DataFrame({"y_mean": subj_means, "grp": groups_series.astype(str).to_numpy()})
        b_fit = smf.ols("y_mean ~ C(grp, Sum)", data=b_df).fit()
        b_aov = anova_lm(b_fit, typ=3)
        ss_between = float(b_aov.loc["C(grp, Sum)", "sum_sq"]) * m
        ss_err_between = float(b_aov.loc["Residual", "sum_sq"]) * m
        df_b = g - 1
        ms_b = ss_between / df_b
        ms_eb = ss_err_between / df_subj_err
        f_b = ms_b / ms_eb if ms_eb > 0 else float("nan")
        p_b = float(stats.f.sf(f_b, df_b, df_subj_err)) if math.isfinite(f_b) else float("nan")
        eta_b = ss_between / (ss_between + ss_err_between) if (ss_between + ss_err_between) > 0 else 0.0

        aov_rows.append(
            [f"Between: {between_var}", fmt_num(ss_between, 2), df_b, fmt_num(ms_b, 2), fmt_num(f_b, 3), fmt_p(p_b), "—", "—", fmt_num(eta_b, 3)]
        )
        aov_rows.append(
            [f"Error ({req.cluster_var})", fmt_num(ss_err_between, 2), df_subj_err, fmt_num(ms_eb, 2), "—", "—", "—", "—", "—"]
        )

        # Within-subjects & interaction across orthonormal contrast columns
        for k in range(m - 1):
            z_df = pd.DataFrame({"z": Z[:, k], "grp": groups_series.astype(str).to_numpy()})
            z_fit = smf.ols("z ~ C(grp, Sum)", data=z_df).fit()
            z_aov = anova_lm(z_fit, typ=3)
            ss_within += float(z_aov.loc["Intercept", "sum_sq"])
            ss_inter += float(z_aov.loc["C(grp, Sum)", "sum_sq"])
            ss_err_within += float(z_aov.loc["Residual", "sum_sq"])
    else:
        for k in range(m - 1):
            z_col = Z[:, k]
            z_mean = float(np.mean(z_col))
            ss_within += n_subj * (z_mean**2)
            ss_err_within += float(np.sum((z_col - z_mean) ** 2))

    df_w = m - 1
    df_ew = df_subj_err * (m - 1)
    ms_w = ss_within / df_w
    ms_ew = ss_err_within / df_ew if df_ew > 0 else float("nan")
    f_w = ms_w / ms_ew if (math.isfinite(ms_ew) and ms_ew > 0) else float("nan")
    p_w = float(stats.f.sf(f_w, df_w, df_ew)) if math.isfinite(f_w) else float("nan")
    p_w_gg = float(stats.f.sf(f_w, df_w * eps_gg, df_ew * eps_gg)) if math.isfinite(f_w) else float("nan")
    p_w_hf = float(stats.f.sf(f_w, df_w * eps_hf, df_ew * eps_hf)) if math.isfinite(f_w) else float("nan")
    eta_w = ss_within / (ss_within + ss_err_within) if (ss_within + ss_err_within) > 0 else 0.0

    aov_rows.append(
        [
            f"Within: {req.time_var}",
            fmt_num(ss_within, 2),
            df_w,
            fmt_num(ms_w, 2),
            fmt_num(f_w, 3),
            fmt_p(p_w),
            fmt_p(p_w_gg),
            fmt_p(p_w_hf),
            fmt_num(eta_w, 3),
        ]
    )

    if between_var:
        df_int = (g - 1) * (m - 1)
        ms_int = ss_inter / df_int
        f_int = ms_int / ms_ew if (math.isfinite(ms_ew) and ms_ew > 0) else float("nan")
        p_int = float(stats.f.sf(f_int, df_int, df_ew)) if math.isfinite(f_int) else float("nan")
        p_int_gg = float(stats.f.sf(f_int, df_int * eps_gg, df_ew * eps_gg)) if math.isfinite(f_int) else float("nan")
        p_int_hf = float(stats.f.sf(f_int, df_int * eps_hf, df_ew * eps_hf)) if math.isfinite(f_int) else float("nan")
        eta_int = ss_inter / (ss_inter + ss_err_within) if (ss_inter + ss_err_within) > 0 else 0.0
        aov_rows.append(
            [
                f"Interaction: {between_var} × {req.time_var}",
                fmt_num(ss_inter, 2),
                df_int,
                fmt_num(ms_int, 2),
                fmt_num(f_int, 3),
                fmt_p(p_int),
                fmt_p(p_int_gg),
                fmt_p(p_int_hf),
                fmt_num(eta_int, 3),
            ]
        )

    aov_rows.append(
        [f"Error ({req.time_var})", fmt_num(ss_err_within, 2), df_ew, fmt_num(ms_ew, 2), "—", "—", "—", "—", "—"]
    )

    # Pairwise within-subject paired t-tests (Holm-adjusted)
    pair_info: list[tuple[str, float, float, float, float]] = []
    raw_ps: list[float] = []
    for i, j in itertools.combinations(range(m), 2):
        diff_arr = Y[:, i] - Y[:, j]
        res_pt = stats.ttest_rel(Y[:, i], Y[:, j])
        pair_info.append(
            (
                f"{wave_labels[i]} − {wave_labels[j]}",
                float(np.mean(diff_arr)),
                float(np.std(diff_arr, ddof=1) / math.sqrt(n_subj)),
                float(res_pt.statistic),
                float(res_pt.pvalue),
            )
        )
        raw_ps.append(float(res_pt.pvalue))
    adj_ps = holm_adjust(raw_ps)
    ph_rows = [
        [lbl, fmt_num(md, 3), fmt_num(se, 3), fmt_num(t_v, 3), fmt_p(pr), fmt_p(pa)]
        for (lbl, md, se, t_v, pr), pa in zip(pair_info, adj_ps)
    ]

    # Wave descriptives & plot data
    wave_groups: list[dict[str, Any]] = []
    for j, w_lbl in enumerate(wave_labels):
        arr = Y[:, j]
        mean_j = float(np.mean(arr))
        sd_j = float(np.std(arr, ddof=1))
        ci_h = float(stats.t.ppf(0.975, n_subj - 1) * sd_j / math.sqrt(n_subj))
        wave_groups.append(
            {
                "label": w_lbl,
                "mean": round(mean_j, 4),
                "ci_low": round(mean_j - ci_h, 4),
                "ci_high": round(mean_j + ci_h, 4),
                "n": n_subj,
            }
        )

    plot_data: dict[str, Any]
    if between_var and groups_series is not None:
        panels: list[dict[str, Any]] = []
        for lv in g_levels:
            mask = (groups_series == lv).to_numpy()
            lv_y = Y[mask]
            lv_lbl = format_level_label(between_var, lv, ds.value_labels)
            lv_groups = []
            for j, w_lbl in enumerate(wave_labels):
                arr = lv_y[:, j]
                m_v = float(np.mean(arr))
                sd_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                ci_h = float(stats.t.ppf(0.975, len(arr) - 1) * sd_v / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                lv_groups.append(
                    {"label": w_lbl, "mean": round(m_v, 4), "ci_low": round(m_v - ci_h, 4), "ci_high": round(m_v + ci_h, 4), "n": int(len(arr))}
                )
            panels.append({"variable": f"{between_var}: {lv_lbl}", "groups": lv_groups})
        plot_data = {
            "type": "group_means_multi",
            "title": f"Repeated-Measures Profile: {req.outcome} across {req.time_var} by {between_var}",
            "panels": panels[:8],
        }
    else:
        plot_data = {
            "type": "group_means",
            "title": f"Repeated-Measures Means (95% CI): {req.outcome} across {req.time_var}",
            "y_label": req.outcome,
            "groups": wave_groups,
        }

    assumptions: list[AssumptionCheck] = []
    if m >= 3 and math.isfinite(mauchly_w):
        sph_ok = mauchly_p is None or mauchly_p >= 0.05
        assumptions.append(
            AssumptionCheck(
                name="Sphericity (Mauchly's W)",
                statistic=f"W = {mauchly_w:.4f} (ε_GG = {eps_gg:.3f}, ε_HF = {eps_hf:.3f})",
                p_value=mauchly_p,
                status="ok" if sph_ok else "warning",
                detail=(
                    "Sphericity assumption appears tenable."
                    if sph_ok
                    else "Sphericity violated (p < .05); report Greenhouse–Geisser (p_GG) or Huynh–Feldt (p_HF) corrected p-values."
                ),
            )
        )
    else:
        assumptions.append(
            AssumptionCheck(
                name="Sphericity",
                statistic="ε = 1.000 (2 levels)",
                status="ok",
                detail="Sphericity is automatically satisfied when a within-subjects factor has 2 levels.",
            )
        )

    cohens_f = math.sqrt(eta_w / max(1.0 - eta_w, 1e-6))
    tables = [
        ResultTable(
            title=f"{'Mixed ' if between_var else ''}Repeated-Measures ANOVA Summary ({req.outcome})",
            columns=["Source", "SS", "df", "MS", "F", "p", "p (GG)", "p (HF)", "Partial η²"],
            rows=aov_rows,
            align=["left"] + ["right"] * 8,
            note=f"Complete subjects N = {n_subj} across m = {m} waves of {req.time_var}. Greenhouse–Geisser ε = {eps_gg:.3f}, Huynh–Feldt ε = {eps_hf:.3f}.",
        ),
        ResultTable(
            title=f"Pairwise Within-Subject Comparisons ({req.time_var}, Holm-Adjusted)",
            columns=["Contrast", "Mean Diff", "SE", "t", "p (raw)", "p (Holm)"],
            rows=ph_rows,
            align=["left"] + ["right"] * 5,
        ),
    ]
    kpis = [
        KpiMetric(label=f"Within F ({req.time_var})", value=fmt_num(f_w, 2), sub=f"df = ({df_w}, {df_ew})"),
        KpiMetric(label="p (GG-Corrected)", value=fmt_p(p_w_gg), sub=f"Uncorrected p {fmt_p(p_w)} · ε_GG = {eps_gg:.3f}"),
        KpiMetric(label="Partial η² (Within)", value=fmt_num(eta_w, 3), sub=f"Cohen's f = {cohens_f:.3f}"),
        KpiMetric(label="Complete Subjects", value=str(n_subj), sub=f"{m} waves · avg r = {mean_corr:.2f}"),
    ]
    design_desc = (
        f"A mixed repeated-measures ANOVA ({between_var} × {req.time_var})"
        if between_var
        else f"A one-way repeated-measures ANOVA across {m} levels of {req.time_var}"
    )
    narrative = (
        f"{design_desc} evaluated {req.outcome} across N = {n_subj} complete subjects. "
        f"The within-subjects main effect of {req.time_var} was F({df_w}, {df_ew}) = {fmt_num(f_w, 2)}, "
        f"p {('= ' + fmt_p(p_w)) if math.isfinite(p_w) and p_w >= 0.001 else fmt_p(p_w)} "
        f"(Greenhouse–Geisser ε = {eps_gg:.3f}, corrected p {('= ' + fmt_p(p_w_gg)) if math.isfinite(p_w_gg) and p_w_gg >= 0.001 else fmt_p(p_w_gg)}), "
        f"partial η² = {eta_w:.3f}."
    )
    bridge = DesignBridgeSpec(
        test_family="anova_rm_within",
        total_n=n_subj,
        effect_size=round(min(max(cohens_f, 0.05), 3.0), 3),
        effect_label=f"Observed f = {cohens_f:.3f} (η²_p = {eta_w:.3f})",
        extra_params={
            "num_groups": g,
            "num_measurements": m,
            "corr_among_measures": round(mean_corr, 2),
            "nonsphericity_eps": round(eps_gg, 2),
        },
    )
    return AnalysisResult(
        analysis_type="rm_anova",
        analysis_label="Mixed Repeated-Measures ANOVA" if between_var else "Repeated-Measures ANOVA (Within-Subjects)",
        category="general_linear",
        dataset_name=ds.name,
        n_used=n_subj * m,
        n_dropped=max(0, len(ds.df) - n_subj * m),
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data=plot_data,
        design_bridge=bridge,
    )
