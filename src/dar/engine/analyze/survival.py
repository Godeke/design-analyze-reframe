"""Survival & Time-to-Event Analysis: Kaplan-Meier curves, Log-Rank tests, and Cox Proportional Hazards."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import patsy
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from dar.engine.analyze._helpers import (
    build_treatment_rhs,
    clean_term_name,
    coerce_numeric,
    fmt_ci,
    fmt_num,
    fmt_p,
    format_level_label,
    holm_adjust,
    require_columns,
)
from dar.engine.analyze.datasets import StoredDataset
from dar.engine.analyze.glm_general import _coef_plot_data
from dar.engine.analyze.models import (
    AnalysisResult,
    AnalyzeRequest,
    DesignBridgeSpec,
    KpiMetric,
    ResultTable,
)


def _kaplan_meier_single(times: np.ndarray, events: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Compute exact Kaplan-Meier curve, Greenwood log-log 95% CI, median survival, and RMST."""
    order = np.argsort(times, kind="mergesort")
    t = times[order]
    e = events[order].astype(int)
    n_total = len(t)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    uniq_event_t = np.unique(t[e == 1])
    curve_t = [0.0]
    curve_s = [1.0]
    curve_lo = [1.0]
    curve_hi = [1.0]

    s_cur = 1.0
    greenwood_sum = 0.0
    for ti in uniq_event_t:
        n_risk = int(np.sum(t >= ti))
        d_i = int(np.sum((t == ti) & (e == 1)))
        if n_risk <= 0:
            break
        s_cur *= 1.0 - d_i / n_risk
        if n_risk > d_i:
            greenwood_sum += d_i / (n_risk * (n_risk - d_i))
        # Log-log transformed CI (standard in R survfit / SAS PROC LIFETEST)
        if 0.0 < s_cur < 1.0 and greenwood_sum > 0:
            se_loglog = math.sqrt(greenwood_sum) / abs(math.log(s_cur))
            lo = float(s_cur ** math.exp(z_crit * se_loglog))
            hi = float(s_cur ** math.exp(-z_crit * se_loglog))
        elif s_cur <= 0.0:
            lo, hi = 0.0, 0.0
        else:
            lo, hi = 1.0, 1.0
        curve_t.append(round(float(ti), 4))
        curve_s.append(round(float(s_cur), 5))
        curve_lo.append(round(min(max(lo, 0.0), 1.0), 5))
        curve_hi.append(round(min(max(hi, 0.0), 1.0), 5))

    max_t = float(np.max(t)) if n_total else 0.0
    if max_t > curve_t[-1]:
        curve_t.append(round(max_t, 4))
        curve_s.append(curve_s[-1])
        curve_lo.append(curve_lo[-1])
        curve_hi.append(curve_hi[-1])

    # Censored tick locations
    cens_times = t[e == 0]
    cens_t_out: list[float] = []
    cens_s_out: list[float] = []
    if len(cens_times):
        ct_arr = np.asarray(curve_t, dtype=float)
        idx_c = np.searchsorted(ct_arr, cens_times, side="right") - 1
        idx_c = np.clip(idx_c, 0, len(curve_s) - 1)
        step = max(1, len(cens_times) // 80)
        cens_t_out = [round(float(cens_times[i]), 4) for i in range(0, len(cens_times), step)]
        cens_s_out = [curve_s[int(idx_c[i])] for i in range(0, len(cens_times), step)]

    # Median survival & 95% CI (first time S(t) <= 0.50)
    def _first_crossing(vals: list[float]) -> float | None:
        for ti_v, sv in zip(curve_t, vals):
            if sv <= 0.5:
                return ti_v
        return None

    median_t = _first_crossing(curve_s)
    med_lo = _first_crossing(curve_lo)
    med_hi = _first_crossing(curve_hi)

    # Restricted Mean Survival Time (area under KM step curve up to max_t)
    rmst = 0.0
    for i in range(len(curve_t) - 1):
        rmst += curve_s[i] * (curve_t[i + 1] - curve_t[i])

    return {
        "n": n_total,
        "events": int(np.sum(e == 1)),
        "censored": int(np.sum(e == 0)),
        "median": median_t,
        "median_ci_low": med_lo,
        "median_ci_high": med_hi,
        "rmst": rmst,
        "times": curve_t,
        "survival": curve_s,
        "ci_low": curve_lo,
        "ci_high": curve_hi,
        "censored_times": cens_t_out,
        "censored_surv": cens_s_out,
    }


def _logrank_k_group(
    times: np.ndarray, events: np.ndarray, groups: np.ndarray
) -> tuple[float, int, float, dict[str, tuple[float, float]]]:
    """Exact Mantel-Cox K-group Log-Rank chi-square test with hypergeometric covariance matrix."""
    uniq_g = sorted(np.unique(groups).tolist(), key=lambda x: str(x))
    k = len(uniq_g)
    g_map = {g: i for i, g in enumerate(uniq_g)}
    g_idx = np.array([g_map[g] for g in groups], dtype=int)

    uniq_event_t = np.unique(times[events == 1])
    O = np.zeros(k, dtype=float)
    E = np.zeros(k, dtype=float)
    V = np.zeros((k, k), dtype=float)

    for ti in uniq_event_t:
        at_risk = times >= ti
        n_total = float(np.sum(at_risk))
        if n_total <= 1:
            continue
        ev_at_t = (times == ti) & (events == 1)
        d_total = float(np.sum(ev_at_t))
        if d_total <= 0:
            continue
        n_g = np.array([float(np.sum(at_risk & (g_idx == j))) for j in range(k)], dtype=float)
        d_g = np.array([float(np.sum(ev_at_t & (g_idx == j))) for j in range(k)], dtype=float)
        O += d_g
        E += d_total * (n_g / n_total)
        factor = d_total * (n_total - d_total) / (n_total * n_total * (n_total - 1.0))
        for a in range(k):
            for b in range(k):
                if a == b:
                    V[a, b] += factor * n_g[a] * (n_total - n_g[a])
                else:
                    V[a, b] -= factor * n_g[a] * n_g[b]

    diff = (O - E)[:-1]
    V_sub = V[:-1, :-1]
    try:
        chi2 = float(diff.T @ np.linalg.pinv(V_sub) @ diff)
    except np.linalg.LinAlgError:
        chi2 = float("nan")
    df = k - 1
    p_val = float(stats.chi2.sf(max(chi2, 0.0), df)) if math.isfinite(chi2) else float("nan")
    oe_map = {str(g): (float(O[i]), float(E[i])) for i, g in enumerate(uniq_g)}
    return chi2, df, p_val, oe_map


def _validate_survival_cols(df: pd.DataFrame, duration_var: str, event_var: str) -> tuple[pd.Series, pd.Series]:
    t_ser = coerce_numeric(df[duration_var], duration_var)
    e_ser = coerce_numeric(df[event_var], event_var)
    if (t_ser.dropna() < 0).any():
        raise ValueError(f"Duration column '{duration_var}' must be non-negative (≥ 0).")
    uniq_e = set(e_ser.dropna().unique().tolist())
    if not uniq_e.issubset({0.0, 1.0}):
        raise ValueError(f"Event column '{event_var}' must be binary (0 = censored, 1 = event).")
    return t_ser, e_ser


def run_survival_km(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    """Kaplan-Meier survival estimation with Greenwood CIs and exact Mantel-Cox Log-Rank test."""
    dur_col = req.duration_var or req.outcome
    ev_col = req.event_var or req.var2
    if not dur_col or not ev_col:
        raise ValueError("Kaplan–Meier analysis requires 'duration_var' (time) and 'event_var' (0/1 event).")
    cols = list(dict.fromkeys([dur_col, ev_col] + ([req.group_var] if req.group_var else [])))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[dur_col], sub[ev_col] = _validate_survival_cols(sub, dur_col, ev_col)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used < 4:
        raise ValueError("Survival analysis requires at least 4 complete observations.")

    t_all = sub[dur_col].to_numpy(dtype=float)
    e_all = sub[ev_col].to_numpy(dtype=int)
    n_events_total = int(np.sum(e_all == 1))
    if n_events_total == 0:
        raise ValueError("No observed events (event_var == 1) in the dataset.")

    tables: list[ResultTable] = []
    curves_plot: list[dict[str, Any]] = []
    bridge: DesignBridgeSpec | None = None

    if req.group_var:
        grp_vals = sub[req.group_var].astype(str).to_numpy()
        uniq_grps = sorted(np.unique(grp_vals).tolist())
        if len(uniq_grps) < 2:
            raise ValueError(f"Grouping variable '{req.group_var}' must have at least 2 groups.")

        chi2, df, p_lr, oe_map = _logrank_k_group(t_all, e_all, grp_vals)

        summary_rows: list[list[Any]] = []
        for g in uniq_grps:
            mask = grp_vals == g
            km = _kaplan_meier_single(t_all[mask], e_all[mask], alpha=req.alpha)
            disp_g = format_level_label(req.group_var, g, ds.value_labels)
            med_str = fmt_num(km["median"], 2) if km["median"] is not None else "Not reached"
            ci_str = (
                f"[{fmt_num(km['median_ci_low'], 2)}, {fmt_num(km['median_ci_high'], 2) if km['median_ci_high'] is not None else 'NR'}]"
                if km["median"] is not None
                else "—"
            )
            obs_e, exp_e = oe_map[g]
            summary_rows.append(
                [disp_g, km["n"], km["events"], km["censored"], med_str, ci_str, fmt_num(km["rmst"], 2), f"{obs_e:.0f} / {exp_e:.1f}"]
            )
            curves_plot.append(
                {
                    "label": f"{disp_g} (n={km['n']}, ev={km['events']})",
                    "times": km["times"],
                    "survival": km["survival"],
                    "ci_low": km["ci_low"],
                    "ci_high": km["ci_high"],
                    "censored_times": km["censored_times"],
                    "censored_surv": km["censored_surv"],
                }
            )

        tables.append(
            ResultTable(
                title=f"Kaplan–Meier Survival Summary by {req.group_var} ({dur_col})",
                columns=["Group", "n", "Events", "Censored", "Median Survival", "95% CI", "RMST", "Obs / Exp"],
                rows=summary_rows,
                align=["left"] + ["right"] * 7,
                note=f"Mantel–Cox Log-Rank test: χ²({df}) = {fmt_num(chi2, 3)}, p {fmt_p(p_lr)}. RMST = Restricted Mean Survival Time.",
            )
        )

        # Pairwise Holm-adjusted Log-Rank tests when K >= 3
        if len(uniq_grps) >= 3:
            pairs_lr = []
            raw_ps = []
            for g1, g2 in itertools.combinations(uniq_grps, 2):
                m12 = (grp_vals == g1) | (grp_vals == g2)
                c12, _, p12, _ = _logrank_k_group(t_all[m12], e_all[m12], grp_vals[m12])
                pairs_lr.append(
                    (
                        f"{format_level_label(req.group_var, g1, ds.value_labels)} vs. {format_level_label(req.group_var, g2, ds.value_labels)}",
                        c12,
                        p12,
                    )
                )
                raw_ps.append(p12 if math.isfinite(p12) else 1.0)
            adj_ps = holm_adjust(raw_ps)
            tables.append(
                ResultTable(
                    title=f"Pairwise Log-Rank Comparisons ({req.group_var}, Holm-Adjusted)",
                    columns=["Comparison", "Log-Rank χ²", "df", "p (raw)", "p (Holm)"],
                    rows=[[lbl, fmt_num(c12, 3), 1, fmt_p(pr), fmt_p(pa)] for (lbl, c12, pr), pa in zip(pairs_lr, adj_ps)],
                    align=["left", "right", "right", "right", "right"],
                )
            )

        # Approximate observed HR for 2-group Design bridge
        obs_hr = 1.5
        if len(uniq_grps) >= 2:
            o1, e1 = oe_map[uniq_grps[0]]
            o2, e2 = oe_map[uniq_grps[-1]]
            if o1 > 0 and e1 > 0 and o2 > 0 and e2 > 0:
                ratio = (o2 / e2) / (o1 / e1)
                obs_hr = ratio if ratio >= 1.0 else (1.0 / ratio)
                obs_hr = float(np.clip(obs_hr, 1.1, 10.0))
        event_prob = float(np.clip(n_events_total / max(n_used, 1), 0.05, 0.99))
        bridge = DesignBridgeSpec(
            test_family="survival_logrank",
            total_n=n_used,
            effect_size=round(obs_hr, 3),
            effect_label=f"Observed HR ≈ {obs_hr:.2f} (event rate = {event_prob:.2f})",
            extra_params={"event_prob": round(event_prob, 2), "allocation_ratio": 1.0},
        )

        kpis = [
            KpiMetric(label="Log-Rank χ²", value=fmt_num(chi2, 3), sub=f"df = {df}"),
            KpiMetric(label="p-value", value=fmt_p(p_lr), sub="Mantel–Cox test"),
            KpiMetric(label="Events / N", value=f"{n_events_total} / {n_used}", sub=f"{n_events_total / n_used * 100:.1f}% event rate"),
            KpiMetric(label="Groups", value=str(len(uniq_grps)), sub=req.group_var),
        ]
        narrative = (
            f"A Kaplan–Meier survival analysis evaluated time-to-event ({dur_col}) across {len(uniq_grps)} levels of "
            f"{req.group_var} (N = {n_used:,}, {n_events_total} events, {n_used - n_events_total} censored). "
            f"The Mantel–Cox log-rank test was {'statistically significant' if math.isfinite(p_lr) and p_lr < req.alpha else 'not statistically significant'}, "
            f"χ²({df}) = {fmt_num(chi2, 2)}, p {('= ' + fmt_p(p_lr)) if math.isfinite(p_lr) and p_lr >= 0.001 else fmt_p(p_lr)}."
        )
    else:
        km = _kaplan_meier_single(t_all, e_all, alpha=req.alpha)
        med_str = fmt_num(km["median"], 2) if km["median"] is not None else "Not reached"
        ci_str = (
            f"[{fmt_num(km['median_ci_low'], 2)}, {fmt_num(km['median_ci_high'], 2) if km['median_ci_high'] is not None else 'NR'}]"
            if km["median"] is not None
            else "—"
        )
        tables.append(
            ResultTable(
                title=f"Kaplan–Meier Overall Survival Summary ({dur_col})",
                columns=["Cohort", "n", "Events", "Censored", "Median Survival", "95% CI", "RMST"],
                rows=[["Overall", km["n"], km["events"], km["censored"], med_str, ci_str, fmt_num(km["rmst"], 2)]],
                align=["left"] + ["right"] * 6,
            )
        )
        curves_plot.append(
            {
                "label": f"Overall (n={km['n']}, ev={km['events']})",
                "times": km["times"],
                "survival": km["survival"],
                "ci_low": km["ci_low"],
                "ci_high": km["ci_high"],
                "censored_times": km["censored_times"],
                "censored_surv": km["censored_surv"],
            }
        )
        kpis = [
            KpiMetric(label="Median Survival", value=med_str, sub=f"95% CI {ci_str}"),
            KpiMetric(label="RMST", value=fmt_num(km["rmst"], 2), sub=f"Units: {dur_col}"),
            KpiMetric(label="Events / N", value=f"{n_events_total} / {n_used}", sub=f"{n_events_total / n_used * 100:.1f}% event rate"),
        ]
        narrative = (
            f"A Kaplan–Meier survival curve was estimated for {dur_col} across N = {n_used:,} participants "
            f"({n_events_total} events, {n_used - n_events_total} censored), yielding a median survival of {med_str} "
            f"(95% CI {ci_str}) and restricted mean survival time of {fmt_num(km['rmst'], 2)}."
        )

    return AnalysisResult(
        analysis_type="survival_km",
        analysis_label="Kaplan–Meier Survival & Log-Rank Test",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data={
            "type": "km_curve",
            "title": f"Kaplan–Meier Survival Curve ({dur_col}" + (f" by {req.group_var})" if req.group_var else ")"),
            "x_label": dur_col,
            "curves": curves_plot,
        },
        design_bridge=bridge,
    )


def _concordance_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute Harrell's C-index (higher risk score -> shorter survival time)."""
    n = len(times)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if events[i] != 1:
            continue
        ti, ri = times[i], risk_scores[i]
        later = times > ti
        if not np.any(later):
            continue
        rj = risk_scores[later]
        comparable += float(len(rj))
        concordant += float(np.sum(ri > rj)) + 0.5 * float(np.sum(ri == rj))
    return concordant / comparable if comparable > 0 else float("nan")


def run_cox_ph(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    """Cox Proportional Hazards regression via statsmodels PHReg (Breslow partial likelihood)."""
    dur_col = req.duration_var or req.outcome
    ev_col = req.event_var
    if not dur_col or not ev_col or not req.predictors:
        raise ValueError("Cox Proportional Hazards regression requires 'duration_var', 'event_var', and at least one predictor.")
    cols = list(dict.fromkeys([dur_col, ev_col, *req.predictors]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[dur_col], sub[ev_col] = _validate_survival_cols(sub, dur_col, ev_col)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used < len(req.predictors) + 4:
        raise ValueError("Insufficient complete observations for Cox PH estimation.")

    times = sub[dur_col].to_numpy(dtype=float)
    events = sub[ev_col].to_numpy(dtype=int)
    n_events = int(np.sum(events == 1))
    if n_events < 2:
        raise ValueError("Cox PH regression requires at least 2 observed events.")

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    exog_full = patsy.dmatrix(f"1 + {rhs}", data=sub, return_type="dataframe")
    exog_df = exog_full.drop(columns=["Intercept"], errors="ignore")
    if exog_df.shape[1] == 0:
        raise ValueError("No usable predictor columns after formula expansion.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = PHReg(times, exog_df.to_numpy(dtype=float), status=events, ties="breslow")
        fit = mod.fit()

    z_crit = float(stats.norm.ppf(1.0 - req.alpha / 2.0))
    rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for idx, col_name in enumerate(exog_df.columns):
        lbl = clean_term_name(str(col_name))
        est = float(fit.params[idx])
        se = float(fit.bse[idx])
        z_v = float(fit.tvalues[idx])
        p_v = float(fit.pvalues[idx])
        lo = est - z_crit * se
        hi = est + z_crit * se
        hr = math.exp(est) if abs(est) < 50 else float("inf")
        hr_lo = math.exp(lo) if abs(lo) < 50 else (0.0 if lo < 0 else float("inf"))
        hr_hi = math.exp(hi) if abs(hi) < 50 else (0.0 if hi < 0 else float("inf"))
        rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(hr), fmt_ci(hr_lo, hr_hi)])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    # Omnibus Likelihood Ratio test vs. null model (beta = 0)
    llf = float(fit.llf)
    llnull = float(mod.loglike(np.zeros(exog_df.shape[1], dtype=float)))
    lr_chi2 = max(0.0, 2.0 * (llf - llnull))
    lr_df = exog_df.shape[1]
    lr_p = float(stats.chi2.sf(lr_chi2, lr_df))
    aic = 2.0 * lr_df - 2.0 * llf
    lin_pred = exog_df.to_numpy(dtype=float) @ np.asarray(fit.params, dtype=float)
    c_index = _concordance_index(times, events, lin_pred)

    tables = [
        ResultTable(
            title=f"Cox Proportional Hazards Regression ({dur_col}, Event: {ev_col})",
            columns=["Predictor", "Log-HR (B)", "SE", "z", "p", "Hazard Ratio (HR)", "95% CI (HR)"],
            rows=rows,
            align=["left"] + ["right"] * 6,
            note=f"Events = {n_events} / {n_used}, Partial Log-Lik = {fmt_num(llf, 2)}, LR χ²({lr_df}) = {fmt_num(lr_chi2, 2)}, p {fmt_p(lr_p)}, Concordance C = {fmt_num(c_index, 3)}, AIC = {fmt_num(aic, 1)}.",
        )
    ]
    kpis = [
        KpiMetric(label="Concordance (C-Index)", value=fmt_num(c_index, 3), sub="0.50 = chance · 1.00 = perfect"),
        KpiMetric(label="Likelihood Ratio χ²", value=fmt_num(lr_chi2, 2), sub=f"df = {lr_df}, p {fmt_p(lr_p)}"),
        KpiMetric(label="Events / N", value=f"{n_events} / {n_used}", sub=f"{n_events / n_used * 100:.1f}% event rate"),
        KpiMetric(label="AIC / Log-Lik", value=fmt_num(aic, 1), sub=f"LL = {fmt_num(llf, 1)}"),
    ]
    narrative = (
        f"A Cox proportional hazards regression modeled time-to-event ({dur_col}; {n_events} events across N = {n_used:,}) "
        f"from {', '.join(req.predictors)}. The overall model was {'statistically significant' if lr_p < req.alpha else 'not statistically significant'}, "
        f"LR χ²({lr_df}) = {fmt_num(lr_chi2, 2)}, p {('= ' + fmt_p(lr_p)) if lr_p >= 0.001 else fmt_p(lr_p)}, "
        f"with Harrell's concordance index C = {fmt_num(c_index, 3)}."
    )
    return AnalysisResult(
        analysis_type="cox_ph",
        analysis_label="Cox Proportional Hazards Regression",
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(
            f"Cox PH Log-Hazard Ratios (95% CI): {dur_col}",
            terms_clean,
            ests,
            lows,
            highs,
            x_label="Log Hazard Ratio B (95% CI)",
        ),
    )
