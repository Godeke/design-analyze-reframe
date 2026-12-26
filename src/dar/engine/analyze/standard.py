"""M2 Standard Parametric & Non-Parametric Statistical Tests (SPSS-style)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dar.engine.analyze._helpers import (
    coerce_numeric,
    fmt_num,
    fmt_p,
    format_level_label,
    holm_adjust,
    levene_check,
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


def run_descriptives(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    cols = req.outcomes or ([req.outcome] if req.outcome else [])
    if not cols:
        cols = [c for c in ds.df.columns if pd.api.types.is_numeric_dtype(ds.df[c])][:8]
    if not cols:
        raise ValueError("Select at least one numeric variable for descriptives.")
    require_columns(ds.df, cols + ([req.group_var] if req.group_var else []))

    rows: list[list[Any]] = []
    assumptions: list[AssumptionCheck] = []
    panels: list[dict[str, Any]] = []

    def _stats_row(label: str, arr: np.ndarray) -> list[Any]:
        n = len(arr)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 0 else 0.0
        med = float(np.median(arr))
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = float(q3 - q1)
        skew = float(stats.skew(arr, bias=False)) if (n > 2 and sd > 0.0) else float("nan")
        kurt = float(stats.kurtosis(arr, bias=False)) if (n > 3 and sd > 0.0) else float("nan")
        chk = shapiro_check(arr, label=f"Shapiro–Wilk ({label})")
        if len(assumptions) < 24:
            assumptions.append(chk)
        return [
            label,
            n,
            fmt_num(mean, 3),
            fmt_num(sd, 3),
            fmt_num(se, 3),
            fmt_num(med, 3),
            fmt_num(iqr, 3),
            fmt_num(float(np.min(arr)), 3),
            fmt_num(float(np.max(arr)), 3),
            fmt_num(skew, 2),
            fmt_num(kurt, 2),
            fmt_p(chk.p_value),
        ]

    if req.group_var:
        strat_cols = [c for c in cols if c != req.group_var]
        if not strat_cols:
            raise ValueError("Select at least one numeric variable distinct from the grouping variable.")
        valid_grp_mask = ds.df[req.group_var].notna()
        n_used = int(valid_grp_mask.sum())
        n_dropped = len(ds.df) - n_used
        for col in strat_cols:
            sub = ds.df.loc[valid_grp_mask, [col, req.group_var]].copy()
            sub[col] = coerce_numeric(sub[col], col)
            sub = sub.dropna()
            col_groups: list[dict[str, Any]] = []
            for grp_name, gdf in sub.groupby(req.group_var, observed=False):
                arr = gdf[col].to_numpy(dtype=float)
                if len(arr) == 0:
                    continue
                disp_grp = format_level_label(req.group_var, grp_name, ds.value_labels)
                rows.append(_stats_row(f"{col} | {disp_grp}", arr))
                ci_half = (
                    float(stats.t.ppf(0.975, len(arr) - 1) * np.std(arr, ddof=1) / math.sqrt(len(arr)))
                    if len(arr) > 1
                    else 0.0
                )
                col_groups.append(
                    {
                        "label": disp_grp,
                        "mean": round(float(np.mean(arr)), 4),
                        "ci_low": round(float(np.mean(arr) - ci_half), 4),
                        "ci_high": round(float(np.mean(arr) + ci_half), 4),
                        "n": int(len(arr)),
                    }
                )
            if col_groups:
                panels.append({"variable": col, "groups": col_groups})
        title = (
            f"Descriptive Statistics for {strat_cols[0]} by {req.group_var}"
            if len(strat_cols) == 1
            else f"Descriptive Statistics ({len(strat_cols)} Variables) Stratified by {req.group_var}"
        )
    else:
        n_used = len(ds.df)
        n_dropped = 0
        ungrouped_means: list[dict[str, Any]] = []
        for col in cols:
            arr = coerce_numeric(ds.df[col], col).dropna().to_numpy(dtype=float)
            if len(arr) == 0:
                continue
            rows.append(_stats_row(col, arr))
            m_val = float(np.mean(arr))
            ci_h = (
                float(stats.t.ppf(0.975, len(arr) - 1) * np.std(arr, ddof=1) / math.sqrt(len(arr)))
                if len(arr) > 1
                else 0.0
            )
            ungrouped_means.append(
                {
                    "label": col,
                    "mean": round(m_val, 4),
                    "ci_low": round(m_val - ci_h, 4),
                    "ci_high": round(m_val + ci_h, 4),
                    "n": int(len(arr)),
                }
            )
        title = "Descriptive Statistics & Normality Checks"

    table = ResultTable(
        title=title,
        columns=["Variable", "n", "Mean", "SD", "SE", "Median", "IQR", "Min", "Max", "Skew", "Kurtosis", "Shapiro p"],
        rows=rows,
        align=["left"] + ["right"] * 11,
        note="Skewness and excess kurtosis are bias-corrected; Shapiro p < .05 indicates departure from normality.",
    )
    kpis = [
        KpiMetric(
            label="Variables / Strata",
            value=f"{len(panels) if panels else len(rows)} / {len(rows)}" if req.group_var else str(len(rows)),
            sub=f"Stratified by {req.group_var}" if req.group_var else ds.name,
        ),
        KpiMetric(label="Observations", value=f"{n_used:,}", sub=f"{n_dropped} dropped" if n_dropped else "Complete cases"),
    ]
    narrative = (
        f"Descriptive statistics and Shapiro–Wilk normality diagnostics were computed across "
        f"{len(panels)} variable(s) stratified by {req.group_var} ({len(rows)} strata total) in {ds.name} (N = {n_used:,})."
        if req.group_var
        else f"Descriptive statistics and Shapiro–Wilk normality diagnostics were computed across {len(rows)} "
        f"variable(s) in {ds.name} (N = {n_used:,})."
    )
    notes: list[str] = []
    if len(panels) == 1:
        plot_data: dict[str, Any] | None = {
            "type": "group_means",
            "title": f"Group Means (95% CI): {panels[0]['variable']} by {req.group_var}",
            "y_label": panels[0]["variable"],
            "groups": panels[0]["groups"],
        }
    elif len(panels) > 1:
        if len(panels) > 12:
            notes.append(f"All {len(panels)} variables are included in Table 1; the figure displays the first 12 panels for legibility.")
        plot_data = {
            "type": "group_means_multi",
            "title": f"Group Means (95% CI) Stratified by {req.group_var}",
            "panels": panels[:12],
        }
    elif not req.group_var and ungrouped_means:
        plot_data = {
            "type": "group_means",
            "title": f"Variable Means (95% CI) — {ds.name}",
            "y_label": "Value",
            "groups": ungrouped_means[:12],
        }
    else:
        plot_data = None
    return AnalysisResult(
        analysis_type="descriptives",
        analysis_label="Descriptive Statistics & Normality",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=n_dropped,
        kpis=kpis,
        tables=[table],
        assumptions=assumptions,
        notes=notes,
        narrative=narrative,
        plot_data=plot_data,
    )


def _resolve_outcomes(req: AnalyzeRequest, exclude: str | None = None) -> list[str]:
    cols = list(req.outcomes) if req.outcomes else ([req.outcome] if req.outcome else [])
    if exclude:
        cols = [c for c in cols if c != exclude]
    return list(dict.fromkeys(cols))


def _ungrouped_summary_fallback(
    ds: StoredDataset,
    req: AnalyzeRequest,
    cols: list[str],
    analysis_type: str,
    label: str,
    parametric: bool = True,
) -> AnalysisResult:
    """Clean ungrouped summary when user selects 'None' for the grouping variable."""
    require_columns(ds.df, cols)
    rows: list[list[Any]] = []
    assumptions: list[AssumptionCheck] = []
    max_n = 0

    for col in cols:
        arr = coerce_numeric(ds.df[col], col).dropna().to_numpy(dtype=float)
        if len(arr) == 0:
            continue
        n = len(arr)
        max_n = max(max_n, n)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 0 else 0.0
        ci_half = float(stats.t.ppf(1.0 - req.alpha / 2.0, n - 1) * se) if n > 1 else 0.0
        med = float(np.median(arr))
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = float(q3 - q1)
        chk = shapiro_check(arr, f"Shapiro–Wilk ({col})")
        if len(assumptions) < 12:
            assumptions.append(chk)

        if parametric:
            rows.append(
                [
                    col,
                    n,
                    fmt_num(mean),
                    fmt_num(sd),
                    fmt_num(se),
                    f"[{mean - ci_half:.3f}, {mean + ci_half:.3f}]",
                    fmt_num(med),
                    fmt_num(iqr),
                    fmt_p(chk.p_value),
                ]
            )
        else:
            rows.append(
                [
                    col,
                    n,
                    fmt_num(med),
                    fmt_num(iqr),
                    fmt_num(float(q1)),
                    fmt_num(float(q3)),
                    fmt_num(float(np.min(arr))),
                    fmt_num(float(np.max(arr))),
                    fmt_num(mean),
                    fmt_num(sd),
                ]
            )

    if not rows:
        raise ValueError("No valid numeric observations found for the selected outcome(s).")

    if parametric:
        table = ResultTable(
            title=f"Ungrouped Means & 95% Confidence Intervals ({len(rows)} Outcome{'s' if len(rows) > 1 else ''})",
            columns=["Outcome", "n", "Mean", "SD", "SE", "95% CI (Mean)", "Median", "IQR", "Shapiro p"],
            rows=rows,
            align=["left"] + ["right"] * 8,
        )
        note = "No grouping variable selected; showing ungrouped parametric summary statistics (Mean, SD, 95% CI). Choose a two-level grouping variable to run a between-groups t-test."
    else:
        table = ResultTable(
            title=f"Ungrouped Non-Parametric Summaries ({len(rows)} Outcome{'s' if len(rows) > 1 else ''})",
            columns=["Outcome", "n", "Median", "IQR", "Q1", "Q3", "Min", "Max", "Mean", "SD"],
            rows=rows,
            align=["left"] + ["right"] * 9,
        )
        note = "No grouping variable selected; showing ungrouped non-parametric summaries (Median, IQR, quartiles). Choose a grouping variable to run a between-groups rank comparison."

    kpis = [
        KpiMetric(label="Mode", value="Ungrouped", sub="Single-stratum summary"),
        KpiMetric(label="Outcomes", value=str(len(rows)), sub=", ".join(cols[:3])),
        KpiMetric(label="Observations", value=f"{max_n:,}", sub=ds.name),
    ]
    narrative = (
        f"Because no grouping variable was specified, ungrouped summary statistics were computed across "
        f"{len(rows)} outcome variable(s) ({', '.join(cols)}) in {ds.name} (N = {max_n:,})."
    )
    return AnalysisResult(
        analysis_type=analysis_type,
        analysis_label=f"{label} (Ungrouped Summary)",
        category="standard",
        dataset_name=ds.name,
        n_used=max_n,
        n_dropped=len(ds.df) - max_n,
        kpis=kpis,
        tables=[table],
        assumptions=assumptions,
        notes=[note],
        narrative=narrative,
    )


def _raincloud_plot_data(title: str, y_label: str, groups_raw: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    """Build a raincloud (half-violin + boxplot + jittered points) payload capped at 250 points/group."""
    groups_out = []
    for lbl, arr in groups_raw:
        clean = arr[np.isfinite(arr)]
        idx = np.linspace(0, len(clean) - 1, min(len(clean), 250), dtype=int) if len(clean) else []
        groups_out.append(
            {
                "label": lbl,
                "values": [round(float(clean[i]), 4) for i in idx],
                "n": int(len(clean)),
            }
        )
    return {
        "type": "raincloud",
        "title": title,
        "y_label": y_label,
        "groups": groups_out,
    }


def _extract_two_groups(
    sub: pd.DataFrame,
    outcome_col: str,
    group_var: str,
    level1: str | None,
    level2: str | None,
    test_name: str,
) -> tuple[tuple[str, np.ndarray], tuple[str, np.ndarray], int]:
    """Extract exactly 2 groups from sub, filtering to (level1, level2) when specified."""
    grp_str = sub[group_var].astype(str)
    if level1 and level2:
        if level1 == level2:
            raise ValueError("Group 1 and Group 2 must be distinct levels.")
        x1 = sub.loc[grp_str == level1, outcome_col].to_numpy(dtype=float)
        x2 = sub.loc[grp_str == level2, outcome_col].to_numpy(dtype=float)
        if len(x1) == 0 or len(x2) == 0:
            raise ValueError(f"Selected levels '{level1}' and '{level2}' were not both found in '{group_var}'.")
        return (level1, x1), (level2, x2), len(x1) + len(x2)

    grouped = [(str(k), g[outcome_col].to_numpy(dtype=float)) for k, g in sub.groupby(group_var, observed=False)]
    if len(grouped) != 2:
        raise ValueError(
            f"{test_name} requires exactly 2 groups in '{group_var}' (found {len(grouped)}). "
            f"Choose Group 1 and Group 2 levels to compare."
        )
    return grouped[0], grouped[1], len(grouped[0][1]) + len(grouped[1][1])


def run_t_independent(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    cols = _resolve_outcomes(req, exclude=req.group_var)
    if not cols:
        raise ValueError("Independent-samples t-test requires at least one outcome variable.")
    if not req.group_var:
        return _ungrouped_summary_fallback(ds, req, cols, "t_independent", "Independent-Samples t-Test", parametric=True)
    require_columns(ds.df, [*cols, req.group_var])

    variant = "Student's" if req.equal_var else "Welch's"

    # Single-outcome path (concise dedicated layout)
    if len(cols) == 1:
        col = cols[0]
        sub = ds.df[[col, req.group_var]].copy()
        sub[col] = coerce_numeric(sub[col], col)
        sub = sub.dropna()

        (g1_raw, x1), (g2_raw, x2), n_used = _extract_two_groups(
            sub, col, req.group_var, req.group_level_1, req.group_level_2, "Independent-samples t-test"
        )
        g1_name = format_level_label(req.group_var, g1_raw, ds.value_labels)
        g2_name = format_level_label(req.group_var, g2_raw, ds.value_labels)
        n_dropped = len(ds.df) - n_used
        if len(x1) < 2 or len(x2) < 2:
            raise ValueError("Each group must have at least 2 observations.")

        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
        diff = m1 - m2

        res = stats.ttest_ind(x1, x2, equal_var=req.equal_var)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
        df = float(res.df)
        ci = res.confidence_interval(confidence_level=1.0 - req.alpha)
        ci_low, ci_high = float(ci.low), float(ci.high)

        sd_pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        cohens_d = diff / sd_pooled if sd_pooled > 0 else 0.0
        j_corr = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
        hedges_g = cohens_d * j_corr

        assumptions = [
            levene_check([x1, x2]),
            shapiro_check(x1, f"Shapiro–Wilk ({g1_name})"),
            shapiro_check(x2, f"Shapiro–Wilk ({g2_name})"),
        ]

        grp_table = ResultTable(
            title=f"Group Descriptives for {col} by {req.group_var}",
            columns=["Group", "n", "Mean", "SD", "SE", "Median", "IQR"],
            rows=[
                [g1_name, n1, fmt_num(m1), fmt_num(s1), fmt_num(s1 / math.sqrt(n1)), fmt_num(float(np.median(x1))), fmt_num(float(np.percentile(x1, 75) - np.percentile(x1, 25)))],
                [g2_name, n2, fmt_num(m2), fmt_num(s2), fmt_num(s2 / math.sqrt(n2)), fmt_num(float(np.median(x2))), fmt_num(float(np.percentile(x2, 75) - np.percentile(x2, 25)))],
            ],
            align=["left"] + ["right"] * 6,
        )
        test_table = ResultTable(
            title=f"{variant} Independent-Samples t-Test",
            columns=["Contrast", "Mean Diff", "95% CI", "t", "df", "p", "Cohen's d", "Hedges' g"],
            rows=[
                [
                    f"{g1_name} − {g2_name}",
                    fmt_num(diff),
                    f"[{ci_low:.3f}, {ci_high:.3f}]",
                    fmt_num(t_stat),
                    fmt_num(df, 2),
                    fmt_p(p_val),
                    fmt_num(cohens_d),
                    fmt_num(hedges_g),
                ]
            ],
            align=["left"] + ["right"] * 7,
        )

        kpis = [
            KpiMetric(label=f"{variant} t", value=f"{t_stat:.3f}", sub=f"df = {df:.1f}"),
            KpiMetric(label="p-value", value=fmt_p(p_val), sub="Statistically significant" if p_val < req.alpha else "Not significant"),
            KpiMetric(label="Cohen's d", value=f"{abs(cohens_d):.3f}", sub=f"Hedges' g = {hedges_g:.3f}"),
            KpiMetric(label="Mean Difference", value=f"{diff:.3f}", sub=f"95% CI [{ci_low:.2f}, {ci_high:.2f}]"),
        ]
        narrative = (
            f"A {variant} independent-samples t-test compared {col} between {g1_name} "
            f"(M = {m1:.2f}, SD = {s1:.2f}, n = {n1}) and {g2_name} (M = {m2:.2f}, SD = {s2:.2f}, n = {n2}). "
            f"The difference was {'statistically significant' if p_val < req.alpha else 'not statistically significant'}, "
            f"t({df:.2f}) = {t_stat:.2f}, p {('= ' + fmt_p(p_val)) if p_val >= 0.001 else fmt_p(p_val)}, "
            f"mean difference = {diff:.2f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], Cohen's d = {cohens_d:.2f} "
            f"(Hedges' g = {hedges_g:.2f})."
        )
        ci1 = float(stats.t.ppf(0.975, n1 - 1) * s1 / math.sqrt(n1))
        ci2 = float(stats.t.ppf(0.975, n2 - 1) * s2 / math.sqrt(n2))
        plot_data = {
            "type": "group_means",
            "title": f"{col} by {req.group_var} (Mean ± 95% CI)",
            "y_label": col,
            "groups": [
                {"label": g1_name, "mean": round(m1, 4), "ci_low": round(m1 - ci1, 4), "ci_high": round(m1 + ci1, 4), "n": n1},
                {"label": g2_name, "mean": round(m2, 4), "ci_low": round(m2 - ci2, 4), "ci_high": round(m2 + ci2, 4), "n": n2},
            ],
        }
        bridge = DesignBridgeSpec(
            test_family="t_independent",
            total_n=n_used,
            effect_size=round(max(abs(cohens_d), 0.05), 3),
            effect_label=f"Observed |d| = {abs(cohens_d):.3f}",
            extra_params={"allocation_ratio": round(n2 / n1, 3)},
        )
        return AnalysisResult(
            analysis_type="t_independent",
            analysis_label=f"{variant} Independent-Samples t-Test",
            category="standard",
            dataset_name=ds.name,
            n_used=n_used,
            n_dropped=n_dropped,
            kpis=kpis,
            tables=[grp_table, test_table],
            assumptions=assumptions,
            narrative=narrative,
            plot_data=plot_data,
            diagnostic_plot_data=_raincloud_plot_data(
                f"Distribution (Raincloud): {col} by {req.group_var}",
                col,
                [(g1_name, x1), (g2_name, x2)],
            ),
            design_bridge=bridge,
        )

    # Multi-outcome batch path (SPSS side-by-side comparison table + Holm-adjusted p)
    records: list[dict[str, Any]] = []
    desc_rows: list[list[Any]] = []
    assumptions: list[AssumptionCheck] = []
    panels: list[dict[str, Any]] = []
    g1_hdr, g2_hdr = "Group 1", "Group 2"

    for col in cols:
        sub = ds.df[[col, req.group_var]].copy()
        sub[col] = coerce_numeric(sub[col], col)
        sub = sub.dropna()
        (g1_name, x1), (g2_name, x2), _ = _extract_two_groups(
            sub, col, req.group_var, req.group_level_1, req.group_level_2, "Independent-samples t-test"
        )
        if len(x1) < 2 or len(x2) < 2:
            raise ValueError(f"Each group must have at least 2 observations for '{col}'.")
        g1_hdr, g2_hdr = g1_name, g2_name
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
        diff = m1 - m2
        res = stats.ttest_ind(x1, x2, equal_var=req.equal_var)
        t_stat, p_val, df = float(res.statistic), float(res.pvalue), float(res.df)
        ci = res.confidence_interval(confidence_level=1.0 - req.alpha)
        sd_pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        cohens_d = diff / sd_pooled if sd_pooled > 0 else 0.0
        hedges_g = cohens_d * (1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0))

        records.append(
            {
                "col": col,
                "n": n1 + n2,
                "n1": n1,
                "n2": n2,
                "m1": m1,
                "s1": s1,
                "m2": m2,
                "s2": s2,
                "diff": diff,
                "ci_low": float(ci.low),
                "ci_high": float(ci.high),
                "t": t_stat,
                "df": df,
                "p": p_val,
                "d": cohens_d,
                "g": hedges_g,
            }
        )
        desc_rows.append([f"{col} | {g1_name}", n1, fmt_num(m1), fmt_num(s1), fmt_num(s1 / math.sqrt(n1)), fmt_num(float(np.median(x1))), fmt_num(float(np.percentile(x1, 75) - np.percentile(x1, 25)))])
        desc_rows.append([f"{col} | {g2_name}", n2, fmt_num(m2), fmt_num(s2), fmt_num(s2 / math.sqrt(n2)), fmt_num(float(np.median(x2))), fmt_num(float(np.percentile(x2, 75) - np.percentile(x2, 25)))])
        assumptions.append(levene_check([x1, x2], f"Levene ({col})"))

        ci1 = float(stats.t.ppf(0.975, n1 - 1) * s1 / math.sqrt(n1))
        ci2 = float(stats.t.ppf(0.975, n2 - 1) * s2 / math.sqrt(n2))
        panels.append(
            {
                "variable": col,
                "groups": [
                    {"label": g1_name, "mean": round(m1, 4), "ci_low": round(m1 - ci1, 4), "ci_high": round(m1 + ci1, 4), "n": n1},
                    {"label": g2_name, "mean": round(m2, 4), "ci_low": round(m2 - ci2, 4), "ci_high": round(m2 + ci2, 4), "n": n2},
                ],
            }
        )

    adj_ps = holm_adjust([r["p"] for r in records])
    comp_rows = [
        [
            r["col"],
            f"{r['m1']:.2f} ({r['s1']:.2f})",
            f"{r['m2']:.2f} ({r['s2']:.2f})",
            fmt_num(r["diff"]),
            f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
            fmt_num(r["t"]),
            fmt_num(r["df"], 1),
            fmt_p(r["p"]),
            fmt_p(p_holm),
            fmt_num(r["d"]),
            fmt_num(r["g"]),
        ]
        for r, p_holm in zip(records, adj_ps)
    ]

    comp_table = ResultTable(
        title=f"{variant} Independent-Samples t-Tests Across {len(records)} Outcomes ({g1_hdr} vs. {g2_hdr})",
        columns=["Outcome", f"{g1_hdr} M (SD)", f"{g2_hdr} M (SD)", "Diff", "95% CI", "t", "df", "p", "p (Holm)", "d", "Hedges' g"],
        rows=comp_rows,
        align=["left"] + ["right"] * 10,
        note="Holm–Bonferroni adjusted p-values control family-wise error across the simultaneous comparisons.",
    )
    desc_table = ResultTable(
        title=f"Detailed Group Descriptives by {req.group_var}",
        columns=["Variable | Group", "n", "Mean", "SD", "SE", "Median", "IQR"],
        rows=desc_rows,
        align=["left"] + ["right"] * 6,
    )

    n_sig_raw = sum(1 for r in records if r["p"] < req.alpha)
    n_sig_holm = sum(1 for p in adj_ps if p < req.alpha)
    top_rec = max(records, key=lambda r: abs(r["d"]))
    n_used = max(r["n"] for r in records)

    kpis = [
        KpiMetric(label="Outcomes Tested", value=str(len(records)), sub=f"{g1_hdr} vs. {g2_hdr}"),
        KpiMetric(label="Significant (p < α)", value=f"{n_sig_raw} / {len(records)}", sub=f"{n_sig_holm} after Holm adj."),
        KpiMetric(label="Largest |Cohen's d|", value=f"{abs(top_rec['d']):.3f}", sub=top_rec["col"]),
        KpiMetric(label="Max Sample Size", value=f"{n_used:,}", sub=f"{variant} t-test"),
    ]
    narrative = (
        f"Simultaneous {variant} independent-samples t-tests compared {len(records)} outcomes "
        f"({', '.join(cols)}) between {g1_hdr} and {g2_hdr}. {n_sig_raw} of {len(records)} comparisons "
        f"reached α = {req.alpha:g} uncorrected ({n_sig_holm} after Holm–Bonferroni correction); "
        f"the largest standardized difference was observed on {top_rec['col']} (d = {top_rec['d']:.2f}, p {fmt_p(top_rec['p'])})."
    )
    bridge = DesignBridgeSpec(
        test_family="t_independent",
        total_n=top_rec["n"],
        effect_size=round(max(abs(top_rec["d"]), 0.05), 3),
        effect_label=f"Largest |d| = {abs(top_rec['d']):.3f} ({top_rec['col']})",
        extra_params={"allocation_ratio": round(top_rec["n2"] / top_rec["n1"], 3)},
    )
    return AnalysisResult(
        analysis_type="t_independent",
        analysis_label=f"{variant} Independent-Samples t-Tests ({len(records)} Outcomes)",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[comp_table, desc_table],
        assumptions=assumptions[:12],
        narrative=narrative,
        plot_data={"type": "group_means_multi", "title": f"Group Means (95% CI) by {req.group_var}", "panels": panels[:12]},
        design_bridge=bridge,
    )


def run_t_paired(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.var1 or not req.var2:
        raise ValueError("Paired-samples t-test requires 'var1' and 'var2'.")
    require_columns(ds.df, [req.var1, req.var2])
    sub = pd.DataFrame(
        {
            "v1": coerce_numeric(ds.df[req.var1], req.var1),
            "v2": coerce_numeric(ds.df[req.var2], req.var2),
        }
    ).dropna()
    n_used = len(sub)
    if n_used < 3:
        raise ValueError("Paired-samples t-test requires at least 3 complete pairs.")
    x1 = sub["v1"].to_numpy(dtype=float)
    x2 = sub["v2"].to_numpy(dtype=float)
    diffs = x1 - x2

    res = stats.ttest_rel(x1, x2)
    t_stat = float(res.statistic)
    p_val = float(res.pvalue)
    df = float(res.df)
    ci = res.confidence_interval(confidence_level=1.0 - req.alpha)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    dz = mean_diff / sd_diff if sd_diff > 0 else 0.0

    assumptions = [shapiro_check(diffs, "Normality of Paired Differences (Shapiro–Wilk)")]
    table = ResultTable(
        title=f"Paired-Samples t-Test ({req.var1} vs. {req.var2})",
        columns=["Pair", "n", "Mean Diff", "SD Diff", "95% CI", "t", "df", "p", "Cohen's d_z"],
        rows=[
            [
                f"{req.var1} − {req.var2}",
                n_used,
                fmt_num(mean_diff),
                fmt_num(sd_diff),
                f"[{float(ci.low):.3f}, {float(ci.high):.3f}]",
                fmt_num(t_stat),
                int(df),
                fmt_p(p_val),
                fmt_num(dz),
            ]
        ],
        align=["left"] + ["right"] * 8,
    )
    kpis = [
        KpiMetric(label="Paired t", value=f"{t_stat:.3f}", sub=f"df = {int(df)}"),
        KpiMetric(label="p-value", value=fmt_p(p_val), sub="Significant" if p_val < req.alpha else "Not significant"),
        KpiMetric(label="Cohen's d_z", value=f"{abs(dz):.3f}", sub=f"Mean Δ = {mean_diff:.3f}"),
        KpiMetric(label="Complete Pairs", value=str(n_used), sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"A paired-samples t-test compared {req.var1} (M = {np.mean(x1):.2f}, SD = {np.std(x1, ddof=1):.2f}) "
        f"and {req.var2} (M = {np.mean(x2):.2f}, SD = {np.std(x2, ddof=1):.2f}) across N = {n_used} pairs. "
        f"The mean difference was {mean_diff:.2f} (SD = {sd_diff:.2f}, 95% CI [{float(ci.low):.2f}, {float(ci.high):.2f}]), "
        f"t({int(df)}) = {t_stat:.2f}, p {('= ' + fmt_p(p_val)) if p_val >= 0.001 else fmt_p(p_val)}, d_z = {dz:.2f}."
    )
    ci1 = float(stats.t.ppf(0.975, n_used - 1) * np.std(x1, ddof=1) / math.sqrt(n_used))
    ci2 = float(stats.t.ppf(0.975, n_used - 1) * np.std(x2, ddof=1) / math.sqrt(n_used))
    plot_data = {
        "type": "group_means",
        "title": f"Paired Comparison: {req.var1} vs. {req.var2} (Mean ± 95% CI)",
        "y_label": "Value",
        "groups": [
            {"label": req.var1, "mean": round(float(np.mean(x1)), 4), "ci_low": round(float(np.mean(x1) - ci1), 4), "ci_high": round(float(np.mean(x1) + ci1), 4), "n": n_used},
            {"label": req.var2, "mean": round(float(np.mean(x2)), 4), "ci_low": round(float(np.mean(x2) - ci2), 4), "ci_high": round(float(np.mean(x2) + ci2), 4), "n": n_used},
        ],
    }
    bridge = DesignBridgeSpec(
        test_family="t_paired",
        total_n=n_used,
        effect_size=round(max(abs(dz), 0.05), 3),
        effect_label=f"Observed |d_z| = {abs(dz):.3f}",
    )
    return AnalysisResult(
        analysis_type="t_paired",
        analysis_label="Paired-Samples t-Test",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[table],
        assumptions=assumptions,
        narrative=narrative,
        plot_data=plot_data,
        design_bridge=bridge,
    )


def run_t_one_sample(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    cols = _resolve_outcomes(req)
    if not cols:
        raise ValueError("One-sample t-test requires at least one outcome variable.")
    require_columns(ds.df, cols)

    records: list[dict[str, Any]] = []
    assumptions: list[AssumptionCheck] = []
    for col in cols:
        x = coerce_numeric(ds.df[col], col).dropna().to_numpy(dtype=float)
        if len(x) < 3:
            raise ValueError(f"One-sample t-test requires at least 3 observations for '{col}'.")
        res = stats.ttest_1samp(x, popmean=req.mu0)
        ci = res.confidence_interval(confidence_level=1.0 - req.alpha)
        mean = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        d = (mean - req.mu0) / sd if sd > 0 else 0.0
        records.append(
            {
                "col": col,
                "n": len(x),
                "mean": mean,
                "sd": sd,
                "diff": mean - req.mu0,
                "ci_lo": float(ci.low),
                "ci_hi": float(ci.high),
                "t": float(res.statistic),
                "df": int(res.df),
                "p": float(res.pvalue),
                "d": d,
            }
        )
        assumptions.append(shapiro_check(x, f"Shapiro–Wilk ({col})"))

    multi = len(records) > 1
    adj_ps = holm_adjust([r["p"] for r in records]) if multi else [records[0]["p"]]

    if multi:
        columns = ["Variable", "n", "Mean", "SD", "Mean − μ₀", "95% CI (Mean)", "t", "df", "p", "p (Holm)", "Cohen's d"]
        rows = [
            [
                r["col"], r["n"], fmt_num(r["mean"]), fmt_num(r["sd"]), fmt_num(r["diff"]),
                f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]", fmt_num(r["t"]), r["df"],
                fmt_p(r["p"]), fmt_p(ph), fmt_num(r["d"]),
            ]
            for r, ph in zip(records, adj_ps)
        ]
        table_title = f"One-Sample t-Tests Across {len(records)} Variables (Test Value μ₀ = {req.mu0:g})"
    else:
        r = records[0]
        columns = ["Variable", "n", "Mean", "SD", "Mean − μ₀", "95% CI (Mean)", "t", "df", "p", "Cohen's d"]
        rows = [
            [
                r["col"], r["n"], fmt_num(r["mean"]), fmt_num(r["sd"]), fmt_num(r["diff"]),
                f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]", fmt_num(r["t"]), r["df"],
                fmt_p(r["p"]), fmt_num(r["d"]),
            ]
        ]
        table_title = f"One-Sample t-Test for {r['col']} (Test Value μ₀ = {req.mu0:g})"

    table = ResultTable(title=table_title, columns=columns, rows=rows, align=["left"] + ["right"] * (len(columns) - 1))
    top = max(records, key=lambda r: abs(r["d"]))
    n_used = max(r["n"] for r in records)

    if multi:
        n_sig = sum(1 for r in records if r["p"] < req.alpha)
        n_sig_h = sum(1 for ph in adj_ps if ph < req.alpha)
        kpis = [
            KpiMetric(label="Variables Tested", value=str(len(records)), sub=f"vs. μ₀ = {req.mu0:g}"),
            KpiMetric(label="Significant (p < α)", value=f"{n_sig} / {len(records)}", sub=f"{n_sig_h} after Holm adj."),
            KpiMetric(label="Largest |Cohen's d|", value=f"{abs(top['d']):.3f}", sub=top["col"]),
            KpiMetric(label="Sample Size", value=str(n_used), sub=f"μ₀ = {req.mu0:g}"),
        ]
        narrative = (
            f"Simultaneous one-sample t-tests compared {len(records)} variables ({', '.join(cols)}) against "
            f"μ₀ = {req.mu0:g}; {n_sig} reached α = {req.alpha:g} uncorrected ({n_sig_h} after Holm–Bonferroni correction)."
        )
    else:
        r = records[0]
        kpis = [
            KpiMetric(label="t-Statistic", value=f"{r['t']:.3f}", sub=f"df = {r['df']}"),
            KpiMetric(label="p-value", value=fmt_p(r["p"]), sub=f"vs. μ₀ = {req.mu0:g}"),
            KpiMetric(label="Cohen's d", value=f"{abs(r['d']):.3f}", sub=f"Mean = {r['mean']:.3f}"),
            KpiMetric(label="Sample Size", value=str(r["n"]), sub=f"SD = {r['sd']:.3f}"),
        ]
        narrative = (
            f"A one-sample t-test compared {r['col']} (M = {r['mean']:.2f}, SD = {r['sd']:.2f}, N = {r['n']}) against "
            f"μ₀ = {req.mu0:g}, yielding t({r['df']}) = {r['t']:.2f}, p {('= ' + fmt_p(r['p'])) if r['p'] >= 0.001 else fmt_p(r['p'])}, "
            f"Cohen's d = {r['d']:.2f}."
        )

    bridge = DesignBridgeSpec(
        test_family="t_one_sample",
        total_n=top["n"],
        effect_size=round(max(abs(top["d"]), 0.05), 3),
        effect_label=f"Observed |d| = {abs(top['d']):.3f}" + (f" ({top['col']})" if multi else ""),
    )
    return AnalysisResult(
        analysis_type="t_one_sample",
        analysis_label=f"One-Sample t-Test{'s (' + str(len(records)) + ' Variables)' if multi else ''}",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[table],
        assumptions=assumptions[:12],
        narrative=narrative,
        design_bridge=bridge,
    )


def run_mann_whitney(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    cols = _resolve_outcomes(req, exclude=req.group_var)
    if not cols:
        raise ValueError("Mann–Whitney U test requires at least one outcome variable.")
    if not req.group_var:
        return _ungrouped_summary_fallback(ds, req, cols, "mann_whitney", "Mann–Whitney U Test", parametric=False)
    require_columns(ds.df, [*cols, req.group_var])

    records: list[dict[str, Any]] = []
    g1_hdr, g2_hdr = "Group 1", "Group 2"
    for col in cols:
        sub = ds.df[[col, req.group_var]].copy()
        sub[col] = coerce_numeric(sub[col], col)
        sub = sub.dropna()
        (g1, x1), (g2, x2), _ = _extract_two_groups(
            sub, col, req.group_var, req.group_level_1, req.group_level_2, "Mann–Whitney U"
        )
        g1_hdr, g2_hdr = g1, g2
        res = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        u_stat, p_val = float(res.statistic), float(res.pvalue)
        n1, n2 = len(x1), len(x2)
        r_rb = 1.0 - (2.0 * u_stat) / (n1 * n2)
        records.append(
            {
                "col": col,
                "g1": g1,
                "g2": g2,
                "n1": n1,
                "n2": n2,
                "med1": float(np.median(x1)),
                "iqr1": float(np.percentile(x1, 75) - np.percentile(x1, 25)),
                "med2": float(np.median(x2)),
                "iqr2": float(np.percentile(x2, 75) - np.percentile(x2, 25)),
                "u": u_stat,
                "p": p_val,
                "r_rb": r_rb,
            }
        )

    multi = len(records) > 1
    adj_ps = holm_adjust([r["p"] for r in records]) if multi else [records[0]["p"]]

    if multi:
        table = ResultTable(
            title=f"Mann–Whitney U Tests Across {len(records)} Outcomes ({g1_hdr} vs. {g2_hdr})",
            columns=["Outcome", f"{g1_hdr} Mdn [IQR]", f"{g2_hdr} Mdn [IQR]", "U", "p", "p (Holm)", "Rank-Biserial r"],
            rows=[
                [
                    r["col"],
                    f"{r['med1']:.2f} [{r['iqr1']:.2f}] (n={r['n1']})",
                    f"{r['med2']:.2f} [{r['iqr2']:.2f}] (n={r['n2']})",
                    f"{r['u']:.1f}",
                    fmt_p(r["p"]),
                    fmt_p(ph),
                    fmt_num(r["r_rb"]),
                ]
                for r, ph in zip(records, adj_ps)
            ],
            align=["left", "right", "right", "right", "right", "right", "right"],
        )
        n_sig = sum(1 for r in records if r["p"] < req.alpha)
        n_sig_h = sum(1 for ph in adj_ps if ph < req.alpha)
        top = max(records, key=lambda r: abs(r["r_rb"]))
        n_used = max(r["n1"] + r["n2"] for r in records)
        kpis = [
            KpiMetric(label="Outcomes Tested", value=str(len(records)), sub=f"{g1_hdr} vs. {g2_hdr}"),
            KpiMetric(label="Significant (p < α)", value=f"{n_sig} / {len(records)}", sub=f"{n_sig_h} after Holm adj."),
            KpiMetric(label="Largest |r_rb|", value=f"{abs(top['r_rb']):.3f}", sub=top["col"]),
            KpiMetric(label="Max Sample Size", value=f"{n_used:,}", sub="Two-sided"),
        ]
        narrative = (
            f"Simultaneous Mann–Whitney U tests compared {len(records)} outcomes ({', '.join(cols)}) between "
            f"{g1_hdr} and {g2_hdr}; {n_sig} reached α = {req.alpha:g} uncorrected ({n_sig_h} after Holm adjustment)."
        )
    else:
        r = records[0]
        n_used = r["n1"] + r["n2"]
        table = ResultTable(
            title=f"Mann–Whitney U Test ({r['col']} by {req.group_var})",
            columns=["Group 1 (Median [IQR])", "Group 2 (Median [IQR])", "U", "p", "Rank-Biserial r"],
            rows=[
                [
                    f"{r['g1']}: {r['med1']:.2f} [{r['iqr1']:.2f}] (n={r['n1']})",
                    f"{r['g2']}: {r['med2']:.2f} [{r['iqr2']:.2f}] (n={r['n2']})",
                    f"{r['u']:.1f}",
                    fmt_p(r["p"]),
                    fmt_num(r["r_rb"]),
                ]
            ],
            align=["left", "left", "right", "right", "right"],
        )
        kpis = [
            KpiMetric(label="Mann–Whitney U", value=f"{r['u']:.1f}", sub=f"n1={r['n1']}, n2={r['n2']}"),
            KpiMetric(label="p-value", value=fmt_p(r["p"]), sub="Two-sided"),
            KpiMetric(label="Rank-Biserial r", value=f"{abs(r['r_rb']):.3f}", sub=f"Signed r = {r['r_rb']:.3f}"),
            KpiMetric(label="Median Diff", value=f"{r['med1'] - r['med2']:.3f}", sub=f"{r['g1']} − {r['g2']}"),
        ]
        narrative = (
            f"A Mann–Whitney U test compared {r['col']} between {r['g1']} (Mdn = {r['med1']:.2f}, n = {r['n1']}) "
            f"and {r['g2']} (Mdn = {r['med2']:.2f}, n = {r['n2']}), yielding U = {r['u']:.1f}, "
            f"p {('= ' + fmt_p(r['p'])) if r['p'] >= 0.001 else fmt_p(r['p'])}, rank-biserial r = {r['r_rb']:.2f}."
        )
    mw_plot: dict[str, Any] | None = None
    mw_bridge: DesignBridgeSpec | None = None
    if not multi and records:
        r0 = records[0]
        sub0 = ds.df[[r0["col"], req.group_var]].copy()
        sub0[r0["col"]] = coerce_numeric(sub0[r0["col"]], r0["col"])
        sub0 = sub0.dropna()
        (_, x1_p), (_, x2_p), _ = _extract_two_groups(
            sub0, r0["col"], req.group_var, req.group_level_1, req.group_level_2, "Mann–Whitney U"
        )
        mw_plot = _raincloud_plot_data(
            f"Distribution (Raincloud): {r0['col']} by {req.group_var}",
            r0["col"],
            [(format_level_label(req.group_var, r0["g1"], ds.value_labels), x1_p), (format_level_label(req.group_var, r0["g2"], ds.value_labels), x2_p)],
        )
        r_abs = min(abs(r0["r_rb"]), 0.95)
        approx_d = 2.0 * r_abs / math.sqrt(max(1.0 - r_abs**2, 1e-4))
        mw_bridge = DesignBridgeSpec(
            test_family="mann_whitney",
            total_n=n_used,
            effect_size=round(min(max(approx_d, 0.05), 3.0), 3),
            effect_label=f"Approx. |d| = {approx_d:.3f} (from r_rb = {r0['r_rb']:.2f})",
            extra_params={"allocation_ratio": round(r0["n2"] / max(r0["n1"], 1), 2)},
        )
    return AnalysisResult(
        analysis_type="mann_whitney",
        analysis_label=f"Mann–Whitney U Test{'s (' + str(len(records)) + ' Outcomes)' if multi else ' (Non-Parametric)'}",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[table],
        narrative=narrative,
        plot_data=mw_plot,
        design_bridge=mw_bridge,
    )


def run_wilcoxon(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.var1 or not req.var2:
        raise ValueError("Wilcoxon signed-rank test requires 'var1' and 'var2'.")
    require_columns(ds.df, [req.var1, req.var2])
    sub = pd.DataFrame(
        {"v1": coerce_numeric(ds.df[req.var1], req.var1), "v2": coerce_numeric(ds.df[req.var2], req.var2)}
    ).dropna()
    diffs = (sub["v1"] - sub["v2"]).to_numpy(dtype=float)
    nz = diffs[diffs != 0]
    if len(nz) < 2:
        raise ValueError("Insufficient non-zero paired differences for Wilcoxon signed-rank test.")
    res = stats.wilcoxon(sub["v1"], sub["v2"])
    w_stat = float(res.statistic)
    p_val = float(res.pvalue)
    n_nz = len(nz)
    # Matched-pairs rank-biserial correlation
    r_rb = 1.0 - (2.0 * w_stat) / (n_nz * (n_nz + 1) / 2.0)

    table = ResultTable(
        title=f"Wilcoxon Signed-Rank Test ({req.var1} vs. {req.var2})",
        columns=["Pair", "N Pairs", "Non-Zero", "Median Δ", "W", "p", "Rank-Biserial r"],
        rows=[
            [
                f"{req.var1} − {req.var2}",
                len(sub),
                n_nz,
                fmt_num(float(np.median(diffs))),
                f"{w_stat:.1f}",
                fmt_p(p_val),
                fmt_num(r_rb),
            ]
        ],
        align=["left"] + ["right"] * 6,
    )
    kpis = [
        KpiMetric(label="Wilcoxon W", value=f"{w_stat:.1f}", sub=f"N = {len(sub)} pairs"),
        KpiMetric(label="p-value", value=fmt_p(p_val), sub="Two-sided"),
        KpiMetric(label="Rank-Biserial r", value=f"{abs(r_rb):.3f}", sub=f"Median Δ = {np.median(diffs):.3f}"),
    ]
    narrative = (
        f"A Wilcoxon signed-rank test comparing {req.var1} (Mdn = {np.median(sub['v1']):.2f}) and "
        f"{req.var2} (Mdn = {np.median(sub['v2']):.2f}) across N = {len(sub)} pairs yielded "
        f"W = {w_stat:.1f}, p {('= ' + fmt_p(p_val)) if p_val >= 0.001 else fmt_p(p_val)}, r_rb = {r_rb:.2f}."
    )
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    obs_dz = abs(float(np.mean(diffs)) / sd_diff) if sd_diff > 0 else 0.3
    wilc_bridge = DesignBridgeSpec(
        test_family="wilcoxon_signed",
        total_n=len(sub),
        effect_size=round(min(max(obs_dz, 0.05), 3.0), 3),
        effect_label=f"Observed |d_z| = {obs_dz:.3f} (r_rb = {r_rb:.2f})",
    )
    return AnalysisResult(
        analysis_type="wilcoxon",
        analysis_label="Wilcoxon Signed-Rank Test (Non-Parametric)",
        category="standard",
        dataset_name=ds.name,
        n_used=len(sub),
        n_dropped=len(ds.df) - len(sub),
        kpis=kpis,
        tables=[table],
        narrative=narrative,
        design_bridge=wilc_bridge,
    )


def run_kruskal_wallis(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    cols = _resolve_outcomes(req, exclude=req.group_var)
    if not cols:
        raise ValueError("Kruskal–Wallis test requires at least one outcome variable.")
    if not req.group_var:
        return _ungrouped_summary_fallback(ds, req, cols, "kruskal_wallis", "Kruskal–Wallis H Test", parametric=False)
    require_columns(ds.df, [*cols, req.group_var])

    omni_records: list[dict[str, Any]] = []
    dunn_tables: list[ResultTable] = []
    single_summary_table: ResultTable | None = None

    for col in cols:
        sub = ds.df[[col, req.group_var]].copy()
        sub[col] = coerce_numeric(sub[col], col)
        sub = sub.dropna()
        grouped = [(str(k), g[col].to_numpy(dtype=float)) for k, g in sub.groupby(req.group_var, observed=False)]
        if len(grouped) < 2:
            raise ValueError(f"Kruskal–Wallis requires at least 2 groups for '{col}'.")

        arrays = [arr for _, arr in grouped]
        h_stat, p_val = stats.kruskal(*arrays)
        h_stat, p_val = float(h_stat), float(p_val)
        n_total = len(sub)
        k = len(grouped)
        df = k - 1
        eps_sq = max(0.0, (h_stat - k + 1) / (n_total - k)) if n_total > k else 0.0

        all_vals = sub[col].to_numpy(dtype=float)
        ranks = stats.rankdata(all_vals)
        _, tie_counts = np.unique(all_vals, return_counts=True)
        tie_corr = float(np.sum(tie_counts**3 - tie_counts)) / (12.0 * (n_total - 1)) if n_total > 1 else 0.0
        rank_var_base = n_total * (n_total + 1) / 12.0 - tie_corr

        sub_ranked = sub.assign(_rank=ranks)
        grp_rank_info = {
            str(name): (len(g), float(g["_rank"].mean()), float(np.median(g[col])))
            for name, g in sub_ranked.groupby(req.group_var, observed=False)
        }

        pair_names: list[tuple[str, str]] = []
        raw_ps: list[float] = []
        z_vals: list[float] = []
        mean_rank_diffs: list[float] = []
        for (g1, _), (g2, _) in itertools.combinations(grouped, 2):
            n1, r1, _ = grp_rank_info[g1]
            n2, r2, _ = grp_rank_info[g2]
            se = math.sqrt(max(rank_var_base * (1.0 / n1 + 1.0 / n2), 1e-12))
            z = (r1 - r2) / se
            p_raw = float(2.0 * stats.norm.sf(abs(z)))
            pair_names.append((g1, g2))
            z_vals.append(z)
            mean_rank_diffs.append(r1 - r2)
            raw_ps.append(p_raw)

        adj_ps_dunn = holm_adjust(raw_ps)
        dunn_rows = [
            [f"{g1} vs. {g2}", fmt_num(diff, 2), fmt_num(z, 3), fmt_p(pr), fmt_p(pa)]
            for (g1, g2), diff, z, pr, pa in zip(pair_names, mean_rank_diffs, z_vals, raw_ps, adj_ps_dunn)
        ]
        dunn_tables.append(
            ResultTable(
                title=f"Dunn's Pairwise Post-Hoc ({col}, Holm–Bonferroni Adjusted)",
                columns=["Comparison", "Mean Rank Diff", "z", "p (raw)", "p (Holm)"],
                rows=dunn_rows,
                align=["left", "right", "right", "right", "right"],
            )
        )
        if len(cols) == 1:
            summary_rows = [
                [name, grp_rank_info[name][0], fmt_num(grp_rank_info[name][2]), fmt_num(float(np.percentile(arr, 75) - np.percentile(arr, 25))), fmt_num(grp_rank_info[name][1], 2)]
                for name, arr in grouped
            ]
            single_summary_table = ResultTable(
                title=f"Group Rank & Median Summary ({col} by {req.group_var})",
                columns=["Group", "n", "Median", "IQR", "Mean Rank"],
                rows=summary_rows,
                align=["left", "right", "right", "right", "right"],
            )
        omni_records.append({"col": col, "n": n_total, "k": k, "df": df, "h": h_stat, "p": p_val, "eps_sq": eps_sq})

    multi = len(omni_records) > 1
    if multi:
        adj_omni = holm_adjust([r["p"] for r in omni_records])
        omni_table = ResultTable(
            title=f"Kruskal–Wallis Omnibus Tests Across {len(omni_records)} Outcomes by {req.group_var}",
            columns=["Outcome", "N", "H", "df", "p", "p (Holm)", "ε²"],
            rows=[
                [r["col"], r["n"], fmt_num(r["h"], 3), r["df"], fmt_p(r["p"]), fmt_p(ph), fmt_num(r["eps_sq"], 3)]
                for r, ph in zip(omni_records, adj_omni)
            ],
            align=["left"] + ["right"] * 6,
        )
        tables = [omni_table, *dunn_tables]
        n_sig = sum(1 for r in omni_records if r["p"] < req.alpha)
        n_sig_h = sum(1 for ph in adj_omni if ph < req.alpha)
        top = max(omni_records, key=lambda r: r["eps_sq"])
        n_used = max(r["n"] for r in omni_records)
        kpis = [
            KpiMetric(label="Outcomes Tested", value=str(len(omni_records)), sub=f"Grouped by {req.group_var}"),
            KpiMetric(label="Significant (p < α)", value=f"{n_sig} / {len(omni_records)}", sub=f"{n_sig_h} after Holm adj."),
            KpiMetric(label="Largest ε²", value=f"{top['eps_sq']:.3f}", sub=top["col"]),
            KpiMetric(label="Groups / N", value=f"{top['k']} / {n_used}", sub="With Dunn post-hocs"),
        ]
        narrative = (
            f"Simultaneous Kruskal–Wallis rank tests evaluated {len(omni_records)} outcomes ({', '.join(cols)}) "
            f"across {req.group_var}; {n_sig} reached α = {req.alpha:g} uncorrected ({n_sig_h} after Holm adjustment)."
        )
    else:
        r = omni_records[0]
        n_used = r["n"]
        assert single_summary_table is not None
        tables = [single_summary_table, *dunn_tables]
        kpis = [
            KpiMetric(label="Kruskal–Wallis H", value=f"{r['h']:.3f}", sub=f"df = {r['df']}"),
            KpiMetric(label="p-value", value=fmt_p(r["p"]), sub="Omnibus rank test"),
            KpiMetric(label="Epsilon-Squared (ε²)", value=f"{r['eps_sq']:.3f}", sub="Non-parametric effect size"),
            KpiMetric(label="Groups / N", value=f"{r['k']} / {n_used}", sub="With Dunn post-hoc"),
        ]
        narrative = (
            f"A Kruskal–Wallis test indicated a {'statistically significant' if r['p'] < req.alpha else 'non-significant'} "
            f"difference in {r['col']} across the {r['k']} levels of {req.group_var}, H({r['df']}) = {r['h']:.2f}, "
            f"p {('= ' + fmt_p(r['p'])) if r['p'] >= 0.001 else fmt_p(r['p'])}, ε² = {r['eps_sq']:.3f}."
        )
    kw_plot: dict[str, Any] | None = None
    if not multi and omni_records:
        col0 = omni_records[0]["col"]
        sub0 = ds.df[[col0, req.group_var]].copy()
        sub0[col0] = coerce_numeric(sub0[col0], col0)
        sub0 = sub0.dropna()
        kw_groups = [
            (format_level_label(req.group_var, name, ds.value_labels), g[col0].to_numpy(dtype=float))
            for name, g in sub0.groupby(req.group_var, observed=False)
        ]
        kw_plot = _raincloud_plot_data(f"Distribution (Raincloud): {col0} by {req.group_var}", col0, kw_groups)
    return AnalysisResult(
        analysis_type="kruskal_wallis",
        analysis_label=f"Kruskal–Wallis H Test{'s (' + str(len(omni_records)) + ' Outcomes)' if multi else ' & Dunn Post-Hoc'}",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=kw_plot,
    )


def run_correlation(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    # Multi-variable correlation matrix when >= 3 variables are selected via req.outcomes
    matrix_vars = list(dict.fromkeys(req.outcomes)) if req.outcomes else []
    if len(matrix_vars) == 2 and (not req.var1 or not req.var2):
        var1, var2 = matrix_vars[0], matrix_vars[1]
    elif len(matrix_vars) >= 3:
        require_columns(ds.df, matrix_vars)
        sub_m = pd.DataFrame({c: coerce_numeric(ds.df[c], c) for c in matrix_vars}).dropna()
        n_used = len(sub_m)
        if n_used < 4:
            raise ValueError("Correlation matrix requires at least 4 complete rows.")
        k = len(matrix_vars)
        method = req.corr_method
        if method == "pearson":
            sym, name = "r", "Pearson's r"
        elif method == "spearman":
            sym, name = "ρ_s", "Spearman's ρ_s"
        else:
            sym, name = "τ_b", "Kendall's τ_b"

        r_mat = np.ones((k, k), dtype=float)
        p_mat = np.zeros((k, k), dtype=float)
        pair_records: list[tuple[str, float, float]] = []
        raw_ps: list[float] = []
        for i in range(k):
            xi = sub_m[matrix_vars[i]].to_numpy(dtype=float)
            for j in range(i + 1, k):
                xj = sub_m[matrix_vars[j]].to_numpy(dtype=float)
                if method == "pearson":
                    c_ij, p_ij = stats.pearsonr(xi, xj)
                elif method == "spearman":
                    c_ij, p_ij = stats.spearmanr(xi, xj)
                else:
                    c_ij, p_ij = stats.kendalltau(xi, xj)
                c_f, p_f = float(c_ij), float(p_ij)
                r_mat[i, j] = r_mat[j, i] = c_f if math.isfinite(c_f) else 0.0
                p_mat[i, j] = p_mat[j, i] = p_f if math.isfinite(p_f) else 1.0
                pair_records.append((f"{matrix_vars[i]} × {matrix_vars[j]}", c_f, p_f))
                raw_ps.append(p_f if math.isfinite(p_f) else 1.0)

        adj_ps = holm_adjust(raw_ps)
        mat_rows: list[list[Any]] = []
        for i, col in enumerate(matrix_vars):
            row: list[Any] = [col]
            for j in range(k):
                if i == j:
                    row.append("1.000")
                else:
                    sig = "***" if p_mat[i, j] < 0.001 else ("**" if p_mat[i, j] < 0.01 else ("*" if p_mat[i, j] < 0.05 else ""))
                    row.append(f"{fmt_num(r_mat[i, j], 3)}{sig}")
            mat_rows.append(row)

        pair_rows = [
            [lbl, n_used, fmt_num(c_f, 3), fmt_num(c_f**2, 3), fmt_p(p_f), fmt_p(pa)]
            for (lbl, c_f, p_f), pa in zip(pair_records, adj_ps)
        ]
        strongest = max(pair_records, key=lambda x: abs(x[1]) if math.isfinite(x[1]) else -1.0)
        n_sig_holm = sum(1 for pa in adj_ps if pa < req.alpha)

        tables = [
            ResultTable(
                title=f"Correlation Matrix ({name}, Listwise N = {n_used})",
                columns=["Variable", *matrix_vars],
                rows=mat_rows,
                align=["left"] + ["right"] * k,
                note="* p < .05, ** p < .01, *** p < .001 (two-tailed, unadjusted).",
            ),
            ResultTable(
                title=f"Pairwise Correlations with Holm-Adjusted p-Values ({name})",
                columns=["Pair", "N", sym, f"{sym}²", "p (raw)", "p (Holm)"],
                rows=pair_rows,
                align=["left", "right", "right", "right", "right", "right"],
            ),
        ]
        kpis = [
            KpiMetric(label="Variables / Pairs", value=f"{k} / {len(pair_records)}", sub=name),
            KpiMetric(label="Strongest Pair", value=f"{sym} = {fmt_num(strongest[1], 3)}", sub=strongest[0]),
            KpiMetric(label="Significant (Holm)", value=f"{n_sig_holm} / {len(pair_records)}", sub=f"α = {req.alpha:g}"),
            KpiMetric(label="Listwise N", value=f"{n_used:,}", sub=f"{len(ds.df) - n_used} dropped"),
        ]
        narrative = (
            f"A {name} correlation matrix was computed across {k} variables ({len(pair_records)} unique pairs; listwise N = {n_used}). "
            f"After Holm–Bonferroni adjustment, {n_sig_holm} of {len(pair_records)} correlations were statistically significant at α = {req.alpha:g}. "
            f"The strongest association was between {strongest[0]} ({sym} = {fmt_num(strongest[1], 3)}, p {('= ' + fmt_p(strongest[2])) if strongest[2] >= 0.001 else fmt_p(strongest[2])})."
        )
        plot_data = {
            "type": "heatmap",
            "title": f"{name} Correlation Matrix (N = {n_used})",
            "labels": matrix_vars,
            "matrix": [[round(float(r_mat[i, j]), 3) for j in range(k)] for i in range(k)],
        }
        return AnalysisResult(
            analysis_type="correlation",
            analysis_label=f"Correlation Matrix ({name})",
            category="standard",
            dataset_name=ds.name,
            n_used=n_used,
            n_dropped=len(ds.df) - n_used,
            kpis=kpis,
            tables=tables,
            narrative=narrative,
            plot_data=plot_data,
        )
    else:
        if not req.var1 or not req.var2:
            raise ValueError("Correlation analysis requires 'var1' and 'var2' (or 2+ variables in 'outcomes').")
        var1, var2 = req.var1, req.var2

    require_columns(ds.df, [var1, var2])
    sub = pd.DataFrame(
        {"x": coerce_numeric(ds.df[var1], var1), "y": coerce_numeric(ds.df[var2], var2)}
    ).dropna()
    n_used = len(sub)
    if n_used < 4:
        raise ValueError("Correlation requires at least 4 complete pairs.")

    x = sub["x"].to_numpy(dtype=float)
    y = sub["y"].to_numpy(dtype=float)
    method = req.corr_method
    if method == "pearson":
        coef, p_val = stats.pearsonr(x, y)
        sym, name = "r", "Pearson's r"
        bridge_fam = "correlation_pearson"
    elif method == "spearman":
        coef, p_val = stats.spearmanr(x, y)
        sym, name = "ρ_s", "Spearman's ρ_s"
        bridge_fam = "correlation_spearman"
    else:
        coef, p_val = stats.kendalltau(x, y)
        sym, name = "τ_b", "Kendall's τ_b"
        bridge_fam = None

    coef, p_val = float(coef), float(p_val)
    # Fisher-z 95% CI for Pearson & Spearman (Bonett & Wright SE for Spearman)
    ci_str = "—"
    if method in ("pearson", "spearman") and abs(coef) < 0.9999:
        z_est = math.atanh(coef)
        se = math.sqrt((1.0 + 0.5 * coef**2) / (n_used - 3)) if method == "spearman" else 1.0 / math.sqrt(n_used - 3)
        z_crit = float(stats.norm.ppf(1.0 - req.alpha / 2.0))
        ci_lo = math.tanh(z_est - z_crit * se)
        ci_hi = math.tanh(z_est + z_crit * se)
        ci_str = f"[{ci_lo:.3f}, {ci_hi:.3f}]"

    table = ResultTable(
        title=f"Bivariate Correlation ({name})",
        columns=["Pair", "N", sym, "R² / Shared Var", "95% CI", "p"],
        rows=[[f"{var1} × {var2}", n_used, fmt_num(coef), fmt_num(coef**2), ci_str, fmt_p(p_val)]],
        align=["left", "right", "right", "right", "right", "right"],
    )
    kpis = [
        KpiMetric(label=name, value=f"{coef:.3f}", sub=f"95% CI {ci_str}"),
        KpiMetric(label="p-value", value=fmt_p(p_val), sub="Two-tailed"),
        KpiMetric(label="Shared Variance", value=f"{coef**2 * 100:.1f}%", sub=f"{sym}² = {coef**2:.3f}"),
        KpiMetric(label="Pairs (N)", value=str(n_used), sub=f"{len(ds.df) - n_used} dropped"),
    ]
    assumptions = [shapiro_check(x, f"Shapiro–Wilk ({var1})"), shapiro_check(y, f"Shapiro–Wilk ({var2})")]
    narrative = (
        f"A {name} correlation between {var1} and {var2} (N = {n_used}) showed "
        f"{sym} = {coef:.3f} (95% CI {ci_str}), p {('= ' + fmt_p(p_val)) if p_val >= 0.001 else fmt_p(p_val)}."
    )

    # Sample up to 250 scatter points + OLS trendline for visual clarity
    idx = np.linspace(0, n_used - 1, min(n_used, 250), dtype=int)
    slope, intercept = np.polyfit(x, y, 1)
    plot_data = {
        "type": "scatter",
        "title": f"{var2} vs. {var1} ({sym} = {coef:.3f})",
        "x_label": var1,
        "y_label": var2,
        "points": [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx],
        "trendline": [
            {"x": round(float(np.min(x)), 4), "y": round(float(intercept + slope * np.min(x)), 4)},
            {"x": round(float(np.max(x)), 4), "y": round(float(intercept + slope * np.max(x)), 4)},
        ],
    }
    bridge = (
        DesignBridgeSpec(
            test_family=bridge_fam,
            total_n=n_used,
            effect_size=round(min(max(abs(coef), 0.05), 0.95), 3),
            effect_label=f"Observed |{sym}| = {abs(coef):.3f}",
        )
        if bridge_fam
        else None
    )
    return AnalysisResult(
        analysis_type="correlation",
        analysis_label=f"Bivariate Correlation ({name})",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[table],
        assumptions=assumptions,
        narrative=narrative,
        plot_data=plot_data,
        design_bridge=bridge,
    )


def _goodman_kruskal_gamma(arr: np.ndarray) -> float | None:
    """Exact Goodman–Kruskal Gamma for an ordered R x C contingency matrix."""
    r, c = arr.shape
    if r < 2 or c < 2:
        return None
    concordant = 0.0
    discordant = 0.0
    for i in range(r):
        for j in range(c):
            nij = float(arr[i, j])
            if nij == 0.0:
                continue
            if i + 1 < r and j + 1 < c:
                concordant += nij * float(np.sum(arr[i + 1 :, j + 1 :]))
            if i + 1 < r and j > 0:
                discordant += nij * float(np.sum(arr[i + 1 :, :j]))
    denom = concordant + discordant
    if denom <= 0.0:
        return None
    return float((concordant - discordant) / denom)


def _is_ordered_series(ds: StoredDataset, col: str, ser: pd.Series) -> bool:
    """True when column is numeric/ordinal (or binary, which is trivially ordered)."""
    meas = ds.variable_measures.get(col, "").lower()
    if meas == "ordinal":
        return True
    if pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser):
        return True
    return int(ser.dropna().nunique()) == 2


def _format_crosstab_cell(
    obs: int,
    exp: float,
    row_tot: float,
    col_tot: float,
    grand_tot: float,
    cell_opts: set[str],
) -> str:
    parts = [f"{obs:,}"]
    extras: list[str] = []
    if "expected" in cell_opts:
        extras.append(f"E={exp:.1f}")
    if "row_pct" in cell_opts:
        pct = (obs / row_tot * 100.0) if row_tot > 0 else 0.0
        extras.append(f"{pct:.1f}% R" if len(cell_opts) > 1 else f"{pct:.1f}%")
    if "col_pct" in cell_opts:
        pct = (obs / col_tot * 100.0) if col_tot > 0 else 0.0
        extras.append(f"{pct:.1f}% C" if len(cell_opts) > 1 else f"{pct:.1f}%")
    if "total_pct" in cell_opts:
        pct = (obs / grand_tot * 100.0) if grand_tot > 0 else 0.0
        extras.append(f"{pct:.1f}% T" if len(cell_opts) > 1 else f"{pct:.1f}%")
    if "std_resid" in cell_opts and exp > 0:
        z = (obs - exp) / math.sqrt(exp)
        star = "*" if abs(z) > 1.96 else ""
        extras.append(f"z={z:+.2f}{star}")
    if extras:
        parts.append(f"({', '.join(extras)})")
    return " ".join(parts)


def run_crosstabs(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    """SPSS-style Cross-Tabulation workbench for any nominal and ordinal variables.

    Supports:
    - Row(s) × Column(s) multi-selection
    - All-pairs mode when only Row variables (or only Column variables) are selected
    - Optional 3-way Layer / Stratification variable
    - Cell display toggles (Row %, Col %, Total %, Expected counts, Std. residuals)
    - Nominal (Pearson χ², Likelihood-Ratio G², Fisher's exact, Cramér's V, φ) and
      Ordinal (Kendall's τ_b, Goodman–Kruskal γ, Spearman's ρ_s) association measures.
    """
    layer = req.layer_var or None
    row_vars = [v for v in dict.fromkeys(req.row_vars) if v != layer]
    col_vars = [v for v in dict.fromkeys(req.col_vars) if v != layer]

    # Backward-compatible fallback if var1/var2 passed
    if not row_vars and req.var1 and req.var1 != layer:
        row_vars = [req.var1]
    if not col_vars and req.var2 and req.var2 != layer:
        col_vars = [req.var2]

    pairs: list[tuple[str, str]] = []
    if row_vars and col_vars:
        seen_pairs: set[tuple[str, str]] = set()
        for r_v in row_vars:
            for c_v in col_vars:
                if r_v != c_v and (r_v, c_v) not in seen_pairs:
                    seen_pairs.add((r_v, c_v))
                    pairs.append((r_v, c_v))
    elif len(row_vars) >= 2:
        pairs = list(itertools.combinations(row_vars, 2))
    elif len(col_vars) >= 2:
        pairs = list(itertools.combinations(col_vars, 2))

    if not pairs:
        raise ValueError(
            "Select at least 2 nominal/ordinal variables (either Row × Column variables, "
            "or ≥ 2 variables in Rows for all-pairs cross-tabulations)."
        )

    needed_cols = list(dict.fromkeys([c for p in pairs for c in p] + ([layer] if layer else [])))
    require_columns(ds.df, needed_cols)

    cell_opts = set(req.crosstab_cells or ["row_pct"])
    max_detail_tables = 24
    notes: list[str] = []
    assumptions: list[AssumptionCheck] = []
    summary_records: list[dict[str, Any]] = []
    detail_tables: list[ResultTable] = []
    first_plot_data: dict[str, Any] | None = None
    max_n_used = 0

    def _build_one_table(df_slice: pd.DataFrame, r_var: str, c_var: str, layer_suffix: str = "") -> None:
        nonlocal first_plot_data, max_n_used
        sub = df_slice[[r_var, c_var]].dropna()
        if sub.empty:
            return
        ct = pd.crosstab(sub[r_var], sub[c_var])
        r, c = ct.shape
        if r < 2 or c < 2:
            notes.append(f"Skipped {r_var} × {c_var}{layer_suffix}: requires at least 2 observed levels in each variable.")
            return

        arr = ct.to_numpy(dtype=float)
        n_total = int(arr.sum())
        max_n_used = max(max_n_used, n_total)

        chi2, p_val, df, expected = stats.chi2_contingency(arr, correction=False)
        chi2, p_val, df = float(chi2), float(p_val), int(df)
        try:
            g2_res = stats.chi2_contingency(arr, correction=False, lambda_="log-likelihood")
            g2_stat = float(g2_res[0])
        except Exception:
            g2_stat = float("nan")

        cramers_v = math.sqrt(chi2 / (n_total * min(r - 1, c - 1))) if n_total > 0 else 0.0
        cohens_w = math.sqrt(chi2 / n_total) if n_total > 0 else 0.0
        fisher_p: float | None = None
        if r == 2 and c == 2:
            _, fp = stats.fisher_exact(arr)
            fisher_p = float(fp)

        # Ordinal measures when both variables are ordered / numeric-coded / binary
        tau_b: float | None = None
        gamma_val: float | None = None
        if _is_ordered_series(ds, r_var, sub[r_var]) and _is_ordered_series(ds, c_var, sub[c_var]):
            r_codes = pd.Categorical(sub[r_var], ordered=True).codes
            c_codes = pd.Categorical(sub[c_var], ordered=True).codes
            tb = stats.kendalltau(r_codes, c_codes)
            if math.isfinite(float(tb.statistic)):
                tau_b = float(tb.statistic)
            g_val = _goodman_kruskal_gamma(arr)
            if g_val is not None and math.isfinite(g_val):
                gamma_val = g_val

        min_exp = float(np.min(expected))
        if len(assumptions) < 12:
            pct_lt5 = float(np.mean(expected < 5.0) * 100.0)
            assumptions.append(
                AssumptionCheck(
                    name=f"Expected Counts ({r_var} × {c_var}{layer_suffix})",
                    statistic=f"Min E = {min_exp:.2f}",
                    status="ok" if min_exp >= 5.0 else "warning",
                    detail=(
                        "All expected cell counts ≥ 5."
                        if min_exp >= 5.0
                        else f"{pct_lt5:.1f}% of cells have expected count < 5; interpret χ² cautiously."
                    ),
                )
            )

        summary_records.append(
            {
                "label": f"{r_var} × {c_var}{layer_suffix}",
                "r_var": r_var,
                "c_var": c_var,
                "n": n_total,
                "dims": f"{r}×{c}",
                "chi2": chi2,
                "g2": g2_stat,
                "df": df,
                "p": p_val,
                "fisher_p": fisher_p,
                "v": cramers_v,
                "w": cohens_w,
                "tau_b": tau_b,
                "gamma": gamma_val,
            }
        )

        row_labels = [format_level_label(r_var, rl, ds.value_labels) for rl in ct.index]
        col_labels = [format_level_label(c_var, cl, ds.value_labels) for cl in ct.columns]

        if len(detail_tables) < max_detail_tables:
            row_totals = arr.sum(axis=1)
            col_totals = arr.sum(axis=0)
            body_rows: list[list[Any]] = []
            for i, r_lbl in enumerate(row_labels):
                r_cells: list[Any] = [r_lbl]
                for j in range(c):
                    r_cells.append(
                        _format_crosstab_cell(
                            int(arr[i, j]),
                            float(expected[i, j]),
                            float(row_totals[i]),
                            float(col_totals[j]),
                            float(n_total),
                            cell_opts,
                        )
                    )
                r_pct_tot = float(row_totals[i]) / n_total * 100.0 if n_total > 0 else 0.0
                r_cells.append(f"{int(row_totals[i]):,} ({r_pct_tot:.1f}%)")
                body_rows.append(r_cells)

            # Column Totals row
            tot_row: list[Any] = ["Total"]
            for j in range(c):
                c_pct = float(col_totals[j]) / n_total * 100.0 if n_total > 0 else 0.0
                tot_row.append(f"{int(col_totals[j]):,} ({c_pct:.1f}%)")
            tot_row.append(f"{n_total:,} (100.0%)")
            body_rows.append(tot_row)

            note_parts = [
                f"Pearson χ²({df}) = {chi2:.2f}, p {fmt_p(p_val)}",
                f"G² = {fmt_num(g2_stat, 2)}",
                f"Cramér's V = {cramers_v:.3f}",
            ]
            if fisher_p is not None:
                note_parts.append(f"Fisher's exact p {fmt_p(fisher_p)}")
            if tau_b is not None:
                note_parts.append(f"Kendall's τ_b = {tau_b:.3f}")
            if gamma_val is not None:
                note_parts.append(f"Gamma γ = {gamma_val:.3f}")

            detail_tables.append(
                ResultTable(
                    title=f"Cross-Tabulation: {r_var} × {c_var}{layer_suffix} (N = {n_total:,})",
                    columns=[r_var] + col_labels + ["Row Total"],
                    rows=body_rows,
                    align=["left"] + ["right"] * (c + 1),
                    note="; ".join(note_parts) + ".",
                )
            )

        if first_plot_data is None and r <= 12 and c <= 8:
            prop_series: list[dict[str, Any]] = []
            for j, c_lbl in enumerate(col_labels):
                vals = []
                for i in range(r):
                    rt = float(arr[i].sum())
                    vals.append(round(float(arr[i, j]) / rt * 100.0, 2) if rt > 0 else 0.0)
                prop_series.append({"name": c_lbl, "values": vals})
            first_plot_data = {
                "type": "grouped_bar",
                "title": f"Row Distribution (%): {c_var} within {r_var}{layer_suffix}",
                "x_label": r_var,
                "y_label": "Row Percentage (%)",
                "categories": row_labels,
                "series": prop_series,
            }

    if layer:
        layer_df = ds.df[ds.df[layer].notna()]
        for lay_val, gdf in layer_df.groupby(layer, observed=False):
            lay_lbl = format_level_label(layer, lay_val, ds.value_labels)
            for r_var, c_var in pairs:
                _build_one_table(gdf, r_var, c_var, layer_suffix=f" | {layer} = {lay_lbl}")
    else:
        for r_var, c_var in pairs:
            _build_one_table(ds.df, r_var, c_var)

    if not summary_records:
        raise ValueError("No valid ≥ 2×2 cross-tabulations could be constructed from the selected variables.")

    if len(summary_records) > max_detail_tables:
        notes.append(
            f"All {len(summary_records)} variable pairs are summarized in Table 1; "
            f"detailed contingency tables are shown for the first {max_detail_tables} pairs."
        )

    multi = len(summary_records) > 1
    adj_ps = holm_adjust([rec["p"] for rec in summary_records]) if multi else [summary_records[0]["p"]]

    summary_cols = (
        ["Cross-Tabulation", "Dims", "N", "Pearson χ²", "df", "p", "p (Holm)", "Cramér's V", "Kendall's τ_b", "Gamma (γ)"]
        if multi
        else ["Cross-Tabulation", "Dims", "N", "Pearson χ²", "G²", "df", "p", "Cramér's V", "Kendall's τ_b", "Gamma (γ)"]
    )
    summary_rows = []
    for rec, p_h in zip(summary_records, adj_ps):
        if multi:
            summary_rows.append(
                [
                    rec["label"],
                    rec["dims"],
                    rec["n"],
                    fmt_num(rec["chi2"], 2),
                    rec["df"],
                    fmt_p(rec["p"]),
                    fmt_p(p_h),
                    fmt_num(rec["v"], 3),
                    fmt_num(rec["tau_b"], 3) if rec["tau_b"] is not None else "—",
                    fmt_num(rec["gamma"], 3) if rec["gamma"] is not None else "—",
                ]
            )
        else:
            summary_rows.append(
                [
                    rec["label"],
                    rec["dims"],
                    rec["n"],
                    fmt_num(rec["chi2"], 2),
                    fmt_num(rec["g2"], 2),
                    rec["df"],
                    fmt_p(rec["p"]),
                    fmt_num(rec["v"], 3),
                    fmt_num(rec["tau_b"], 3) if rec["tau_b"] is not None else "—",
                    fmt_num(rec["gamma"], 3) if rec["gamma"] is not None else "—",
                ]
            )

    summary_table = ResultTable(
        title="Cross-Tabulation Association Summary (Nominal & Ordinal Measures)",
        columns=summary_cols,
        rows=summary_rows,
        align=["left", "right"] + ["right"] * (len(summary_cols) - 2),
        note=(
            "Cramér's V measures nominal association; Kendall's τ_b and Goodman–Kruskal γ are reported when both variables are ordered/binary. "
            + ("Holm–Bonferroni adjusted p-values control family-wise error across tables." if multi else "")
        ).strip(),
    )

    tables = [summary_table, *detail_tables] if multi else [*detail_tables, summary_table]
    n_sig = sum(1 for rec in summary_records if rec["p"] < req.alpha)
    n_sig_h = sum(1 for ph in adj_ps if ph < req.alpha)
    top = max(summary_records, key=lambda rec: rec["v"])

    kpis = [
        KpiMetric(label="Tables Built", value=str(len(summary_records)), sub=f"Layer: {layer}" if layer else "Nominal & Ordinal"),
        KpiMetric(label="Significant (p < α)", value=f"{n_sig} / {len(summary_records)}", sub=f"{n_sig_h} after Holm adj." if multi else f"p {fmt_p(summary_records[0]['p'])}"),
        KpiMetric(label="Strongest Cramér's V", value=f"{top['v']:.3f}", sub=top["label"]),
        KpiMetric(label="Max Complete N", value=f"{max_n_used:,}", sub=f"Cell display: {', '.join(sorted(cell_opts))}"),
    ]
    narrative = (
        f"Cross-tabulation analyses examined {len(summary_records)} nominal/ordinal contingency table(s)"
        f"{(' stratified by ' + layer) if layer else ''} in {ds.name} (up to N = {max_n_used:,}). "
        f"{n_sig} of {len(summary_records)} table(s) reached statistical significance at α = {req.alpha:g}"
        f"{(f' ({n_sig_h} after Holm–Bonferroni correction)') if multi else ''}; "
        f"the strongest nominal association was {top['label']} (χ²({top['df']}) = {top['chi2']:.2f}, "
        f"p {('= ' + fmt_p(top['p'])) if top['p'] >= 0.001 else fmt_p(top['p'])}, Cramér's V = {top['v']:.3f})."
    )
    bridge = DesignBridgeSpec(
        test_family="chi_square",
        total_n=top["n"],
        effect_size=round(max(top["w"], 0.05), 3),
        effect_label=f"Observed w = {top['w']:.3f} ({top['label']})",
        extra_params={"numerator_df": top["df"]},
    )
    return AnalysisResult(
        analysis_type="crosstabs",
        analysis_label=f"Cross-Tabulation Tables ({len(summary_records)} Table{'s' if len(summary_records) > 1 else ''})",
        category="standard",
        dataset_name=ds.name,
        n_used=max_n_used,
        n_dropped=len(ds.df) - max_n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        notes=notes,
        narrative=narrative,
        plot_data=first_plot_data,
        design_bridge=bridge,
    )


def run_chi_square(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.var1 or not req.var2:
        raise ValueError("Chi-square contingency test requires 'var1' (rows) and 'var2' (columns).")
    require_columns(ds.df, [req.var1, req.var2])
    sub = ds.df[[req.var1, req.var2]].dropna()
    ct = pd.crosstab(sub[req.var1], sub[req.var2])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError("Chi-square test requires at least a 2×2 contingency table.")

    chi2, p_val, df, expected = stats.chi2_contingency(ct.to_numpy(), correction=False)
    chi2, p_val, df = float(chi2), float(p_val), int(df)
    n_total = int(ct.to_numpy().sum())
    r, c = ct.shape
    cramers_v = math.sqrt(chi2 / (n_total * min(r - 1, c - 1))) if n_total > 0 else 0.0
    cohens_w = math.sqrt(chi2 / n_total) if n_total > 0 else 0.0

    min_exp = float(np.min(expected))
    pct_below_5 = float(np.mean(expected < 5.0) * 100.0)
    assumptions = [
        AssumptionCheck(
            name="Expected Cell Counts",
            statistic=f"Min expected = {min_exp:.2f}",
            status="ok" if min_exp >= 5.0 else "warning",
            detail=(
                "All expected cell counts are ≥ 5."
                if min_exp >= 5.0
                else f"{pct_below_5:.1f}% of cells have expected count < 5; prefer Fisher's exact test."
            ),
        )
    ]

    fisher_p: float | None = None
    if r == 2 and c == 2:
        _, fp = stats.fisher_exact(ct.to_numpy())
        fisher_p = float(fp)

    row_labels = [format_level_label(req.var1, rl, ds.value_labels) for rl in ct.index]
    col_labels = [format_level_label(req.var2, cl, ds.value_labels) for cl in ct.columns]

    obs_rows: list[list[Any]] = []
    prop_series: list[dict[str, Any]] = []
    for j, col_lbl in enumerate(col_labels):
        vals = []
        for i in range(r):
            row_tot = float(ct.iloc[i].sum())
            vals.append(round(float(ct.iloc[i, j]) / row_tot * 100.0, 2) if row_tot > 0 else 0.0)
        prop_series.append({"name": col_lbl, "values": vals})

    for i, row_lbl in enumerate(row_labels):
        row_vals: list[Any] = [row_lbl]
        for j in range(c):
            row_vals.append(f"{int(ct.iloc[i, j])} ({expected[i, j]:.1f})")
        row_vals.append(int(ct.iloc[i].sum()))
        obs_rows.append(row_vals)

    ct_table = ResultTable(
        title=f"Contingency Table: {req.var1} × {req.var2} — Observed (Expected)",
        columns=[req.var1] + col_labels + ["Row Total"],
        rows=obs_rows,
        align=["left"] + ["right"] * (c + 1),
    )
    stat_rows = [["Pearson χ²", fmt_num(chi2, 3), df, fmt_p(p_val), fmt_num(cramers_v, 3), fmt_num(cohens_w, 3)]]
    if fisher_p is not None:
        stat_rows.append(["Fisher's Exact (2×2)", "—", "—", fmt_p(fisher_p), fmt_num(cramers_v, 3), fmt_num(cohens_w, 3)])

    test_table = ResultTable(
        title="Chi-Square Test of Independence",
        columns=["Test", "Statistic", "df", "p", "Cramér's V", "Cohen's w"],
        rows=stat_rows,
        align=["left", "right", "right", "right", "right", "right"],
    )
    kpis = [
        KpiMetric(label="Pearson χ²", value=f"{chi2:.3f}", sub=f"df = {df}"),
        KpiMetric(label="p-value", value=fmt_p(p_val), sub=f"Fisher p = {fmt_p(fisher_p)}" if fisher_p is not None else f"{r}×{c} table"),
        KpiMetric(label="Cramér's V", value=f"{cramers_v:.3f}", sub=f"Cohen's w = {cohens_w:.3f}"),
        KpiMetric(label="Total N", value=f"{n_total:,}", sub=f"Min expected = {min_exp:.1f}"),
    ]
    narrative = (
        f"A Pearson chi-square test of independence examined the association between {req.var1} and {req.var2} "
        f"(N = {n_total:,}), χ²({df}) = {chi2:.2f}, p {('= ' + fmt_p(p_val)) if p_val >= 0.001 else fmt_p(p_val)}, "
        f"Cramér's V = {cramers_v:.3f}."
    )
    bridge = DesignBridgeSpec(
        test_family="chi_square",
        total_n=n_total,
        effect_size=round(max(cohens_w, 0.05), 3),
        effect_label=f"Observed w = {cohens_w:.3f}",
        extra_params={"numerator_df": df},
    )
    return AnalysisResult(
        analysis_type="chi_square",
        analysis_label="Chi-Square Test of Independence",
        category="standard",
        dataset_name=ds.name,
        n_used=n_total,
        n_dropped=len(ds.df) - n_total,
        kpis=kpis,
        tables=[ct_table, test_table],
        assumptions=assumptions,
        narrative=narrative,
        plot_data={
            "type": "grouped_bar",
            "title": f"Row Distribution (%): {req.var2} within {req.var1}",
            "x_label": req.var1,
            "y_label": "Row Percentage (%)",
            "categories": row_labels,
            "series": prop_series,
        },
        design_bridge=bridge,
    )


def _cronbach_alpha(matrix: np.ndarray) -> float:
    k = matrix.shape[1]
    if k < 2:
        return float("nan")
    item_vars = np.var(matrix, axis=0, ddof=1)
    total_var = float(np.var(np.sum(matrix, axis=1), ddof=1))
    if total_var <= 0:
        return float("nan")
    return float((k / (k - 1.0)) * (1.0 - np.sum(item_vars) / total_var))


def _mcdonald_omega(matrix: np.ndarray) -> float:
    """Compute McDonald's omega total (ω_t) via 1-factor principal-axis factoring on covariance matrix."""
    k = matrix.shape[1]
    if k < 3:
        return float("nan")
    cov = np.cov(matrix, rowvar=False, ddof=1)
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
        return float("nan")
    # Iterative 1-factor Principal Axis Factoring on covariance matrix
    diag_var = np.diag(cov).copy()
    off_abs = np.abs(cov - np.diag(diag_var))
    comm = np.max(off_abs, axis=1)
    comm = np.clip(comm, 1e-6, diag_var * 0.999)
    lam = np.zeros(k, dtype=float)
    for _ in range(30):
        reduced = cov.copy()
        np.fill_diagonal(reduced, comm)
        eigvals, eigvecs = np.linalg.eigh(reduced)
        top_val = float(eigvals[-1])
        if top_val <= 0:
            return float("nan")
        lam = eigvecs[:, -1] * math.sqrt(top_val)
        new_comm = np.clip(lam**2, 0.0, diag_var * 0.9999)
        if np.max(np.abs(new_comm - comm)) < 1e-6:
            comm = new_comm
            break
        comm = new_comm
    if float(np.sum(lam)) < 0:
        lam = -lam
    uniq = np.maximum(diag_var - lam**2, 0.0)
    num = float(np.sum(lam)) ** 2
    den = num + float(np.sum(uniq))
    return float(num / den) if den > 0 else float("nan")


def run_reliability(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    items = req.items or req.predictors
    if len(items) < 2:
        raise ValueError("Cronbach's alpha reliability analysis requires at least 2 numeric items.")
    require_columns(ds.df, items)
    sub = pd.DataFrame({col: coerce_numeric(ds.df[col], col) for col in items}).dropna()
    n_used = len(sub)
    if n_used < 3:
        raise ValueError("Reliability analysis requires at least 3 complete cases.")

    mat = sub.to_numpy(dtype=float)
    k = len(items)
    alpha_val = _cronbach_alpha(mat)
    omega_val = _mcdonald_omega(mat) if k >= 3 else float("nan")

    # Exact Feldt (1965) 95% confidence interval for Cronbach's alpha
    df1 = n_used - 1
    df2 = (n_used - 1) * (k - 1)
    f_lo = float(stats.f.ppf(1.0 - req.alpha / 2.0, df1, df2))
    f_hi = float(stats.f.ppf(req.alpha / 2.0, df1, df2))
    ci_low = 1.0 - (1.0 - alpha_val) * f_lo
    ci_high = 1.0 - (1.0 - alpha_val) * f_hi

    # Inter-item correlation mean
    corr_mat = np.corrcoef(mat, rowvar=False)
    off_diag = corr_mat[np.triu_indices(k, k=1)]
    mean_r = float(np.nanmean(off_diag))

    # Item-total statistics (SPSS style)
    total_scores = np.sum(mat, axis=1)
    item_rows: list[list[Any]] = []
    citc_bars: list[dict[str, Any]] = []
    for idx, col in enumerate(items):
        rest_mat = np.delete(mat, idx, axis=1)
        rest_sum = total_scores - mat[:, idx]
        citc = float(stats.pearsonr(mat[:, idx], rest_sum).statistic) if np.std(mat[:, idx]) > 0 else float("nan")
        alpha_del = _cronbach_alpha(rest_mat) if k > 2 else float("nan")
        item_rows.append(
            [
                col,
                fmt_num(float(np.mean(mat[:, idx])), 3),
                fmt_num(float(np.std(mat[:, idx], ddof=1)), 3),
                fmt_num(citc, 3),
                fmt_num(alpha_del, 3),
            ]
        )
        if math.isfinite(citc):
            citc_bars.append({"label": col, "value": round(citc, 4)})

    omega_note = f", McDonald's ω_t = {fmt_num(omega_val, 3)}" if math.isfinite(omega_val) else ""
    table = ResultTable(
        title="Item-Total Reliability Diagnostics (SPSS Style)",
        columns=["Item", "Mean", "SD", "Corrected Item-Total r", "Cronbach's α if Deleted"],
        rows=item_rows,
        align=["left", "right", "right", "right", "right"],
        note=f"Overall Cronbach's α = {alpha_val:.3f}, Feldt 95% CI [{ci_low:.3f}, {ci_high:.3f}]{omega_note}, mean inter-item r = {mean_r:.3f}.",
    )
    kpis = [
        KpiMetric(label="Cronbach's α", value=f"{alpha_val:.3f}", sub=f"95% CI [{ci_low:.3f}, {ci_high:.3f}]"),
        KpiMetric(label="McDonald's ω", value=fmt_num(omega_val, 3), sub="1-factor PAF total ω" if math.isfinite(omega_val) else "Requires ≥ 3 items"),
        KpiMetric(label="Items (k)", value=str(k), sub=f"Mean inter-item r = {mean_r:.3f}"),
        KpiMetric(label="Complete Cases", value=str(n_used), sub=f"{len(ds.df) - n_used} dropped"),
    ]
    narrative = (
        f"Internal consistency reliability across {k} items (N = {n_used}) yielded Cronbach's α = {alpha_val:.3f} "
        f"(Feldt 95% CI [{ci_low:.3f}, {ci_high:.3f}])"
        f"{(f' and McDonald’s ω = {omega_val:.3f}') if math.isfinite(omega_val) else ''}, "
        f"with a mean inter-item correlation of r = {mean_r:.3f}."
    )
    return AnalysisResult(
        analysis_type="reliability",
        analysis_label="Scale Reliability (Cronbach's α & McDonald's ω)",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=[table],
        narrative=narrative,
        plot_data={
            "type": "bar",
            "title": f"Corrected Item-Total Correlations (α = {alpha_val:.3f}" + (f", ω = {omega_val:.3f})" if math.isfinite(omega_val) else ")"),
            "y_label": "Corrected Item-Total r",
            "bars": citc_bars,
            "y_lim": [0.0, 1.0],
        }
        if citc_bars
        else None,
    )
