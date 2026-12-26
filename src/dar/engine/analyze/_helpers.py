"""Shared statistical formatting, formula quoting, and assumption utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dar.engine.analyze.models import AssumptionCheck


def q(col: str) -> str:
    """Safely quote a column name for Patsy/Formulaic formulas."""
    escaped = col.replace("\\", "\\\\").replace('"', '\\"')
    return f'Q("{escaped}")'


def fmt_p(p: float | None) -> str:
    """Format a p-value in APA 7th style."""
    if p is None or not math.isfinite(p):
        return "—"
    if p < 0.001:
        return "< .001"
    s = f"{p:.3f}"
    return s[1:] if s.startswith("0.") else s


def fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def fmt_ci(lo: float | None, hi: float | None, digits: int = 3) -> str:
    return f"[{fmt_num(lo, digits)}, {fmt_num(hi, digits)}]"


def format_level_label(col: str, raw_val: Any, value_labels: dict[str, dict[str, str]] | None = None) -> str:
    """Resolve an SPSS/Stata value label for a raw level value when available."""
    raw_str = str(raw_val)
    if not value_labels:
        return raw_str
    mapping = value_labels.get(col)
    if not mapping:
        return raw_str
    if raw_str in mapping:
        return f"{mapping[raw_str]} ({raw_str})"
    # Handle float-formatted integer keys like '1.0' vs '1'
    try:
        fval = float(raw_val)
        if fval.is_integer():
            int_key = str(int(fval))
            if int_key in mapping:
                return f"{mapping[int_key]} ({int_key})"
            flt_key = f"{int(fval)}.0"
            if flt_key in mapping:
                return f"{mapping[flt_key]} ({int_key})"
    except (TypeError, ValueError):
        pass
    return raw_str


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in dataset: {', '.join(missing)}")


def coerce_numeric(series: pd.Series, name: str) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() == 0:
        raise ValueError(f"Column '{name}' does not contain usable numeric values.")
    return num


def shapiro_check(values: np.ndarray, label: str = "Normality (Shapiro–Wilk)") -> AssumptionCheck:
    clean = values[np.isfinite(values)]
    if len(clean) < 3:
        return AssumptionCheck(
            name=label,
            statistic="—",
            p_value=None,
            status="info",
            detail="Fewer than 3 observations; Shapiro–Wilk skipped.",
        )
    if float(np.ptp(clean)) == 0.0:
        return AssumptionCheck(
            name=label,
            statistic="Constant (range = 0)",
            p_value=None,
            status="info",
            detail="All values are identical (zero variance); Shapiro–Wilk is undefined.",
        )
    if len(clean) > 5000:
        rng = np.random.default_rng(0)
        clean = rng.choice(clean, size=5000, replace=False)
    w_stat, p_val = stats.shapiro(clean)
    w_f, p_f = float(w_stat), float(p_val)
    if not (math.isfinite(w_f) and math.isfinite(p_f)):
        return AssumptionCheck(
            name=label,
            statistic="—",
            p_value=None,
            status="info",
            detail="Shapiro–Wilk statistic was undefined due to degenerate spread.",
        )
    status = "ok" if p_f >= 0.05 else "warning"
    detail = (
        "No strong departure from normality detected."
        if status == "ok"
        else "Significant departure from normality (p < .05); consider robust or non-parametric methods."
    )
    return AssumptionCheck(
        name=label,
        statistic=f"W = {w_f:.4f}",
        p_value=p_f,
        status=status,
        detail=detail,
    )


def levene_check(groups: list[np.ndarray], label: str = "Homogeneity of Variance (Levene / Brown–Forsythe)") -> AssumptionCheck:
    valid = [g[np.isfinite(g)] for g in groups if len(g[np.isfinite(g)]) >= 2]
    if len(valid) < 2:
        return AssumptionCheck(
            name=label,
            statistic="—",
            p_value=None,
            status="info",
            detail="Need at least 2 groups with ≥ 2 observations each.",
        )
    stat, p_val = stats.levene(*valid, center="median")
    stat_f, p_f = float(stat), float(p_val)
    if not (math.isfinite(stat_f) and math.isfinite(p_f)):
        # Identical absolute deviations across all groups (0 / 0) -> variances are perfectly equal
        return AssumptionCheck(
            name=label,
            statistic="F = 0.000",
            p_value=1.0,
            status="ok",
            detail="Group absolute deviations are identical across groups (homogeneity satisfied).",
        )
    status = "ok" if p_f >= 0.05 else "warning"
    detail = (
        "Group variances appear reasonably homogeneous."
        if status == "ok"
        else "Heteroscedasticity detected (p < .05); prefer Welch's test, Games–Howell, or WLS/HC3."
    )
    return AssumptionCheck(
        name=label,
        statistic=f"F = {stat_f:.3f}",
        p_value=p_f,
        status=status,
        detail=detail,
    )


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def is_categorical_col(df: pd.DataFrame, col: str, explicit_cats: list[str]) -> bool:
    if col in explicit_cats:
        return True
    ser = df[col]
    return not pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser)


def build_formula_rhs(
    df: pd.DataFrame,
    predictors: list[str],
    categorical_predictors: list[str],
    include_interactions: bool = False,
) -> str:
    terms: list[str] = []
    for col in predictors:
        if is_categorical_col(df, col, categorical_predictors):
            terms.append(f"C({q(col)}, Sum)")
        else:
            terms.append(q(col))
    if not terms:
        return "1"
    if include_interactions and len(terms) >= 2:
        # Include all main effects + pairwise interactions (avoiding explosion for >5 terms)
        if len(terms) <= 4:
            return " * ".join(terms)
        pairs = [f"{terms[i]}:{terms[j]}" for i in range(len(terms)) for j in range(i + 1, len(terms))]
        return " + ".join(terms + pairs)
    return " + ".join(terms)


def build_treatment_rhs(
    df: pd.DataFrame,
    predictors: list[str],
    categorical_predictors: list[str],
    include_interactions: bool = False,
    reference_levels: dict[str, str] | None = None,
) -> str:
    """Treatment-coded formula RHS with optional user-selected reference categories."""
    refs = reference_levels or {}
    terms: list[str] = []
    for col in predictors:
        if is_categorical_col(df, col, categorical_predictors):
            ref = refs.get(col)
            if ref is not None and str(ref).strip() != "":
                # Match numeric vs string reference literal to column dtype
                ser = df[col].dropna()
                ref_expr: str
                if pd.api.types.is_numeric_dtype(ser):
                    try:
                        fval = float(ref)
                        ref_expr = str(int(fval)) if (pd.api.types.is_integer_dtype(ser) and fval.is_integer()) else repr(fval)
                    except (TypeError, ValueError):
                        ref_expr = repr(str(ref))
                else:
                    ref_expr = repr(str(ref))
                terms.append(f"C({q(col)}, Treatment(reference={ref_expr}))")
            else:
                terms.append(f"C({q(col)})")
        else:
            terms.append(q(col))
    if not terms:
        return "1"
    if include_interactions and len(terms) >= 2:
        if len(terms) <= 4:
            return " * ".join(terms)
        pairs = [f"{terms[i]}:{terms[j]}" for i in range(len(terms)) for j in range(i + 1, len(terms))]
        return " + ".join(terms + pairs)
    return " + ".join(terms)


def clean_term_name(raw: str) -> str:
    """Prettify Patsy Q("col") and C(Q("col"), Sum/Treatment(...))[T.Level] labels for APA tables."""
    import re

    s = re.sub(r',\s*Treatment\(reference=[^)]+\)\)', ')', raw)
    s = s.replace('C(Q("', "").replace('"), Sum)', "").replace('"))', "").replace('")', "")
    s = s.replace('Q("', "")
    s = s.replace("[T.", " [").replace("[S.", " [")
    return s
