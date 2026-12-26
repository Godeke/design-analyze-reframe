"""Exact statistical power & sample size engine (G*Power 3.1 / R `pwr` parity).

Pure Python + SciPy implementation with zero web or UI dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, stats

from dar.engine.design.models import (
    CalculationMode,
    CurvePoint,
    CurveSeries,
    EffectSizeConvertRequest,
    EffectSizeConvertResponse,
    PowerRequest,
    PowerResult,
    SensitivityRow,
    TailType,
    TestFamily,
)

MAX_SOLVE_N = 500_000


@dataclass(frozen=True)
class FamilyMeta:
    label: str
    metric_name: str
    symbol: str
    supports_tails: bool
    benchmarks: dict[str, float]


FAMILY_META: dict[TestFamily, FamilyMeta] = {
    TestFamily.T_INDEPENDENT: FamilyMeta(
        label="Independent-Samples t-Test",
        metric_name="Cohen's d",
        symbol="d",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.T_PAIRED: FamilyMeta(
        label="Paired-Samples t-Test",
        metric_name="Cohen's d_z",
        symbol="d_z",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.T_ONE_SAMPLE: FamilyMeta(
        label="One-Sample t-Test",
        metric_name="Cohen's d",
        symbol="d",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.ANOVA_ONE_WAY: FamilyMeta(
        label="One-Way Fixed-Effects ANOVA",
        metric_name="Cohen's f",
        symbol="f",
        supports_tails=False,
        benchmarks={"Small": 0.10, "Medium": 0.25, "Large": 0.40},
    ),
    TestFamily.ANOVA_RCBD: FamilyMeta(
        label="Randomized Complete Block ANOVA (RCBD)",
        metric_name="Cohen's f (unblocked)",
        symbol="f",
        supports_tails=False,
        benchmarks={"Small": 0.10, "Medium": 0.25, "Large": 0.40},
    ),
    TestFamily.ANOVA_FACTORIAL: FamilyMeta(
        label="Factorial ANOVA (Main Effects & Interactions)",
        metric_name="Cohen's f",
        symbol="f",
        supports_tails=False,
        benchmarks={"Small": 0.10, "Medium": 0.25, "Large": 0.40},
    ),
    TestFamily.ANOVA_RM_WITHIN: FamilyMeta(
        label="Repeated-Measures ANOVA (Within-Factors)",
        metric_name="Cohen's f",
        symbol="f",
        supports_tails=False,
        benchmarks={"Small": 0.10, "Medium": 0.25, "Large": 0.40},
    ),
    TestFamily.CORRELATION_PEARSON: FamilyMeta(
        label="Pearson Product-Moment Correlation (r)",
        metric_name="Pearson's r",
        symbol="r",
        supports_tails=True,
        benchmarks={"Small": 0.10, "Medium": 0.30, "Large": 0.50},
    ),
    TestFamily.CORRELATION_SPEARMAN: FamilyMeta(
        label="Spearman's Rank Correlation (ρ_s)",
        metric_name="Spearman's ρ_s",
        symbol="ρ_s",
        supports_tails=True,
        benchmarks={"Small": 0.10, "Medium": 0.30, "Large": 0.50},
    ),
    TestFamily.REGRESSION_LINEAR: FamilyMeta(
        label="Multiple Linear Regression (Fixed Model F-Test)",
        metric_name="Cohen's f²",
        symbol="f²",
        supports_tails=False,
        benchmarks={"Small": 0.02, "Medium": 0.15, "Large": 0.35},
    ),
    TestFamily.PROPORTIONS_TWO: FamilyMeta(
        label="Two Independent Proportions (z-Test)",
        metric_name="Cohen's h",
        symbol="h",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.CHI_SQUARE: FamilyMeta(
        label="Chi-Square Goodness-of-Fit / Contingency Test",
        metric_name="Cohen's w",
        symbol="w",
        supports_tails=False,
        benchmarks={"Small": 0.10, "Medium": 0.30, "Large": 0.50},
    ),
    TestFamily.MANN_WHITNEY: FamilyMeta(
        label="Mann–Whitney U Test (Two Groups, Non-Parametric)",
        metric_name="Cohen's d (location shift)",
        symbol="d",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.WILCOXON_SIGNED: FamilyMeta(
        label="Wilcoxon Signed-Rank Test (Matched Pairs, Non-Parametric)",
        metric_name="Cohen's d_z",
        symbol="d_z",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.LOGISTIC_REGRESSION: FamilyMeta(
        label="Logistic Regression (Wald z-Test, Hsieh 1998)",
        metric_name="Odds Ratio (per 1-SD X)",
        symbol="OR",
        supports_tails=True,
        benchmarks={"Small": 1.50, "Medium": 2.50, "Large": 4.00},
    ),
    TestFamily.CLUSTER_RCT: FamilyMeta(
        label="Cluster-Randomized / MixedLM Two-Arm Trial",
        metric_name="Cohen's d",
        symbol="d",
        supports_tails=True,
        benchmarks={"Small": 0.20, "Medium": 0.50, "Large": 0.80},
    ),
    TestFamily.SURVIVAL_LOGRANK: FamilyMeta(
        label="Survival Analysis — Log-Rank Test (Schoenfeld)",
        metric_name="Hazard Ratio",
        symbol="HR",
        supports_tails=True,
        benchmarks={"Small": 1.30, "Medium": 1.50, "Large": 2.00},
    ),
    TestFamily.TOST_EQUIVALENCE: FamilyMeta(
        label="Equivalence Test (TOST — Independent Two-Group)",
        metric_name="Equivalence Margin (Δ in Cohen's d)",
        symbol="Δ",
        supports_tails=False,
        benchmarks={"Small": 0.30, "Medium": 0.50, "Large": 0.80},
    ),
}


@dataclass
class EvalStats:
    power: float
    total_n: int
    group_sizes: list[int] | None
    df_label: str
    df_values: list[float]
    critical_value: float
    critical_value_symbol: str
    ncp: float


def _split_two_groups(total_n: int, ratio: float, min_per_group: int) -> tuple[int, int]:
    """Split total_n into (n1, n2) approximating n2 / n1 = ratio."""
    if total_n < 2 * min_per_group:
        raise ValueError(f"total_n must be at least {2 * min_per_group} for two-group tests.")
    n1 = round(total_n / (1.0 + ratio))
    n1 = max(min_per_group, min(total_n - min_per_group, n1))
    n2 = total_n - n1
    return n1, n2


def _n_from_unit(req: PowerRequest, unit: int) -> tuple[int, list[int] | None]:
    """Map an integer search unit to (total_n, optional group_sizes)."""
    fam = req.test_family
    if fam in (TestFamily.T_INDEPENDENT, TestFamily.PROPORTIONS_TWO, TestFamily.MANN_WHITNEY, TestFamily.SURVIVAL_LOGRANK, TestFamily.TOST_EQUIVALENCE):
        n1 = max(2, unit)
        n2 = max(2, round(req.allocation_ratio * n1))
        return n1 + n2, [n1, n2]
    if fam == TestFamily.CLUSTER_RCT:
        k1 = max(2, unit)
        k2 = max(2, round(req.allocation_ratio * k1))
        n1 = k1 * req.cluster_size
        n2 = k2 * req.cluster_size
        return n1 + n2, [n1, n2]
    if fam in (TestFamily.ANOVA_ONE_WAY, TestFamily.ANOVA_RCBD):
        per_group = max(2, unit)
        return per_group * req.num_groups, [per_group] * req.num_groups
    if fam == TestFamily.ANOVA_RM_WITHIN and req.num_groups > 1:
        per_group = max(2, unit)
        return per_group * req.num_groups, [per_group] * req.num_groups
    return unit, None


def _min_unit(req: PowerRequest) -> int:
    """Minimum valid integer unit for binary search."""
    fam = req.test_family
    if fam in (
        TestFamily.T_INDEPENDENT,
        TestFamily.PROPORTIONS_TWO,
        TestFamily.ANOVA_ONE_WAY,
        TestFamily.ANOVA_RCBD,
        TestFamily.MANN_WHITNEY,
        TestFamily.CLUSTER_RCT,
        TestFamily.SURVIVAL_LOGRANK,
        TestFamily.TOST_EQUIVALENCE,
    ):
        return 2
    if fam == TestFamily.WILCOXON_SIGNED:
        return 3
    if fam == TestFamily.LOGISTIC_REGRESSION:
        return 10
    if fam == TestFamily.ANOVA_RM_WITHIN:
        return 2
    if fam in (TestFamily.T_PAIRED, TestFamily.T_ONE_SAMPLE):
        return 2
    if fam == TestFamily.ANOVA_FACTORIAL:
        return req.num_groups + 1
    if fam in (TestFamily.CORRELATION_PEARSON, TestFamily.CORRELATION_SPEARMAN):
        return 4
    if fam == TestFamily.REGRESSION_LINEAR:
        return req.num_predictors + 2
    if fam == TestFamily.CHI_SQUARE:
        return 2
    return 2


def _min_total_n(req: PowerRequest) -> int:
    total_n, _ = _n_from_unit(req, _min_unit(req))
    return total_n


def _clamp_prob(val: float, fallback: float) -> float:
    """Clamp probability to [0, 1], replacing non-finite values with a safe fallback."""
    if not math.isfinite(val):
        val = fallback
    return min(max(val, 0.0), 1.0)


def _t_power(crit: float, df: float, ncp: float, two_sided: bool) -> float:
    """Numerically stable exact power for central/noncentral t-tests.

    For two-sided tests with ncp > 0, uses the exact identity T_df(ncp)^2 ~ F(1, df, ncp^2),
    avoiding SciPy's Boost nct.cdf(-crit, df, ncp) underflow NaN at large df and ncp.
    """
    ncp = abs(ncp)
    if ncp == 0.0:
        base = float(stats.t.sf(crit, df))
        return min(max(2.0 * base if two_sided else base, 0.0), 1.0)

    if two_sided:
        pwr = float(stats.ncf.sf(crit * crit, 1.0, df, ncp * ncp))
        if math.isfinite(pwr):
            return min(max(pwr, 0.0), 1.0)
        upper = float(stats.nct.sf(crit, df, ncp))
        lower = float(stats.nct.cdf(-crit, df, ncp))
        if not math.isfinite(lower):
            lower = 0.0
        fallback = float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))
        return _clamp_prob(upper + lower, fallback)

    pwr = float(stats.nct.sf(crit, df, ncp))
    fallback = float(stats.norm.sf(crit - ncp))
    return _clamp_prob(pwr, fallback)


def evaluate_power(
    req: PowerRequest,
    effect_size: float,
    total_n: int,
    group_sizes: list[int] | None = None,
) -> EvalStats:
    """Evaluate exact statistical power and distribution diagnostics at (effect_size, total_n)."""
    fam = req.test_family
    alpha = req.alpha
    two_sided = req.tails == TailType.TWO_SIDED

    if fam == TestFamily.T_INDEPENDENT:
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        df = float(n1 + n2 - 2)
        n_eff = (n1 * n2) / (n1 + n2)
        ncp = abs(effect_size) * math.sqrt(n_eff)
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
        pwr = _t_power(crit, df, ncp, two_sided)
        return EvalStats(
            power=pwr,
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label=f"df = {int(df)}",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    if fam in (TestFamily.T_PAIRED, TestFamily.T_ONE_SAMPLE):
        if total_n < 2:
            raise ValueError("total_n must be at least 2 for paired/one-sample t-test.")
        df = float(total_n - 1)
        ncp = abs(effect_size) * math.sqrt(total_n)
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
        pwr = _t_power(crit, df, ncp, two_sided)
        return EvalStats(
            power=pwr,
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = {int(df)}",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    if fam == TestFamily.ANOVA_ONE_WAY:
        k = req.num_groups
        if total_n <= k:
            raise ValueError(f"total_n must exceed number of groups ({k}).")
        df1 = float(k - 1)
        df2 = float(total_n - k)
        ncp = (effect_size**2) * total_n
        crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        pwr = float(stats.ncf.sf(crit, df1, df2, ncp))
        if group_sizes is None and total_n % k == 0:
            group_sizes = [total_n // k] * k
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=group_sizes,
            df_label=f"df = ({int(df1)}, {int(df2)})",
            df_values=[df1, df2],
            critical_value=crit,
            critical_value_symbol="F",
            ncp=ncp,
        )

    if fam == TestFamily.ANOVA_RCBD:
        t_groups = req.num_groups
        rho = req.corr_among_measures  # Block variance share / intra-block correlation
        blocks = max(2, total_n // t_groups)
        actual_n = blocks * t_groups
        df1 = float(t_groups - 1)
        df2 = float((blocks - 1) * (t_groups - 1))
        if df2 < 1:
            raise ValueError(f"RCBD requires at least 2 complete blocks ({2 * t_groups} total units).")
        ncp = ((effect_size**2) / max(1.0 - rho, 1e-6)) * actual_n
        crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        pwr = float(stats.ncf.sf(crit, df1, df2, ncp))
        return EvalStats(
            power=_clamp_prob(pwr, 0.0),
            total_n=actual_n,
            group_sizes=[blocks] * t_groups,
            df_label=f"df = ({int(df1)}, {int(df2)})",
            df_values=[df1, df2],
            critical_value=crit,
            critical_value_symbol="F",
            ncp=ncp,
        )

    if fam == TestFamily.ANOVA_FACTORIAL:
        k = req.num_groups
        if total_n <= k:
            raise ValueError(f"total_n must exceed number of cells/groups ({k}).")
        df1 = float(req.numerator_df)
        df2 = float(total_n - k)
        ncp = (effect_size**2) * total_n
        crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        pwr = float(stats.ncf.sf(crit, df1, df2, ncp))
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = ({int(df1)}, {int(df2)})",
            df_values=[df1, df2],
            critical_value=crit,
            critical_value_symbol="F",
            ncp=ncp,
        )

    if fam == TestFamily.ANOVA_RM_WITHIN:
        g = req.num_groups
        m = req.num_measurements
        rho = req.corr_among_measures
        eps = req.nonsphericity_eps
        if total_n <= g:
            raise ValueError(f"total_n must exceed number of groups ({g}).")
        df1 = float((m - 1) * eps)
        df2 = float((total_n - g) * (m - 1) * eps)
        u = m / (1.0 - rho)
        ncp = (effect_size**2) * u * total_n * eps
        crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        pwr = float(stats.ncf.sf(crit, df1, df2, ncp))
        if group_sizes is None and g > 1 and total_n % g == 0:
            group_sizes = [total_n // g] * g
        df1_str = f"{df1:.2f}".rstrip("0").rstrip(".")
        df2_str = f"{df2:.2f}".rstrip("0").rstrip(".")
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=group_sizes,
            df_label=f"df = ({df1_str}, {df2_str})",
            df_values=[df1, df2],
            critical_value=crit,
            critical_value_symbol="F",
            ncp=ncp,
        )

    if fam == TestFamily.CORRELATION_PEARSON:
        if total_n < 4:
            raise ValueError("total_n must be at least 4 for Pearson correlation power.")
        r = abs(effect_size)
        if not (0.0 < r < 1.0):
            raise ValueError("Pearson r must be strictly between 0 and 1.")
        df = float(total_n - 2)
        if two_sided:
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        else:
            t_crit = float(stats.t.ppf(1.0 - alpha, df))
        r_crit = math.sqrt((t_crit**2) / (t_crit**2 + df))
        z_crit = math.atanh(r_crit)
        z_r = math.atanh(r) + r / (2.0 * (total_n - 1))
        se = 1.0 / math.sqrt(total_n - 3)
        if two_sided:
            pwr = float(stats.norm.sf((z_crit - z_r) / se) + stats.norm.cdf((-z_crit - z_r) / se))
        else:
            pwr = float(stats.norm.sf((z_crit - z_r) / se))
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = {int(df)}",
            df_values=[df],
            critical_value=r_crit,
            critical_value_symbol="r",
            ncp=z_r / se,
        )

    if fam == TestFamily.CORRELATION_SPEARMAN:
        if total_n < 4:
            raise ValueError("total_n must be at least 4 for Spearman rank correlation power.")
        rho = abs(effect_size)
        if not (0.0 < rho < 1.0):
            raise ValueError("Spearman ρ_s must be strictly between 0 and 1.")
        df = float(total_n - 2)
        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
        r_crit = math.tanh(z_alpha / math.sqrt(total_n - 3))
        z_rho = math.atanh(rho)
        # Bonett & Wright (2000) Fisher-z variance for Spearman's rank correlation
        se = math.sqrt((1.0 + 0.5 * (rho**2)) / (total_n - 3))
        ncp = z_rho / se
        if two_sided:
            pwr = float(stats.norm.sf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp))
        else:
            pwr = float(stats.norm.sf(z_alpha - ncp))
        return EvalStats(
            power=_clamp_prob(pwr, 0.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = {int(df)}",
            df_values=[df],
            critical_value=r_crit,
            critical_value_symbol="ρ_s",
            ncp=ncp,
        )

    if fam == TestFamily.REGRESSION_LINEAR:
        p = req.num_predictors
        u = req.tested_predictors or p
        if total_n <= p + 1:
            raise ValueError(f"total_n must be at least num_predictors + 2 ({p + 2}).")
        df1 = float(u)
        df2 = float(total_n - p - 1)
        ncp = effect_size * total_n  # effect_size is Cohen's f^2
        crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        pwr = float(stats.ncf.sf(crit, df1, df2, ncp))
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = ({int(df1)}, {int(df2)})",
            df_values=[df1, df2],
            critical_value=crit,
            critical_value_symbol="F",
            ncp=ncp,
        )

    if fam == TestFamily.PROPORTIONS_TWO:
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        n_eff = (n1 * n2) / (n1 + n2)
        ncp = abs(effect_size) * math.sqrt(n_eff)
        if two_sided:
            crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
            pwr = float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))
        else:
            crit = float(stats.norm.ppf(1.0 - alpha))
            pwr = float(stats.norm.sf(crit - ncp))
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label="Asymptotic z",
            df_values=[],
            critical_value=crit,
            critical_value_symbol="z",
            ncp=ncp,
        )

    if fam == TestFamily.CHI_SQUARE:
        if total_n < 2:
            raise ValueError("total_n must be at least 2 for chi-square power.")
        df = float(req.numerator_df)
        ncp = (effect_size**2) * total_n
        crit = float(stats.chi2.ppf(1.0 - alpha, df))
        pwr = float(stats.ncx2.sf(crit, df, ncp))
        return EvalStats(
            power=min(max(pwr, 0.0), 1.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = {int(df)}",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="χ²",
            ncp=ncp,
        )

    if fam == TestFamily.MANN_WHITNEY:
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        are = 3.0 / math.pi  # Pitman ARE under Normal parent (G*Power 3.1 default)
        df = max(1.0, (n1 + n2) * are - 2.0)
        n_eff = ((n1 * n2) / (n1 + n2)) * are
        ncp = abs(effect_size) * math.sqrt(n_eff)
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
        pwr = _t_power(crit, df, ncp, two_sided)
        return EvalStats(
            power=pwr,
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label=f"df = {df:.1f} (ARE = 3/π)",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    if fam == TestFamily.WILCOXON_SIGNED:
        if total_n < 3:
            raise ValueError("total_n must be at least 3 for Wilcoxon signed-rank power.")
        are = 3.0 / math.pi
        df = max(1.0, total_n * are - 1.0)
        ncp = abs(effect_size) * math.sqrt(total_n * are)
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
        pwr = _t_power(crit, df, ncp, two_sided)
        return EvalStats(
            power=pwr,
            total_n=total_n,
            group_sizes=None,
            df_label=f"df = {df:.1f} (ARE = 3/π)",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    if fam == TestFamily.LOGISTIC_REGRESSION:
        if total_n < 4:
            raise ValueError("total_n must be at least 4 for logistic regression power.")
        beta = abs(math.log(effect_size))
        if beta <= 0:
            raise ValueError("Odds Ratio must differ from 1.0.")
        p0 = req.base_prob
        n_eff = total_n * (1.0 - req.r_sq_other)
        ncp = beta * math.sqrt(n_eff * p0 * (1.0 - p0))
        if two_sided:
            crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
            pwr = float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))
        else:
            crit = float(stats.norm.ppf(1.0 - alpha))
            pwr = float(stats.norm.sf(crit - ncp))
        return EvalStats(
            power=_clamp_prob(pwr, 0.0),
            total_n=total_n,
            group_sizes=None,
            df_label=f"Wald z (p₀ = {p0:.2f}, R² = {req.r_sq_other:.2f})",
            df_values=[],
            critical_value=crit,
            critical_value_symbol="z",
            ncp=ncp,
        )

    if fam == TestFamily.CLUSTER_RCT:
        m = req.cluster_size
        deff = 1.0 + (m - 1.0) * req.icc
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        k_total = max(4.0, total_n / m)
        df = max(2.0, k_total - 2.0)
        n_eff = ((n1 * n2) / (n1 + n2)) / deff
        ncp = abs(effect_size) * math.sqrt(n_eff)
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
        pwr = _t_power(crit, df, ncp, two_sided)
        return EvalStats(
            power=pwr,
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label=f"df = {df:.1f} (DEFF = {deff:.2f}, m = {m})",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    if fam == TestFamily.SURVIVAL_LOGRANK:
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        log_hr = abs(math.log(effect_size))
        if log_hr <= 0:
            raise ValueError("Hazard Ratio must differ from 1.0.")
        p_a = n1 / total_n
        p_b = n2 / total_n
        events = total_n * req.event_prob
        ncp = log_hr * math.sqrt(events * p_a * p_b)
        if two_sided:
            crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
            pwr = float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))
        else:
            crit = float(stats.norm.ppf(1.0 - alpha))
            pwr = float(stats.norm.sf(crit - ncp))
        return EvalStats(
            power=_clamp_prob(pwr, 0.0),
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label=f"Schoenfeld z (Events ≈ {math.ceil(events):,})",
            df_values=[],
            critical_value=crit,
            critical_value_symbol="z",
            ncp=ncp,
        )

    if fam == TestFamily.TOST_EQUIVALENCE:
        if group_sizes is not None and len(group_sizes) == 2:
            n1, n2 = group_sizes
        else:
            n1, n2 = _split_two_groups(total_n, req.allocation_ratio, min_per_group=2)
        total_n = n1 + n2
        df = float(n1 + n2 - 2)
        n_eff = (n1 * n2) / (n1 + n2)
        ncp = abs(effect_size) * math.sqrt(n_eff)
        crit = float(stats.t.ppf(1.0 - alpha, df))
        # Exact TOST equivalence power under delta = 0: P(T1 > crit and T2 < -crit)
        p_one = _t_power(crit, df, ncp, two_sided=False)
        pwr = max(0.0, 2.0 * p_one - 1.0)
        return EvalStats(
            power=_clamp_prob(pwr, 0.0),
            total_n=total_n,
            group_sizes=[n1, n2],
            df_label=f"df = {int(df)} (TOST α = {alpha:g} per bound)",
            df_values=[df],
            critical_value=crit,
            critical_value_symbol="t",
            ncp=ncp,
        )

    raise ValueError(f"Unsupported test family: {fam}")


def solve_sample_size(req: PowerRequest, effect_size: float, target_power: float) -> EvalStats:
    """Find the smallest valid sample size achieving at least target_power."""
    if target_power <= req.alpha:
        raise ValueError("target_power must be greater than alpha.")

    lo = _min_unit(req)
    lo_n, lo_groups = _n_from_unit(req, lo)
    lo_eval = evaluate_power(req, effect_size, lo_n, lo_groups)
    if lo_eval.power >= target_power:
        return lo_eval

    hi = max(lo * 2, lo + 4)
    while True:
        hi_n, hi_groups = _n_from_unit(req, hi)
        if hi_n > MAX_SOLVE_N:
            hi_eval = evaluate_power(req, effect_size, MAX_SOLVE_N)
            if hi_eval.power < target_power:
                raise ValueError(
                    f"Required sample size exceeds {MAX_SOLVE_N:,} for effect size {effect_size:.4f}."
                )
            break
        hi_eval = evaluate_power(req, effect_size, hi_n, hi_groups)
        if hi_eval.power >= target_power:
            break
        lo = hi
        hi = min(hi * 2, MAX_SOLVE_N)

    # Exact integer binary search on unit
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        mid_n, mid_groups = _n_from_unit(req, mid)
        mid_eval = evaluate_power(req, effect_size, mid_n, mid_groups)
        if mid_eval.power >= target_power:
            hi = mid
        else:
            lo = mid

    final_n, final_groups = _n_from_unit(req, hi)
    return evaluate_power(req, effect_size, final_n, final_groups)


def solve_sensitivity(req: PowerRequest, total_n: int, target_power: float) -> tuple[float, EvalStats]:
    """Find the minimum detectable effect size given fixed total_n and target_power."""
    if target_power <= req.alpha:
        raise ValueError("target_power must be greater than alpha.")

    def objective(es: float) -> float:
        return evaluate_power(req, es, total_n).power - target_power

    lo = 1e-6
    if req.test_family in (TestFamily.CORRELATION_PEARSON, TestFamily.CORRELATION_SPEARMAN):
        hi = 1.0 - 1e-6
        if objective(hi) < 0:
            raise ValueError("Sample size is too small to reach target power even as correlation -> 1.")
    elif req.test_family in (TestFamily.LOGISTIC_REGRESSION, TestFamily.SURVIVAL_LOGRANK):
        lo = 1.0 + 1e-6
        hi = 2.0
        while objective(hi) < 0:
            hi *= 2.0
            if hi > 1000.0:
                raise ValueError("Sample size is too small to reach target power within valid ratio bounds.")
    else:
        hi = 1.0
        while objective(hi) < 0:
            hi *= 2.0
            if hi > 100.0:
                raise ValueError("Sample size is too small to reach target power within valid bounds.")

    mde = float(optimize.brentq(objective, lo, hi, xtol=1e-9, rtol=1e-9, maxiter=200))
    return mde, evaluate_power(req, mde, total_n)


def _classify_effect_size(effect_size: float, benchmarks: dict[str, float], is_ratio: bool = False) -> str:
    es_cmp = (effect_size if effect_size >= 1.0 else (1.0 / max(effect_size, 1e-9))) if is_ratio else effect_size
    small = benchmarks["Small"]
    medium = benchmarks["Medium"]
    large = benchmarks["Large"]
    if es_cmp < small:
        return "Very small (< benchmark small)"
    if es_cmp < (small + medium) / 2.0:
        return "Small"
    if es_cmp < (medium + large) / 2.0:
        return "Medium"
    if es_cmp < large * 1.35:
        return "Large"
    return "Very large (> benchmark large)"


def _build_curves(
    req: PowerRequest,
    primary_es: float,
    anchor_n: int,
    meta: FamilyMeta,
) -> list[CurveSeries]:
    """Build smooth power vs. sample size curves for primary and benchmark effect sizes."""
    min_n = _min_total_n(req)
    max_n = max(int(math.ceil(anchor_n * 1.75)), anchor_n + 24, min_n + 20)
    max_n = min(max_n, MAX_SOLVE_N)

    # Generate ~55 unique integer N values spanning [min_n, max_n], always including anchor_n
    raw_grid = np.linspace(min_n, max_n, 55)
    n_values = sorted({max(min_n, int(round(v))) for v in raw_grid} | {max(min_n, anchor_n)})

    # Ensure ANOVA one-way / two-group evaluations stay valid at every grid point
    series_specs: list[tuple[str, float, bool]] = [
        (f"Target ({meta.symbol} = {primary_es:.3g})", primary_es, True)
    ]
    for label, val in meta.benchmarks.items():
        if abs(val - primary_es) > 1e-3:
            series_specs.append((f"{label} ({meta.symbol} = {val:.2f})", val, False))

    curves: list[CurveSeries] = []
    for label, es, is_primary in series_specs:
        pts: list[CurvePoint] = []
        for n in n_values:
            try:
                ev = evaluate_power(req, es, n)
                pts.append(CurvePoint(n=ev.total_n, power=round(ev.power, 5)))
            except ValueError:
                continue
        # Deduplicate N if rounding collapsed points
        dedup: dict[int, float] = {}
        for p in pts:
            dedup[p.n] = p.power
        ordered = [CurvePoint(n=k, power=dedup[k]) for k in sorted(dedup)]
        curves.append(
            CurveSeries(label=label, effect_size=es, is_primary=is_primary, points=ordered)
        )
    return curves


def _build_sensitivity_table(
    req: PowerRequest,
    primary_es: float,
    meta: FamilyMeta,
) -> list[SensitivityRow]:
    """Generate required N at 70%, 80%, 90%, and 95% power across effect sizes."""
    entries: list[tuple[str, float]] = [("Target / Selected", primary_es)]
    for label, val in meta.benchmarks.items():
        if abs(val - primary_es) > 1e-3:
            entries.append((f"Cohen's {label}", val))

    # Sort ascending by effect size so the academic table reads cleanly
    entries.sort(key=lambda item: item[1])

    rows: list[SensitivityRow] = []
    for label, es in entries:
        solved: dict[float, int | None] = {}
        for pwr in (0.70, 0.80, 0.90, 0.95):
            if pwr <= req.alpha:
                solved[pwr] = None
                continue
            try:
                solved[pwr] = solve_sample_size(req, es, pwr).total_n
            except ValueError:
                solved[pwr] = None
        rows.append(
            SensitivityRow(
                effect_size_label=label,
                effect_size=round(es, 4),
                n_at_70=solved[0.70],
                n_at_80=solved[0.80],
                n_at_90=solved[0.90],
                n_at_95=solved[0.95],
            )
        )
    return rows


def run_power_analysis(req: PowerRequest) -> PowerResult:
    """Execute the requested power analysis and return full structured results."""
    meta = FAMILY_META[req.test_family]
    notes: list[str] = []

    if req.mode == CalculationMode.A_PRIORI:
        assert req.effect_size is not None and req.target_power is not None
        ev = solve_sample_size(req, req.effect_size, req.target_power)
        solved_es = req.effect_size
        target_power = req.target_power
    elif req.mode == CalculationMode.POST_HOC:
        assert req.effect_size is not None and req.total_n is not None
        ev = evaluate_power(req, req.effect_size, req.total_n)
        solved_es = req.effect_size
        target_power = None
        notes.append(
            "Methodological note: Observed (post-hoc) power computed from a sample effect size is a "
            "1:1 transformation of the p-value. Academic reviewers generally recommend pairing this "
            "with a Sensitivity analysis (minimum detectable effect size) for the achieved sample size."
        )
    elif req.mode == CalculationMode.SENSITIVITY:
        assert req.total_n is not None and req.target_power is not None
        solved_es, ev = solve_sensitivity(req, req.total_n, req.target_power)
        target_power = req.target_power
    else:
        raise ValueError(f"Unsupported mode: {req.mode}")

    # Attrition / dropout inflation
    recruitment_total: int | None = None
    recruitment_groups: list[int] | None = None
    if req.attrition_rate > 0.0:
        retention = 1.0 - req.attrition_rate
        if ev.group_sizes:
            recruitment_groups = [int(math.ceil(g / retention)) for g in ev.group_sizes]
            recruitment_total = sum(recruitment_groups)
        else:
            recruitment_total = int(math.ceil(ev.total_n / retention))
        notes.append(
            f"Accounting for {req.attrition_rate * 100:.0f}% anticipated attrition, recruit "
            f"N = {recruitment_total} participants to retain an analyzable sample of N = {ev.total_n}."
        )

    if req.test_family == TestFamily.ANOVA_FACTORIAL and ev.total_n % req.num_groups != 0:
        per_cell = math.ceil(ev.total_n / req.num_groups)
        balanced_n = per_cell * req.num_groups
        notes.append(
            f"For perfectly balanced cells across {req.num_groups} cells, round up to "
            f"n = {per_cell} per cell (balanced total N = {balanced_n})."
        )

    if req.test_family == TestFamily.ANOVA_RCBD:
        rho = req.corr_among_measures
        t_groups = req.num_groups
        blocks = ev.total_n // t_groups
        df_rcbd = (blocks - 1) * (t_groups - 1)
        df_crd = ev.total_n - t_groups
        fisher_df_adj = ((df_rcbd + 1.0) * (df_crd + 3.0)) / ((df_rcbd + 3.0) * (df_crd + 1.0))
        expected_re = (1.0 / max(1.0 - rho, 1e-6)) * fisher_df_adj
        crd_req = req.model_copy(
            update={
                "test_family": TestFamily.ANOVA_ONE_WAY,
                "mode": CalculationMode.A_PRIORI,
                "effect_size": solved_es,
                "target_power": req.target_power or ev.power,
                "include_curve": False,
                "include_sensitivity_table": False,
            }
        )
        try:
            crd_n = solve_sample_size(crd_req, solved_es, req.target_power or ev.power).total_n
            saved = crd_n - ev.total_n
            pct_saved = (saved / crd_n * 100.0) if crd_n > 0 else 0.0
            notes.append(
                f"Blocking efficiency (Reynolds, 2026): With {blocks} complete blocks (ρ_block = {rho:.2f}), "
                f"expected Fisher Relative Efficiency RE = {expected_re:.2f}× vs. an unblocked CRD. "
                f"An equivalent CRD would require N = {crd_n} ({'saving ' + str(saved) + f' units / {pct_saved:.1f}% reduction' if saved > 0 else 'no reduction at this ρ_block'})."
            )
        except ValueError:
            notes.append(
                f"Blocking efficiency (Reynolds, 2026): {blocks} complete blocks (ρ_block = {rho:.2f}), "
                f"expected Fisher Relative Efficiency RE = {expected_re:.2f}×."
            )

    if req.test_family == TestFamily.ANOVA_RM_WITHIN:
        notes.append(
            "Uses the G*Power 3.1 default within-factors specification: "
            "λ = f² · [m / (1 - ρ)] · N · ε with df₁ = (m - 1)ε and df₂ = (N - g)(m - 1)ε."
        )

    if req.test_family == TestFamily.CORRELATION_SPEARMAN:
        notes.append(
            "Uses the Bonett & Wright (2000) Fisher-z rank-correlation approximation "
            "with SE = √((1 + ρ_s² / 2) / (N − 3)), reflecting the ~95% Pitman asymptotic "
            "relative efficiency of Spearman ranks relative to Pearson's r under bivariate normality."
        )

    if req.test_family in (TestFamily.MANN_WHITNEY, TestFamily.WILCOXON_SIGNED):
        notes.append(
            "Uses G*Power 3.1's Normal-parent Pitman Asymptotic Relative Efficiency (ARE = 3/π ≈ 0.9549), "
            "requiring ~4.7% more participants than the corresponding parametric t-test."
        )

    if req.test_family == TestFamily.CLUSTER_RCT:
        deff = 1.0 + (req.cluster_size - 1.0) * req.icc
        k_tot = math.ceil(ev.total_n / req.cluster_size)
        k_arm = (
            f" ({math.ceil(ev.group_sizes[0] / req.cluster_size)} + {math.ceil(ev.group_sizes[1] / req.cluster_size)} clusters per arm)"
            if ev.group_sizes
            else ""
        )
        notes.append(
            f"Design Effect DEFF = 1 + ({req.cluster_size} − 1) × {req.icc:.3f} = {deff:.2f}. "
            f"Requires approximately K = {k_tot} total clusters{k_arm} of average size m = {req.cluster_size}."
        )

    if req.test_family == TestFamily.SURVIVAL_LOGRANK:
        req_events = math.ceil(ev.total_n * req.event_prob)
        notes.append(
            f"Schoenfeld (1983) log-rank formula: requires approximately E = {req_events:,} observed events "
            f"(N = {ev.total_n:,} enrolled assuming {req.event_prob * 100:.0f}% event rate during follow-up)."
        )

    if req.test_family == TestFamily.LOGISTIC_REGRESSION:
        notes.append(
            f"Hsieh, Bloch & Larsen (1998) Wald power for a 1-SD change in X at baseline event probability "
            f"p₀ = {req.base_prob:.2f} (covariate VIF adjustment R² = {req.r_sq_other:.2f})."
        )

    if req.test_family == TestFamily.TOST_EQUIVALENCE:
        notes.append(
            f"Two One-Sided Tests (TOST) equivalence bounds [−{solved_es:.2f}, +{solved_es:.2f}] in Cohen's d "
            f"assuming true difference δ = 0; corresponds to a {(1.0 - 2.0 * req.alpha) * 100:.0f}% confidence interval."
        )

    params_used: dict[str, Any] = {
        "alpha": req.alpha,
        "tails": req.tails.value if meta.supports_tails else None,
    }
    if req.test_family in (
        TestFamily.T_INDEPENDENT,
        TestFamily.PROPORTIONS_TWO,
        TestFamily.MANN_WHITNEY,
        TestFamily.TOST_EQUIVALENCE,
    ):
        params_used["allocation_ratio"] = req.allocation_ratio
    elif req.test_family == TestFamily.LOGISTIC_REGRESSION:
        params_used["base_prob"] = req.base_prob
        params_used["r_sq_other"] = req.r_sq_other
    elif req.test_family == TestFamily.CLUSTER_RCT:
        params_used["allocation_ratio"] = req.allocation_ratio
        params_used["cluster_size"] = req.cluster_size
        params_used["icc"] = req.icc
    elif req.test_family == TestFamily.SURVIVAL_LOGRANK:
        params_used["allocation_ratio"] = req.allocation_ratio
        params_used["event_prob"] = req.event_prob
    elif req.test_family == TestFamily.ANOVA_ONE_WAY:
        params_used["num_groups"] = req.num_groups
    elif req.test_family == TestFamily.ANOVA_RCBD:
        t_groups = req.num_groups
        blocks = ev.total_n // t_groups
        df_rcbd = (blocks - 1) * (t_groups - 1)
        df_crd = ev.total_n - t_groups
        fisher_df_adj = ((df_rcbd + 1.0) * (df_crd + 3.0)) / ((df_rcbd + 3.0) * (df_crd + 1.0))
        expected_re = (1.0 / max(1.0 - req.corr_among_measures, 1e-6)) * fisher_df_adj
        params_used["num_groups"] = t_groups
        params_used["num_blocks"] = blocks
        params_used["block_variance_share"] = req.corr_among_measures
        params_used["expected_relative_efficiency"] = round(expected_re, 3)
    elif req.test_family == TestFamily.ANOVA_FACTORIAL:
        params_used["numerator_df"] = req.numerator_df
        params_used["num_groups"] = req.num_groups
    elif req.test_family == TestFamily.ANOVA_RM_WITHIN:
        params_used["num_groups"] = req.num_groups
        params_used["num_measurements"] = req.num_measurements
        params_used["corr_among_measures"] = req.corr_among_measures
        params_used["nonsphericity_eps"] = req.nonsphericity_eps
    elif req.test_family == TestFamily.REGRESSION_LINEAR:
        params_used["num_predictors"] = req.num_predictors
        params_used["tested_predictors"] = req.tested_predictors
    elif req.test_family == TestFamily.CHI_SQUARE:
        params_used["df"] = req.numerator_df

    curves = _build_curves(req, solved_es, ev.total_n, meta) if req.include_curve else []
    sensitivity_table = (
        _build_sensitivity_table(req, solved_es, meta) if req.include_sensitivity_table else []
    )

    return PowerResult(
        test_family=req.test_family,
        test_label=meta.label,
        mode=req.mode,
        effect_size_metric=meta.metric_name,
        effect_size_symbol=meta.symbol,
        alpha=req.alpha,
        tails=req.tails if meta.supports_tails else None,
        effect_size=round(solved_es, 6),
        target_power=target_power,
        achieved_power=round(ev.power, 6),
        total_n=ev.total_n,
        group_sizes=ev.group_sizes,
        attrition_rate=req.attrition_rate,
        recruitment_total_n=recruitment_total,
        recruitment_group_sizes=recruitment_groups,
        df_label=ev.df_label,
        df_values=[round(v, 4) for v in ev.df_values],
        critical_value=round(ev.critical_value, 4),
        critical_value_symbol=ev.critical_value_symbol,
        noncentrality_param=round(ev.ncp, 4),
        benchmarks=meta.benchmarks,
        effect_magnitude_label=_classify_effect_size(
            solved_es,
            meta.benchmarks,
            is_ratio=req.test_family in (TestFamily.LOGISTIC_REGRESSION, TestFamily.SURVIVAL_LOGRANK),
        ),
        notes=notes,
        parameters_used=params_used,
        curves=curves,
        sensitivity_table=sensitivity_table,
    )


def convert_effect_size(req: EffectSizeConvertRequest) -> EffectSizeConvertResponse:
    """Convert raw study estimates into standardized effect sizes."""
    kind = req.conversion

    if kind == "means_independent":
        if req.mean1 is None or req.mean2 is None or req.sd1 is None or req.sd2 is None:
            raise ValueError("mean1, mean2, sd1, and sd2 are required.")
        sd_pooled = math.sqrt((req.sd1**2 + req.sd2**2) / 2.0)
        d = abs(req.mean1 - req.mean2) / sd_pooled
        return EffectSizeConvertResponse(
            metric="Cohen's d",
            symbol="d",
            value=round(d, 4),
            formula_note="d = |M₁ - M₂| / √((SD₁² + SD₂²) / 2)",
            extra={"sd_pooled": round(sd_pooled, 4)},
        )

    if kind == "means_paired":
        if req.mean1 is None or req.mean2 is None or req.sd1 is None or req.sd2 is None or req.corr is None:
            raise ValueError("mean1, mean2, sd1, sd2, and corr are required.")
        sd_diff = math.sqrt(req.sd1**2 + req.sd2**2 - 2.0 * req.corr * req.sd1 * req.sd2)
        if sd_diff <= 0:
            raise ValueError("Computed SD of differences must be positive.")
        dz = abs(req.mean1 - req.mean2) / sd_diff
        return EffectSizeConvertResponse(
            metric="Cohen's d_z",
            symbol="d_z",
            value=round(dz, 4),
            formula_note="d_z = |M₁ - M₂| / √(SD₁² + SD₂² - 2·r·SD₁·SD₂)",
            extra={"sd_diff": round(sd_diff, 4)},
        )

    if kind == "means_one_sample":
        if req.mean1 is None or req.mean2 is None or req.sd1 is None:
            raise ValueError("mean1 (sample mean), mean2 (null μ₀), and sd1 are required.")
        d = abs(req.mean1 - req.mean2) / req.sd1
        return EffectSizeConvertResponse(
            metric="Cohen's d",
            symbol="d",
            value=round(d, 4),
            formula_note="d = |M - μ₀| / SD",
        )

    if kind == "eta_sq_to_f":
        if req.eta_sq is None:
            raise ValueError("eta_sq is required.")
        f_val = math.sqrt(req.eta_sq / (1.0 - req.eta_sq))
        return EffectSizeConvertResponse(
            metric="Cohen's f",
            symbol="f",
            value=round(f_val, 4),
            formula_note="f = √(η²_p / (1 - η²_p))",
        )

    if kind == "r_sq_to_f_sq":
        if req.r_sq is None:
            raise ValueError("r_sq is required.")
        f2 = req.r_sq / (1.0 - req.r_sq)
        return EffectSizeConvertResponse(
            metric="Cohen's f²",
            symbol="f²",
            value=round(f2, 4),
            formula_note="f² = R² / (1 - R²)",
        )

    if kind == "delta_r_sq_to_f_sq":
        if req.delta_r_sq is None or req.r_sq_full is None:
            raise ValueError("delta_r_sq and r_sq_full are required.")
        if req.delta_r_sq > req.r_sq_full:
            raise ValueError("delta_r_sq cannot exceed r_sq_full.")
        f2 = req.delta_r_sq / (1.0 - req.r_sq_full)
        return EffectSizeConvertResponse(
            metric="Cohen's f²",
            symbol="f²",
            value=round(f2, 4),
            formula_note="f² = ΔR² / (1 - R²_full)",
        )

    if kind == "proportions_to_h":
        if req.p1 is None or req.p2 is None:
            raise ValueError("p1 and p2 are required.")
        h = abs(2.0 * math.asin(math.sqrt(req.p1)) - 2.0 * math.asin(math.sqrt(req.p2)))
        return EffectSizeConvertResponse(
            metric="Cohen's h",
            symbol="h",
            value=round(h, 4),
            formula_note="h = |2·arcsin(√p₁) - 2·arcsin(√p₂)|",
            extra={"risk_difference": round(abs(req.p1 - req.p2), 4)},
        )

    if kind == "cramers_v_to_w":
        if req.cramers_v is None or req.rows is None or req.cols is None:
            raise ValueError("cramers_v, rows, and cols are required.")
        k_min = min(req.rows - 1, req.cols - 1)
        w = req.cramers_v * math.sqrt(k_min)
        df = (req.rows - 1) * (req.cols - 1)
        return EffectSizeConvertResponse(
            metric="Cohen's w",
            symbol="w",
            value=round(w, 4),
            formula_note="w = V · √(min(r - 1, c - 1))",
            extra={"df": df},
        )

    raise ValueError(f"Unsupported conversion: {kind}")
