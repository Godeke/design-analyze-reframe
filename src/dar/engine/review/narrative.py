"""APA 7th-edition draft Methods paragraph generator for power analyses."""

from __future__ import annotations

from dar.engine.design.models import CalculationMode, PowerResult, TestFamily


def _fmt_prob_apa(val: float, digits: int = 2) -> str:
    """APA style drops leading zero for quantities bounded by 1 (e.g., .05, .80)."""
    formatted = f"{val:.{digits}f}"
    if formatted.startswith("0."):
        return formatted[1:]
    return formatted


def _design_detail_clause(result: PowerResult) -> str:
    p = result.parameters_used
    fam = result.test_family
    if fam == TestFamily.ANOVA_ONE_WAY:
        return f" across {p['num_groups']} groups"
    if fam == TestFamily.ANOVA_RCBD:
        return (
            f" across {p['num_groups']} treatments in {p['num_blocks']} complete blocks "
            f"(expected block variance share ρ_block = {_fmt_prob_apa(p['block_variance_share'])}, "
            f"expected Relative Efficiency RE = {p['expected_relative_efficiency']:.2f}×)"
        )
    if fam == TestFamily.ANOVA_FACTORIAL:
        return f" ({p['num_groups']} cells, numerator df = {p['numerator_df']})"
    if fam == TestFamily.ANOVA_RM_WITHIN:
        return (
            f" ({p['num_groups']} group(s), {p['num_measurements']} repeated measurements, "
            f"r = {_fmt_prob_apa(p['corr_among_measures'])}, ε = {p['nonsphericity_eps']:.2f})"
        )
    if fam == TestFamily.REGRESSION_LINEAR:
        if p["tested_predictors"] == p["num_predictors"]:
            return f" with {p['num_predictors']} predictor(s)"
        return (
            f" testing {p['tested_predictors']} incremental predictor(s) "
            f"in a {p['num_predictors']}-predictor model"
        )
    if fam == TestFamily.CHI_SQUARE:
        return f" (df = {p['df']})"
    if fam in (TestFamily.T_INDEPENDENT, TestFamily.PROPORTIONS_TWO, TestFamily.MANN_WHITNEY, TestFamily.TOST_EQUIVALENCE) and p.get("allocation_ratio", 1.0) != 1.0:
        return f" with an allocation ratio of n₂/n₁ = {p['allocation_ratio']:g}"
    if fam == TestFamily.LOGISTIC_REGRESSION:
        return f" (baseline event probability p₀ = {_fmt_prob_apa(p['base_prob'])}, covariate R² = {_fmt_prob_apa(p['r_sq_other'])})"
    if fam == TestFamily.CLUSTER_RCT:
        return f" (mean cluster size m = {p['cluster_size']}, ICC = {_fmt_prob_apa(p['icc'])})"
    if fam == TestFamily.SURVIVAL_LOGRANK:
        return f" (expected event rate = {p['event_prob'] * 100:.0f}%)"
    return ""


def generate_methods_narrative(result: PowerResult) -> str:
    """Return a copy-ready APA 7th-edition draft paragraph describing the power analysis."""
    tails_prefix = ""
    if result.tails is not None:
        tails_prefix = "two-tailed " if result.tails.value == "two_sided" else "one-tailed "

    test_name = result.test_label
    for lower_prefix in ("Independent-Samples", "Paired-Samples", "One-Sample", "One-Way", "Factorial", "Repeated-Measures", "Multiple", "Two", "Chi-Square"):
        if test_name.startswith(lower_prefix):
            test_name = lower_prefix.lower() + test_name[len(lower_prefix):]
            break
    test_phrase = f"{tails_prefix}{test_name}{_design_detail_clause(result)}"
    alpha_str = _fmt_prob_apa(result.alpha, digits=3 if result.alpha < 0.01 else 2)
    es_str = f"{result.effect_size_symbol} = {result.effect_size:.2f}"
    if result.effect_size < 0.10:
        es_str = f"{result.effect_size_symbol} = {result.effect_size:.3f}"

    group_clause = ""
    if result.group_sizes:
        if len(set(result.group_sizes)) == 1:
            group_clause = f" (n = {result.group_sizes[0]:,} per group)"
        else:
            parts = ", ".join(f"n{i + 1} = {n:,}" for i, n in enumerate(result.group_sizes))
            group_clause = f" ({parts})"

    if result.mode == CalculationMode.A_PRIORI:
        assert result.target_power is not None
        target_str = _fmt_prob_apa(result.target_power, digits=2)
        actual_str = _fmt_prob_apa(result.achieved_power, digits=3)
        text = (
            f"An a priori power analysis was conducted for a {test_phrase} "
            f"assuming an anticipated effect size of {es_str} ({result.effect_magnitude_label.lower()}), "
            f"α = {alpha_str}, and desired statistical power of 1 − β = {target_str}. "
            f"The analysis indicated that a minimum analyzable sample of N = {result.total_n:,}{group_clause} "
            f"is required (actual power = {actual_str}, {result.df_label})."
        )
        if result.recruitment_total_n is not None and result.attrition_rate > 0:
            rec_grp = ""
            if result.recruitment_group_sizes:
                if len(set(result.recruitment_group_sizes)) == 1:
                    rec_grp = f" (n = {result.recruitment_group_sizes[0]:,} per group)"
                else:
                    parts = ", ".join(f"n{i + 1} = {n:,}" for i, n in enumerate(result.recruitment_group_sizes))
                    rec_grp = f" ({parts})"
            text += (
                f" To account for an anticipated {result.attrition_rate * 100:.0f}% attrition rate, "
                f"we plan to recruit N = {result.recruitment_total_n:,} participants{rec_grp}."
            )
        return text

    if result.mode == CalculationMode.SENSITIVITY:
        assert result.target_power is not None
        target_str = _fmt_prob_apa(result.target_power, digits=2)
        return (
            f"A sensitivity power analysis was conducted for a {test_phrase} "
            f"with a sample size of N = {result.total_n:,}{group_clause}, α = {alpha_str}, "
            f"and target statistical power of 1 − β = {target_str}. "
            f"This design provides {result.target_power * 100:.0f}% power to detect a minimum effect size of "
            f"{result.effect_size_symbol} = {result.effect_size:.3f} ({result.effect_magnitude_label.lower()}, {result.df_label})."
        )

    # POST_HOC
    actual_str = _fmt_prob_apa(result.achieved_power, digits=3)
    return (
        f"A post-hoc power evaluation for a {test_phrase} with N = {result.total_n:,}{group_clause}, "
        f"α = {alpha_str}, and {es_str} ({result.df_label}) yielded an achieved power of 1 − β = {actual_str}. "
        f"Because observed power is a direct function of the observed p-value, researchers should pair "
        f"post-hoc evaluations with a sensitivity analysis reporting the minimum detectable effect size."
    )
