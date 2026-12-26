"""M4 Generalized Linear & Esoteric Models: GLM matrix (incl. Tweedie), Ordinal, Multinomial, ZIP/ZINB, GEE."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.miscmodels.ordinal_model import OrderedModel

from dar.engine.analyze._helpers import (
    build_treatment_rhs,
    clean_term_name,
    coerce_numeric,
    fmt_ci,
    fmt_num,
    fmt_p,
    format_level_label,
    q,
    require_columns,
)
from dar.engine.analyze.datasets import StoredDataset
from dar.engine.analyze.glm_general import _coef_plot_data
from dar.engine.analyze.models import (
    AnalysisResult,
    AnalyzeRequest,
    AssumptionCheck,
    DesignBridgeSpec,
    KpiMetric,
    ResultTable,
)


def _resolve_glm_family(family_name: str, link_name: str, tweedie_p: float, nb_alpha: float) -> tuple[Any, str, str]:
    """Return (statsmodels family instance, readable family label, readable link label)."""
    links = {
        "identity": sm.families.links.Identity(),
        "log": sm.families.links.Log(),
        "logit": sm.families.links.Logit(),
        "probit": sm.families.links.Probit(),
        "cloglog": sm.families.links.CLogLog(),
        "inverse": sm.families.links.InversePower(),
    }

    default_link = {
        "gaussian": "identity",
        "binomial": "logit",
        "poisson": "log",
        "negative_binomial": "log",
        "gamma": "log",
        "inverse_gaussian": "log",
        "tweedie": "log",
    }[family_name]

    chosen_link_name = default_link if link_name == "auto" else link_name
    link_obj = links[chosen_link_name]

    if family_name == "gaussian":
        return sm.families.Gaussian(link=link_obj), "Gaussian", chosen_link_name
    if family_name == "binomial":
        return sm.families.Binomial(link=link_obj), "Binomial", chosen_link_name
    if family_name == "poisson":
        return sm.families.Poisson(link=link_obj), "Poisson", chosen_link_name
    if family_name == "negative_binomial":
        return sm.families.NegativeBinomial(link=link_obj, alpha=nb_alpha), f"Negative Binomial (α={nb_alpha:g})", chosen_link_name
    if family_name == "gamma":
        return sm.families.Gamma(link=link_obj), "Gamma", chosen_link_name
    if family_name == "inverse_gaussian":
        return sm.families.InverseGaussian(link=link_obj), "Inverse Gaussian", chosen_link_name
    if family_name == "tweedie":
        return sm.families.Tweedie(link=link_obj, var_power=tweedie_p), f"Tweedie (p={tweedie_p:g})", chosen_link_name
    raise ValueError(f"Unsupported GLM family: {family_name}")


def _safe_exp(val: float) -> float:
    if not math.isfinite(val) or val > 50.0:
        return float("inf")
    if val < -50.0:
        return 0.0
    return math.exp(val)


def run_glm(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Generalized Linear Model (GLM) requires 'outcome' and at least one predictor.")
    extra_cols = [req.offset_var] if req.offset_var else []
    cols = list(dict.fromkeys([req.outcome, *req.predictors, *extra_cols]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    if req.offset_var:
        sub[req.offset_var] = coerce_numeric(sub[req.offset_var], req.offset_var)
    sub = sub.dropna()
    n_used = len(sub)
    if n_used < len(req.predictors) + 3:
        raise ValueError("Insufficient complete observations for GLM estimation.")

    y_vals = sub[req.outcome].to_numpy(dtype=float)
    if req.glm_family == "binomial" and not set(np.unique(y_vals)).issubset({0.0, 1.0}):
        raise ValueError("Binomial GLM requires a binary (0/1) outcome variable.")
    if req.glm_family in ("gamma", "inverse_gaussian") and np.any(y_vals <= 0):
        raise ValueError(
            f"{req.glm_family.replace('_', ' ').title()} GLM requires strictly positive outcome values (> 0). "
            "If your data has exact zeros + positive skew, use the Tweedie family instead."
        )
    if req.glm_family in ("poisson", "negative_binomial", "tweedie") and np.any(y_vals < 0):
        raise ValueError(f"{req.glm_family} GLM requires non-negative outcome values (≥ 0).")

    fam_obj, fam_label, link_label = _resolve_glm_family(
        req.glm_family, req.glm_link, req.tweedie_var_power, req.nb_alpha
    )
    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    formula = f"{q(req.outcome)} ~ {rhs}"
    offset_arr = sub[req.offset_var].to_numpy(dtype=float) if req.offset_var else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.glm(formula, data=sub, family=fam_obj, offset=offset_arr).fit()

    conf = fit.conf_int(alpha=req.alpha)
    ratio_col = "OR" if (req.glm_family == "binomial" and link_label == "logit") else (
        "IRR" if (req.glm_family in ("poisson", "negative_binomial") and link_label == "log") else (
            "exp(B)" if link_label == "log" else None
        )
    )

    rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        z_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])

        if ratio_col:
            r_est = _safe_exp(est)
            r_lo, r_hi = _safe_exp(lo), _safe_exp(hi)
            rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(r_est), fmt_ci(r_lo, r_hi)])
        else:
            rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_ci(lo, hi)])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    # Diagnostics: deviance pseudo-R^2 and Pearson dispersion
    dev = float(fit.deviance)
    null_dev = float(fit.null_deviance) if fit.null_deviance is not None else float("nan")
    pseudo_r2 = max(0.0, 1.0 - dev / null_dev) if (math.isfinite(null_dev) and null_dev > 0) else float("nan")
    dispersion = float(fit.pearson_chi2 / fit.df_resid) if fit.df_resid > 0 else float("nan")

    assumptions: list[AssumptionCheck] = []
    if req.glm_family in ("poisson", "binomial"):
        status = "ok" if (math.isfinite(dispersion) and 0.5 <= dispersion <= 1.5) else "warning"
        detail = (
            "Dispersion is close to 1.0 (equidispersion satisfied)."
            if status == "ok"
            else f"Dispersion φ = {fmt_num(dispersion, 2)} departs from 1.0; for overdispersed counts consider Negative Binomial or Zero-Inflated models."
        )
        assumptions.append(
            AssumptionCheck(
                name="Pearson Dispersion (χ² / df)",
                statistic=f"φ = {fmt_num(dispersion, 3)}",
                status=status,
                detail=detail,
            )
        )
    if req.glm_family == "tweedie":
        zero_pct = float(np.mean(y_vals == 0) * 100.0)
        assumptions.append(
            AssumptionCheck(
                name="Compound Poisson–Gamma Zero Mass",
                statistic=f"{zero_pct:.1f}% exact zeros",
                status="info",
                detail=f"Tweedie power p = {req.tweedie_var_power:g} jointly models point mass at zero and right-skewed positive values.",
            )
        )

    columns = (
        ["Term", "B (Link)", "SE", "z", "p", ratio_col, f"95% CI ({ratio_col})"]
        if ratio_col
        else ["Term", "B", "SE", "z", "p", "95% CI"]
    )
    offset_note = f" Offset: {req.offset_var}." if req.offset_var else ""
    tables = [
        ResultTable(
            title=f"Generalized Linear Model — {fam_label} Family ({link_label} link)",
            columns=columns,
            rows=rows,
            align=["left"] + ["right"] * (len(columns) - 1),
            note=f"Deviance = {fmt_num(dev, 2)} (df = {int(fit.df_resid)}), Pearson χ² = {fmt_num(float(fit.pearson_chi2), 2)}, Dispersion φ = {fmt_num(dispersion, 3)}, AIC = {fmt_num(float(fit.aic), 1)}.{offset_note}",
        )
    ]
    kpis = [
        KpiMetric(label="Family / Link", value=fam_label, sub=f"{link_label} link"),
        KpiMetric(label="Deviance Pseudo-R²", value=fmt_num(pseudo_r2, 3), sub=f"Deviance = {fmt_num(dev, 1)}"),
        KpiMetric(label="Dispersion (φ)", value=fmt_num(dispersion, 3), sub="Pearson χ² / df_resid"),
        KpiMetric(label="AIC / Log-Lik", value=fmt_num(float(fit.aic), 1), sub=f"LL = {fmt_num(float(fit.llf), 1)} · N = {n_used}"),
    ]
    narrative = (
        f"A generalized linear model ({fam_label} family, {link_label} link) predicted {req.outcome} from "
        f"{', '.join(req.predictors)}"
        f"{(' with offset ' + req.offset_var) if req.offset_var else ''} (N = {n_used}). "
        f"The model achieved deviance = {fmt_num(dev, 2)} (df = {int(fit.df_resid)}, deviance pseudo-R² = {fmt_num(pseudo_r2, 3)}, "
        f"AIC = {fmt_num(float(fit.aic), 1)}, Pearson dispersion φ = {fmt_num(dispersion, 2)})."
    )
    glm_bridge: DesignBridgeSpec | None = None
    if req.glm_family == "binomial" and link_label == "logit":
        base_p = float(np.clip(np.mean(y_vals), 0.05, 0.95))
        non_int_b = [abs(e) for t, e in zip(terms_clean, ests) if t.lower() != "intercept" and math.isfinite(e)]
        obs_or = math.exp(min(max(non_int_b), 2.5)) if non_int_b else 2.0
        obs_or = float(np.clip(obs_or, 1.15, 15.0))
        glm_bridge = DesignBridgeSpec(
            test_family="logistic_regression",
            total_n=n_used,
            effect_size=round(obs_or, 2),
            effect_label=f"Observed OR ≈ {obs_or:.2f} (base rate p₀ = {base_p:.2f})",
            extra_params={"base_prob": round(base_p, 2), "r_sq_other": 0.0},
        )
    return AnalysisResult(
        analysis_type="glm",
        analysis_label=f"GLM: {fam_label} ({link_label} link)",
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data=_coef_plot_data(
            f"GLM ({fam_label}, {link_label} link): {req.outcome}",
            terms_clean,
            ests,
            lows,
            highs,
            x_label="Link-Scale Estimate B (95% CI)",
        ),
        design_bridge=glm_bridge,
    )


def run_ordinal_reg(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Ordinal regression requires an ordered 'outcome' and at least one predictor.")
    cols = list(dict.fromkeys([req.outcome, *req.predictors]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy().dropna()
    n_used = len(sub)
    # Build ordered categorical outcome
    if pd.api.types.is_numeric_dtype(sub[req.outcome]):
        levels = sorted(sub[req.outcome].unique().tolist())
    else:
        levels = sorted(sub[req.outcome].astype(str).unique().tolist())
    if len(levels) < 3:
        raise ValueError(f"Ordinal regression requires at least 3 ordered outcome levels, found {len(levels)}.")

    y_cat = pd.Categorical(sub[req.outcome], categories=levels, ordered=True)
    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    # Build with intercept then drop Intercept column so treatment coding retains full-rank k-1 dummies
    exog_full = patsy.dmatrix(f"1 + {rhs}", data=sub, return_type="dataframe")
    exog_df = exog_full.drop(columns=["Intercept"], errors="ignore")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = OrderedModel(y_cat, exog_df, distr=req.ordinal_link)
        fit = mod.fit(method="bfgs", disp=False)

    conf = fit.conf_int(alpha=req.alpha)
    n_pred = exog_df.shape[1]
    is_logit = req.ordinal_link == "logit"

    slope_rows: list[list[Any]] = []
    cut_rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []

    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        z_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])

        if idx < n_pred:
            if is_logit:
                slope_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(_safe_exp(est)), fmt_ci(_safe_exp(lo), _safe_exp(hi))])
            else:
                slope_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_ci(lo, hi)])
            terms_clean.append(lbl)
            ests.append(est)
            lows.append(lo)
            highs.append(hi)
        else:
            cut_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v)])

    pr2 = float(fit.prsquared) if hasattr(fit, "prsquared") else float("nan")
    labeled_levels = [format_level_label(req.outcome, lv, ds.value_labels) for lv in levels]
    slope_cols = ["Predictor", "B", "SE", "z", "p", "Proportional OR", "95% CI (OR)"] if is_logit else ["Predictor", "B", "SE", "z", "p", "95% CI"]
    tables = [
        ResultTable(
            title=f"Ordinal {'Logistic (Proportional Odds)' if is_logit else 'Probit'} Regression — Predictor Effects ({req.outcome})",
            columns=slope_cols,
            rows=slope_rows,
            align=["left"] + ["right"] * (len(slope_cols) - 1),
            note=f"Ordered outcome levels ({len(levels)}): {' < '.join(labeled_levels)}. McFadden Pseudo-R² = {fmt_num(pr2, 3)}, AIC = {fmt_num(float(fit.aic), 1)}, BIC = {fmt_num(float(fit.bic), 1)}.",
        ),
        ResultTable(
            title="Threshold Cutpoints",
            columns=["Threshold", "Estimate", "SE", "z", "p"],
            rows=cut_rows,
            align=["left", "right", "right", "right", "right"],
            note="Thresholds beyond the first are parameterized on the log-spacing scale by statsmodels OrderedModel.",
        ),
    ]
    kpis = [
        KpiMetric(label="McFadden Pseudo-R²", value=fmt_num(pr2, 3), sub=f"{req.ordinal_link.title()} link"),
        KpiMetric(label="Ordered Levels", value=str(len(levels)), sub=f"{labeled_levels[0]} → {labeled_levels[-1]}"),
        KpiMetric(label="AIC / BIC", value=fmt_num(float(fit.aic), 1), sub=f"BIC = {fmt_num(float(fit.bic), 1)}"),
        KpiMetric(label="Log-Likelihood", value=fmt_num(float(fit.llf), 1), sub=f"N = {n_used}"),
    ]
    narrative = (
        f"An ordinal {req.ordinal_link} regression modeled the {len(levels)}-level ordered outcome {req.outcome} "
        f"from {', '.join(req.predictors)} (N = {n_used}), achieving McFadden's pseudo-R² = {fmt_num(pr2, 3)} "
        f"(Log-Likelihood = {fmt_num(float(fit.llf), 2)}, AIC = {fmt_num(float(fit.aic), 1)})."
    )
    return AnalysisResult(
        analysis_type="ordinal_reg",
        analysis_label=f"Ordinal {'Logistic' if is_logit else 'Probit'} Regression",
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(f"Ordinal {req.ordinal_link.title()} Slopes: {req.outcome}", terms_clean, ests, lows, highs),
    )


def run_multinomial_logit(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Multinomial logistic regression requires a categorical 'outcome' and at least one predictor.")
    cols = list(dict.fromkeys([req.outcome, *req.predictors]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy().dropna()
    n_used = len(sub)
    raw_cats = sorted(sub[req.outcome].astype(str).unique().tolist())
    ref_override = req.reference_levels.get(req.outcome)
    if ref_override and str(ref_override) in raw_cats:
        raw_cats.remove(str(ref_override))
        raw_cats.insert(0, str(ref_override))
    y_cat = pd.Categorical(sub[req.outcome].astype(str), categories=raw_cats)
    categories = list(y_cat.categories)
    if len(categories) < 3:
        raise ValueError(f"Multinomial logit requires at least 3 outcome categories (found {len(categories)}). Use Binomial GLM for 2 classes.")

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    exog_df = patsy.dmatrix(f"1 + {rhs}", data=sub, return_type="dataframe")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = sm.MNLogit(y_cat.codes, exog_df)
        fit = mod.fit(method="bfgs", maxiter=300, disp=False)

    ref_cat = format_level_label(req.outcome, categories[0], ds.value_labels)
    conf = fit.conf_int(alpha=req.alpha)
    rows: list[list[Any]] = []
    plot_terms, plot_ests, plot_lows, plot_highs = [], [], [], []
    for col_idx, raw_cat_name in enumerate(categories[1:]):
        cat_name = format_level_label(req.outcome, raw_cat_name, ds.value_labels)
        for term_name in fit.params.index:
            lbl = clean_term_name(str(term_name))
            est = float(fit.params.loc[term_name, col_idx])
            se = float(fit.bse.loc[term_name, col_idx])
            z_v = float(fit.tvalues.loc[term_name, col_idx])
            p_v = float(fit.pvalues.loc[term_name, col_idx])
            # MultiIndex conf_int indexed by (category_code_str, term_name)
            try:
                lo = float(conf.loc[(str(col_idx + 1), term_name), "lower"])
                hi = float(conf.loc[(str(col_idx + 1), term_name), "upper"])
            except Exception:
                lo, hi = est - 1.96 * se, est + 1.96 * se
            rows.append(
                [
                    f"{cat_name} vs. {ref_cat}",
                    lbl,
                    fmt_num(est),
                    fmt_num(se),
                    fmt_num(z_v),
                    fmt_p(p_v),
                    fmt_num(_safe_exp(est)),
                    fmt_ci(_safe_exp(lo), _safe_exp(hi)),
                ]
            )
            if lbl.lower() != "intercept":
                plot_terms.append(f"[{cat_name}] {lbl}")
                plot_ests.append(est)
                plot_lows.append(lo)
                plot_highs.append(hi)

    tables = [
        ResultTable(
            title=f"Multinomial Logistic Regression (Reference Outcome: {ref_cat})",
            columns=["Outcome Contrast", "Term", "B", "SE", "z", "p", "RRR (exp B)", "95% CI (RRR)"],
            rows=rows,
            align=["left", "left"] + ["right"] * 6,
            note=f"McFadden Pseudo-R² = {fmt_num(float(fit.prsquared), 3)}, LLR χ²({int(fit.df_model)}) = {fmt_num(float(fit.llr), 2)}, p {fmt_p(float(fit.llr_pvalue))}, AIC = {fmt_num(float(fit.aic), 1)}.",
        )
    ]
    kpis = [
        KpiMetric(label="McFadden Pseudo-R²", value=fmt_num(float(fit.prsquared), 3), sub=f"Ref class: {ref_cat}"),
        KpiMetric(label="Likelihood Ratio χ²", value=fmt_num(float(fit.llr), 2), sub=f"df = {int(fit.df_model)}, p {fmt_p(float(fit.llr_pvalue))}"),
        KpiMetric(label="Outcome Classes", value=str(len(categories)), sub=", ".join(categories[:4])),
        KpiMetric(label="AIC / BIC", value=fmt_num(float(fit.aic), 1), sub=f"BIC = {fmt_num(float(fit.bic), 1)} · N = {n_used}"),
    ]
    narrative = (
        f"A multinomial logistic regression predicted {req.outcome} ({len(categories)} categories; reference = '{ref_cat}') "
        f"from {', '.join(req.predictors)} (N = {n_used}). The overall model was "
        f"{'statistically significant' if float(fit.llr_pvalue) < req.alpha else 'not statistically significant'}, "
        f"χ²({int(fit.df_model)}) = {fmt_num(float(fit.llr), 2)}, p {('= ' + fmt_p(float(fit.llr_pvalue))) if float(fit.llr_pvalue) >= 0.001 else fmt_p(float(fit.llr_pvalue))}, "
        f"McFadden's pseudo-R² = {fmt_num(float(fit.prsquared), 3)}."
    )
    return AnalysisResult(
        analysis_type="multinomial_logit",
        analysis_label="Multinomial Logistic Regression (MNLogit)",
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(
            f"MNLogit Log-Odds Contrasts vs. {ref_cat}: {req.outcome}",
            plot_terms,
            plot_ests,
            plot_lows,
            plot_highs,
            x_label="Log Relative Risk Estimate B (95% CI)",
        )
        if plot_terms
        else None,
    )


def run_zero_inflated(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors:
        raise ValueError("Zero-inflated count model requires a non-negative count 'outcome' and predictors.")
    extra_cols = [req.offset_var] if req.offset_var else []
    cols = list(dict.fromkeys([req.outcome, *req.predictors, *req.inflation_predictors, *extra_cols]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    if req.offset_var:
        sub[req.offset_var] = coerce_numeric(sub[req.offset_var], req.offset_var)
    sub = sub.dropna()
    n_used = len(sub)
    y = sub[req.outcome].to_numpy(dtype=float)
    if np.any(y < 0) or not np.allclose(y, np.round(y)):
        raise ValueError("Zero-inflated models (ZIP / ZINB) require non-negative integer count outcomes.")
    zero_frac = float(np.mean(y == 0))
    if zero_frac == 0.0:
        raise ValueError("Outcome contains no zeros; use standard Poisson or Negative Binomial GLM instead.")

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    exog_df = patsy.dmatrix(f"1 + {rhs}", data=sub, return_type="dataframe")
    if req.inflation_predictors:
        inf_rhs = build_treatment_rhs(sub, req.inflation_predictors, req.categorical_predictors, False)
        exog_infl = patsy.dmatrix(f"1 + {inf_rhs}", data=sub, return_type="dataframe")
    else:
        exog_infl = pd.DataFrame({"Intercept": np.ones(n_used)}, index=exog_df.index)

    offset_arr = sub[req.offset_var].to_numpy(dtype=float) if req.offset_var else None
    is_nb = req.zero_inflated_dist == "negative_binomial"
    dist_label = "Zero-Inflated Negative Binomial (ZINB)" if is_nb else "Zero-Inflated Poisson (ZIP)"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if is_nb:
            mod = ZeroInflatedNegativeBinomialP(y, exog_df, exog_infl=exog_infl, offset=offset_arr, inflation="logit")
        else:
            mod = ZeroInflatedPoisson(y, exog_df, exog_infl=exog_infl, offset=offset_arr, inflation="logit")
        fit = mod.fit(method="bfgs", maxiter=400, disp=False)

    conf = fit.conf_int(alpha=req.alpha)
    count_rows: list[list[Any]] = []
    infl_rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []

    for idx, name in enumerate(fit.params.index):
        raw_name = str(name)
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        z_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])

        if raw_name.startswith("inflate_"):
            lbl = clean_term_name(raw_name.replace("inflate_", ""))
            infl_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(_safe_exp(est))])
        elif raw_name == "alpha":
            count_rows.append(["Dispersion (α)", fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), "—", "—"])
        else:
            lbl = clean_term_name(raw_name)
            count_rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(_safe_exp(est)), f"[{fmt_num(_safe_exp(lo))}, {fmt_num(_safe_exp(hi))}]"])
            terms_clean.append(lbl)
            ests.append(est)
            lows.append(lo)
            highs.append(hi)

    expected_poisson_zeros = math.exp(-float(np.mean(y))) * 100.0
    assumptions = [
        AssumptionCheck(
            name="Excess Zero Rate",
            statistic=f"Observed {zero_frac * 100:.1f}% zeros",
            status="ok" if zero_frac * 100.0 > expected_poisson_zeros else "info",
            detail=f"A simple Poisson with mean {np.mean(y):.2f} predicts {expected_poisson_zeros:.1f}% zeros vs. {zero_frac * 100:.1f}% observed.",
        )
    ]
    tables = [
        ResultTable(
            title=f"{dist_label} — Count Component (Log Link)",
            columns=["Term", "B", "SE", "z", "p", "IRR (exp B)", "95% CI (IRR)"],
            rows=count_rows,
            align=["left"] + ["right"] * 6,
            note=f"Log-Likelihood = {fmt_num(float(fit.llf), 2)}, AIC = {fmt_num(float(fit.aic), 1)}, BIC = {fmt_num(float(fit.bic), 1)}."
            + (f" Offset: {req.offset_var}." if req.offset_var else ""),
        ),
        ResultTable(
            title="Zero-Inflation Component (Logit Model for Structural Zeros)",
            columns=["Inflation Term", "B (Logit)", "SE", "z", "p", "OR (exp B)"],
            rows=infl_rows,
            align=["left"] + ["right"] * 5,
            note="Positive B indicates higher odds of belonging to the structural ('always-zero') latent class.",
        ),
    ]
    kpis = [
        KpiMetric(label="Model", value="ZINB" if is_nb else "ZIP", sub="Two-part mixture count model"),
        KpiMetric(label="Observed Zeros", value=f"{zero_frac * 100:.1f}%", sub=f"Mean count = {np.mean(y):.2f}"),
        KpiMetric(label="AIC / BIC", value=fmt_num(float(fit.aic), 1), sub=f"BIC = {fmt_num(float(fit.bic), 1)}"),
        KpiMetric(label="Log-Likelihood", value=fmt_num(float(fit.llf), 1), sub=f"N = {n_used}"),
    ]
    infl_clause = (
        f" and {', '.join(req.inflation_predictors)} in the zero-inflation component"
        if req.inflation_predictors
        else " with an intercept-only zero-inflation component"
    )
    narrative = (
        f"A {dist_label} model analyzed {req.outcome} ({zero_frac * 100:.1f}% zeros; N = {n_used}) with "
        f"{', '.join(req.predictors)} in the count component{infl_clause} "
        f"(Log-Likelihood = {fmt_num(float(fit.llf), 2)}, AIC = {fmt_num(float(fit.aic), 1)})."
    )
    return AnalysisResult(
        analysis_type="zero_inflated",
        analysis_label=dist_label,
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data=_coef_plot_data(f"{dist_label} Count Slopes: {req.outcome}", terms_clean, ests, lows, highs, x_label="Log-Count Estimate B (95% CI)"),
    )


def run_gee(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if not req.outcome or not req.predictors or not req.cluster_var:
        raise ValueError("GEE requires 'outcome', 'predictors', and 'cluster_var'.")
    extra_cols = [c for c in (req.time_var, req.offset_var) if c]
    cols = list(dict.fromkeys([req.outcome, req.cluster_var, *req.predictors, *extra_cols]))
    require_columns(ds.df, cols)

    sub = ds.df[cols].copy()
    sub[req.outcome] = coerce_numeric(sub[req.outcome], req.outcome)
    if req.offset_var:
        sub[req.offset_var] = coerce_numeric(sub[req.offset_var], req.offset_var)
    sub = sub.dropna()
    # Stable sort by cluster (and explicit time_var when provided) so AR(1) wave ordering is preserved
    sort_cols = [req.cluster_var, req.time_var] if req.time_var else [req.cluster_var]
    sub = sub.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    n_used = len(sub)
    n_clusters = int(sub[req.cluster_var].nunique())
    if n_clusters < 3:
        raise ValueError("GEE requires at least 3 distinct clusters.")

    fam_choice = req.glm_family if req.glm_family in ("gaussian", "binomial", "poisson", "gamma") else "binomial"
    fam_obj, fam_label, link_label = _resolve_glm_family(fam_choice, req.glm_link, 1.5, 1.0)

    cov_map = {
        "exchangeable": ("Exchangeable", sm.cov_struct.Exchangeable()),
        "independence": ("Independence", sm.cov_struct.Independence()),
        "ar1": ("AR(1) Autoregressive", sm.cov_struct.Autoregressive(grid=True)),
    }
    cov_label, cov_obj = cov_map[req.gee_cov_struct]

    rhs = build_treatment_rhs(sub, req.predictors, req.categorical_predictors, req.include_interactions, req.reference_levels)
    formula = f"{q(req.outcome)} ~ {rhs}"
    offset_arr = sub[req.offset_var].to_numpy(dtype=float) if req.offset_var else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = smf.gee(
            formula,
            groups=sub[req.cluster_var],
            data=sub,
            family=fam_obj,
            cov_struct=cov_obj,
            offset=offset_arr,
        )
        fit = mod.fit()

    conf = fit.conf_int(alpha=req.alpha)
    ratio_col = "OR" if (fam_choice == "binomial" and link_label == "logit") else ("exp(B)" if link_label == "log" else None)

    rows: list[list[Any]] = []
    terms_clean, ests, lows, highs = [], [], [], []
    for idx, name in enumerate(fit.params.index):
        lbl = clean_term_name(str(name))
        est = float(fit.params.iloc[idx])
        se = float(fit.bse.iloc[idx])
        z_v = float(fit.tvalues.iloc[idx])
        p_v = float(fit.pvalues.iloc[idx])
        lo, hi = float(conf.iloc[idx, 0]), float(conf.iloc[idx, 1])
        if ratio_col:
            rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_num(_safe_exp(est)), fmt_ci(_safe_exp(lo), _safe_exp(hi))])
        else:
            rows.append([lbl, fmt_num(est), fmt_num(se), fmt_num(z_v), fmt_p(p_v), fmt_ci(lo, hi)])
        terms_clean.append(lbl)
        ests.append(est)
        lows.append(lo)
        highs.append(hi)

    dep_val = getattr(fit.cov_struct, "dep_params", None)
    dep_str = fmt_num(float(dep_val), 3) if isinstance(dep_val, (int, float, np.floating)) else "—"
    qic_val: float | None = None
    try:
        qic_tuple = fit.qic(scale=fit.scale)
        qic_val = float(qic_tuple[0])
    except Exception:
        pass

    columns = (
        ["Term", "B", "Robust SE", "z", "p", ratio_col, f"95% CI ({ratio_col})"]
        if ratio_col
        else ["Term", "B", "Robust SE", "z", "p", "95% CI"]
    )
    order_note = f", Ordered by = {req.time_var}" if req.time_var else ""
    offset_note = f", Offset = {req.offset_var}" if req.offset_var else ""
    tables = [
        ResultTable(
            title=f"Generalized Estimating Equations (GEE: {fam_label}, {cov_label})",
            columns=columns,
            rows=rows,
            align=["left"] + ["right"] * (len(columns) - 1),
            note=f"Clusters ({req.cluster_var}) = {n_clusters}, Observations = {n_used}, Working Correlation Param = {dep_str}, Scale = {fmt_num(float(fit.scale), 3)}{order_note}{offset_note}"
            + (f", QIC = {fmt_num(qic_val, 1)}." if qic_val is not None else "."),
        )
    ]
    kpis = [
        KpiMetric(label="Family / Corr.", value=fam_label, sub=cov_label),
        KpiMetric(label="Working Corr. Param", value=dep_str, sub=f"{n_clusters} clusters ({req.cluster_var})"),
        KpiMetric(label="QIC", value=fmt_num(qic_val, 1), sub="Quasi-likelihood IC"),
        KpiMetric(label="Observations", value=f"{n_used:,}", sub="Sandwich robust SEs"),
    ]
    narrative = (
        f"A population-averaged generalized estimating equations (GEE) model ({fam_label} family, {link_label} link, "
        f"{cov_label.lower()} working correlation) modeled {req.outcome} across N = {n_used:,} observations in "
        f"{n_clusters} clusters of {req.cluster_var} (estimated correlation parameter = {dep_str}) with Huber–White "
        f"sandwich standard errors."
    )
    return AnalysisResult(
        analysis_type="gee",
        analysis_label=f"GEE: {fam_label} ({cov_label})",
        category="generalized",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        narrative=narrative,
        plot_data=_coef_plot_data(f"GEE ({fam_label}, {cov_label}): {req.outcome}", terms_clean, ests, lows, highs),
    )
