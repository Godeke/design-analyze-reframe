"""Central Analyze dispatcher and model catalog."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dar.engine.analyze.datasets import StoredDataset
from dar.engine.analyze.glm_general import (
    run_anova_ancova,
    run_manova,
    run_mixed_lm,
    run_ols,
    run_quantile_reg,
    run_rm_anova,
    run_robust_lm,
    run_wls,
)
from dar.engine.analyze.glm_generalized import (
    run_gee,
    run_glm,
    run_multinomial_logit,
    run_ordinal_reg,
    run_zero_inflated,
)
from dar.engine.analyze.models import AnalysisResult, AnalyzeRequest
from dar.engine.analyze.psychometrics import run_efa_pca
from dar.engine.analyze.standard import (
    run_chi_square,
    run_correlation,
    run_crosstabs,
    run_descriptives,
    run_kruskal_wallis,
    run_mann_whitney,
    run_reliability,
    run_t_independent,
    run_t_one_sample,
    run_t_paired,
    run_wilcoxon,
)
from dar.engine.analyze.survival import run_cox_ph, run_survival_km

Handler = Callable[[StoredDataset, AnalyzeRequest], AnalysisResult]

HANDLERS: dict[str, Handler] = {
    # M2 Standard Parametric & Non-Parametric
    "descriptives": run_descriptives,
    "crosstabs": run_crosstabs,
    "t_independent": run_t_independent,
    "t_paired": run_t_paired,
    "t_one_sample": run_t_one_sample,
    "mann_whitney": run_mann_whitney,
    "wilcoxon": run_wilcoxon,
    "kruskal_wallis": run_kruskal_wallis,
    "correlation": run_correlation,
    "chi_square": run_chi_square,
    "reliability": run_reliability,
    "efa_pca": run_efa_pca,
    "survival_km": run_survival_km,
    # M3 General Linear Models (Standard & Esoteric)
    "ols": run_ols,
    "anova": run_anova_ancova,
    "rm_anova": run_rm_anova,
    "manova": run_manova,
    "mixed_lm": run_mixed_lm,
    "robust_lm": run_robust_lm,
    "quantile_reg": run_quantile_reg,
    "wls": run_wls,
    # M4 Generalized Linear & Esoteric Models
    "glm": run_glm,
    "ordinal_reg": run_ordinal_reg,
    "multinomial_logit": run_multinomial_logit,
    "zero_inflated": run_zero_inflated,
    "gee": run_gee,
    "cox_ph": run_cox_ph,
}

ANALYSIS_CATALOG: list[dict[str, Any]] = [
    # Standard
    {"id": "descriptives", "label": "Descriptives & Normality", "group": "Standard & Non-Parametric"},
    {"id": "crosstabs", "label": "Cross-Tabulation Tables (Nominal & Ordinal)", "group": "Standard & Non-Parametric"},
    {"id": "t_independent", "label": "Independent-Samples t-Test (Welch / Student)", "group": "Standard & Non-Parametric"},
    {"id": "t_paired", "label": "Paired-Samples t-Test", "group": "Standard & Non-Parametric"},
    {"id": "t_one_sample", "label": "One-Sample t-Test", "group": "Standard & Non-Parametric"},
    {"id": "mann_whitney", "label": "Mann–Whitney U (Non-Parametric)", "group": "Standard & Non-Parametric"},
    {"id": "wilcoxon", "label": "Wilcoxon Signed-Rank (Non-Parametric)", "group": "Standard & Non-Parametric"},
    {"id": "kruskal_wallis", "label": "Kruskal–Wallis H + Dunn Post-Hoc", "group": "Standard & Non-Parametric"},
    {"id": "correlation", "label": "Correlation (Pearson / Spearman / Kendall)", "group": "Standard & Non-Parametric"},
    {"id": "chi_square", "label": "Chi-Square & Fisher's Exact Test", "group": "Standard & Non-Parametric"},
    {"id": "reliability", "label": "Scale Reliability (Cronbach's α & McDonald's ω)", "group": "Standard & Non-Parametric"},
    {"id": "efa_pca", "label": "Factor Analysis (EFA) & Principal Components (PCA)", "group": "Psychometrics & Survival"},
    {"id": "survival_km", "label": "Kaplan–Meier Survival Curve & Log-Rank Test", "group": "Psychometrics & Survival"},
    {"id": "cox_ph", "label": "Cox Proportional Hazards Regression (Hazard Ratios)", "group": "Psychometrics & Survival"},
    # General Linear Models
    {"id": "ols", "label": "OLS Multiple Linear Regression", "group": "General Linear Models"},
    {"id": "anova", "label": "One-Way / Factorial ANOVA & ANCOVA (Type I/II/III + EMMs)", "group": "General Linear Models"},
    {"id": "rm_anova", "label": "Repeated-Measures / Mixed ANOVA (GG/HF Sphericity)", "group": "General Linear Models"},
    {"id": "manova", "label": "MANOVA / MANCOVA (Pillai, Wilks, Hotelling, Roy)", "group": "General Linear Models"},
    {"id": "mixed_lm", "label": "Linear Mixed-Effects Model (MixedLM + ICC)", "group": "General Linear Models"},
    {"id": "robust_lm", "label": "Robust Linear Regression (RLM: Huber / Tukey)", "group": "General Linear Models"},
    {"id": "quantile_reg", "label": "Quantile Regression (QuantReg)", "group": "General Linear Models"},
    {"id": "wls", "label": "Weighted / Feasible Generalized Least Squares (WLS)", "group": "General Linear Models"},
    # Generalized Linear & Esoteric Models
    {"id": "glm", "label": "GLM Matrix (Binomial, Poisson, NB, Gamma, Inv. Gaussian, Tweedie)", "group": "Generalized & Esoteric Models"},
    {"id": "ordinal_reg", "label": "Ordinal Logistic / Probit Regression (Likert)", "group": "Generalized & Esoteric Models"},
    {"id": "multinomial_logit", "label": "Multinomial Logistic Regression (MNLogit)", "group": "Generalized & Esoteric Models"},
    {"id": "zero_inflated", "label": "Zero-Inflated Count Model (ZIP / ZINB)", "group": "Generalized & Esoteric Models"},
    {"id": "gee", "label": "Generalized Estimating Equations (GEE: Clustered / Panel)", "group": "Generalized & Esoteric Models"},
]


def register_handler(analysis_id: str, label: str, group: str, fn: Handler) -> None:
    HANDLERS[analysis_id] = fn
    if not any(item["id"] == analysis_id for item in ANALYSIS_CATALOG):
        ANALYSIS_CATALOG.append({"id": analysis_id, "label": label, "group": group})


def run_analysis(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    if req.analysis_type not in HANDLERS:
        raise ValueError(f"Unsupported analysis_type '{req.analysis_type}'.")
    return HANDLERS[req.analysis_type](ds, req)
