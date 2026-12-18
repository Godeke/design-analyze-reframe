"""Analyze pillar placeholder routes (Phase 2: SPSS-style statistical analysis suite)."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/api/analyze", tags=["Analyze"])


@router.get("/status")
def analyze_status() -> dict:
    """Return roadmap status for Phase 2 SPSS-style statistical analyses."""
    return {
        "status": "planned",
        "phase": 2,
        "planned_modules": [
            "Data import (.csv, .xlsx, SPSS .sav) with variable & value labels",
            "Descriptives & assumption checks (Shapiro-Wilk, Levene, Mauchly, VIF)",
            "Parametric & non-parametric tests (t-tests, ANOVA/ANCOVA/RM-ANOVA, Mann-Whitney, Kruskal-Wallis)",
            "Correlation, OLS/logistic regression, reliability (Cronbach's alpha), and factor analysis",
            "Post-hoc comparisons (Tukey HSD, Games-Howell, Holm-Bonferroni) & effect sizes",
        ],
    }
