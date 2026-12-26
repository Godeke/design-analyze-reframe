"""Pydantic schemas for Power & Sample Size calculations and effect-size converters."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TestFamily(str, Enum):
    """Supported v1 statistical test families."""

    __test__ = False

    T_INDEPENDENT = "t_independent"
    T_PAIRED = "t_paired"
    T_ONE_SAMPLE = "t_one_sample"
    ANOVA_ONE_WAY = "anova_one_way"
    ANOVA_RCBD = "anova_rcbd"
    ANOVA_FACTORIAL = "anova_factorial"
    ANOVA_RM_WITHIN = "anova_rm_within"
    CORRELATION_PEARSON = "correlation_pearson"
    CORRELATION_SPEARMAN = "correlation_spearman"
    REGRESSION_LINEAR = "regression_linear"
    PROPORTIONS_TWO = "proportions_two"
    CHI_SQUARE = "chi_square"
    MANN_WHITNEY = "mann_whitney"
    WILCOXON_SIGNED = "wilcoxon_signed"
    LOGISTIC_REGRESSION = "logistic_regression"
    CLUSTER_RCT = "cluster_rct"
    SURVIVAL_LOGRANK = "survival_logrank"
    TOST_EQUIVALENCE = "tost_equivalence"


class CalculationMode(str, Enum):
    """Power analysis calculation mode."""

    A_PRIORI = "a_priori"
    POST_HOC = "post_hoc"
    SENSITIVITY = "sensitivity"


class TailType(str, Enum):
    """Hypothesis test directionality (applicable to t, r, and proportion tests)."""

    TWO_SIDED = "two_sided"
    ONE_SIDED = "one_sided"


class PowerRequest(BaseModel):
    """Unified input payload for all v1 power & sample size calculations."""

    test_family: TestFamily
    mode: CalculationMode = CalculationMode.A_PRIORI
    alpha: float = Field(0.05, gt=0.0, lt=1.0, description="Type I error rate (significance level)")
    tails: TailType = TailType.TWO_SIDED

    # Core parameters (presence depends on mode)
    effect_size: float | None = Field(
        default=None,
        gt=0.0,
        description="Standardized effect size (d, d_z, f, r, f^2, h, or w)",
    )
    target_power: float | None = Field(
        default=0.80,
        gt=0.0,
        lt=1.0,
        description="Desired statistical power (1 - beta) for a_priori and sensitivity modes",
    )
    total_n: int | None = Field(
        default=None,
        ge=2,
        le=1_000_000,
        description="Total sample size for post_hoc and sensitivity modes",
    )

    # Design-specific parameters
    allocation_ratio: float = Field(
        default=1.0,
        gt=0.0,
        le=20.0,
        description="Allocation ratio n2 / n1 for two-group tests",
    )
    num_groups: int = Field(
        default=3,
        ge=1,
        le=100,
        description="Number of groups/cells (ANOVA) or groups (RM-ANOVA)",
    )
    numerator_df: int = Field(
        default=1,
        ge=1,
        le=200,
        description="Numerator df (factorial ANOVA) or df (chi-square)",
    )
    num_measurements: int = Field(
        default=3,
        ge=2,
        le=50,
        description="Number of repeated measurements (RM-ANOVA)",
    )
    corr_among_measures: float = Field(
        default=0.5,
        ge=0.0,
        lt=0.999,
        description="Correlation among repeated measures (RM-ANOVA)",
    )
    nonsphericity_eps: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Nonsphericity correction epsilon (RM-ANOVA)",
    )
    num_predictors: int = Field(
        default=3,
        ge=1,
        le=200,
        description="Total number of predictors in linear regression model",
    )
    tested_predictors: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="Number of tested predictors (defaults to num_predictors for overall R^2)",
    )
    base_prob: float = Field(
        default=0.25,
        gt=0.01,
        lt=0.99,
        description="Baseline event probability p0 at predictor mean (logistic regression)",
    )
    r_sq_other: float = Field(
        default=0.0,
        ge=0.0,
        lt=0.95,
        description="R^2 of focal predictor with other covariates (logistic regression VIF adjustment)",
    )
    cluster_size: int = Field(
        default=10,
        ge=2,
        le=500,
        description="Average number of participants per cluster (Cluster RCT / MixedLM)",
    )
    icc: float = Field(
        default=0.05,
        ge=0.0,
        lt=0.95,
        description="Intraclass correlation coefficient (Cluster RCT / MixedLM)",
    )
    event_prob: float = Field(
        default=0.70,
        gt=0.05,
        le=1.0,
        description="Expected proportion of participants experiencing the event during follow-up (Survival Log-Rank)",
    )

    # Optional study planning additions
    attrition_rate: float = Field(
        default=0.0,
        ge=0.0,
        lt=0.85,
        description="Expected dropout/attrition proportion (0.0 to <0.85) for recruitment inflation",
    )
    include_curve: bool = Field(
        default=True,
        description="Generate power curve series across sample sizes and benchmark effect sizes",
    )
    include_sensitivity_table: bool = Field(
        default=True,
        description="Generate multi-power/effect-size sensitivity lookup table",
    )

    @model_validator(mode="after")
    def validate_mode_and_family_constraints(self) -> "PowerRequest":
        if self.mode == CalculationMode.A_PRIORI:
            if self.effect_size is None:
                raise ValueError("effect_size is required for a_priori mode.")
            if self.target_power is None:
                raise ValueError("target_power is required for a_priori mode.")
        elif self.mode == CalculationMode.POST_HOC:
            if self.effect_size is None:
                raise ValueError("effect_size is required for post_hoc mode.")
            if self.total_n is None:
                raise ValueError("total_n is required for post_hoc mode.")
        elif self.mode == CalculationMode.SENSITIVITY:
            if self.total_n is None:
                raise ValueError("total_n is required for sensitivity mode.")
            if self.target_power is None:
                raise ValueError("target_power is required for sensitivity mode.")

        if self.test_family in (TestFamily.CORRELATION_PEARSON, TestFamily.CORRELATION_SPEARMAN) and self.effect_size is not None:
            if not (0.0 < self.effect_size < 1.0):
                raise ValueError("Correlation effect_size must be strictly between 0 and 1.")

        if self.test_family in (TestFamily.LOGISTIC_REGRESSION, TestFamily.SURVIVAL_LOGRANK) and self.effect_size is not None:
            if abs(self.effect_size - 1.0) < 1e-6:
                raise ValueError("Odds Ratio / Hazard Ratio effect_size must differ from 1.0 (null effect).")

        if self.test_family in (TestFamily.ANOVA_ONE_WAY, TestFamily.ANOVA_RCBD) and self.num_groups < 2:
            raise ValueError("ANOVA requires at least 2 treatment groups.")

        if self.test_family == TestFamily.ANOVA_FACTORIAL and self.num_groups < 2:
            raise ValueError("Factorial ANOVA requires at least 2 total cells/groups.")

        if self.test_family == TestFamily.ANOVA_RM_WITHIN:
            min_eps = 1.0 / (self.num_measurements - 1)
            if self.nonsphericity_eps < min_eps - 1e-9:
                raise ValueError(
                    f"nonsphericity_eps must be at least 1/(m-1) = {min_eps:.4f} "
                    f"for {self.num_measurements} measurements."
                )

        if self.test_family == TestFamily.REGRESSION_LINEAR:
            if self.tested_predictors is None:
                self.tested_predictors = self.num_predictors
            if self.tested_predictors > self.num_predictors:
                raise ValueError("tested_predictors cannot exceed num_predictors.")

        return self


class CurvePoint(BaseModel):
    n: int
    power: float


class CurveSeries(BaseModel):
    label: str
    effect_size: float
    is_primary: bool = False
    points: list[CurvePoint]


class SensitivityRow(BaseModel):
    effect_size_label: str
    effect_size: float
    n_at_70: int | None = None
    n_at_80: int | None = None
    n_at_90: int | None = None
    n_at_95: int | None = None


class PowerResult(BaseModel):
    """Structured statistical output from the power engine."""

    test_family: TestFamily
    test_label: str
    mode: CalculationMode
    effect_size_metric: str
    effect_size_symbol: str

    # Solved / echoed primary metrics
    alpha: float
    tails: TailType | None
    effect_size: float
    target_power: float | None = None
    achieved_power: float
    total_n: int
    group_sizes: list[int] | None = None

    # Attrition-adjusted recruitment targets
    attrition_rate: float = 0.0
    recruitment_total_n: int | None = None
    recruitment_group_sizes: list[int] | None = None

    # Exact distribution diagnostics
    df_label: str
    df_values: list[float]
    critical_value: float
    critical_value_symbol: str
    noncentrality_param: float

    # Benchmarks & interpretive guidance
    benchmarks: dict[str, float]
    effect_magnitude_label: str
    notes: list[str] = Field(default_factory=list)
    parameters_used: dict[str, Any] = Field(default_factory=dict)

    # Visualization & table payloads
    curves: list[CurveSeries] = Field(default_factory=list)
    sensitivity_table: list[SensitivityRow] = Field(default_factory=list)


class EffectSizeConvertRequest(BaseModel):
    """Convert raw study quantities into standardized effect sizes."""

    conversion: Literal[
        "means_independent",
        "means_paired",
        "means_one_sample",
        "eta_sq_to_f",
        "r_sq_to_f_sq",
        "delta_r_sq_to_f_sq",
        "proportions_to_h",
        "cramers_v_to_w",
    ]
    mean1: float | None = None
    mean2: float | None = None
    sd1: float | None = Field(default=None, gt=0.0)
    sd2: float | None = Field(default=None, gt=0.0)
    corr: float | None = Field(default=0.5, ge=-0.999, le=0.999)
    eta_sq: float | None = Field(default=None, gt=0.0, lt=1.0)
    r_sq: float | None = Field(default=None, gt=0.0, lt=1.0)
    r_sq_full: float | None = Field(default=None, gt=0.0, lt=1.0)
    delta_r_sq: float | None = Field(default=None, gt=0.0, lt=1.0)
    p1: float | None = Field(default=None, gt=0.0, lt=1.0)
    p2: float | None = Field(default=None, gt=0.0, lt=1.0)
    cramers_v: float | None = Field(default=None, gt=0.0, le=1.0)
    rows: int | None = Field(default=2, ge=2)
    cols: int | None = Field(default=2, ge=2)


class EffectSizeConvertResponse(BaseModel):
    metric: str
    symbol: str
    value: float
    formula_note: str
    extra: dict[str, Any] = Field(default_factory=dict)
