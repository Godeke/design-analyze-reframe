"""Pydantic schemas for the Analyze pillar: datasets, analysis requests, and unified results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class VariableInfo(BaseModel):
    """Metadata for a single dataset column (including SPSS/SAS/Stata labels)."""

    name: str
    label: str | None = None
    inferred_type: Literal["numeric", "categorical", "binary", "datetime", "text"]
    measurement_level: Literal["nominal", "ordinal", "scale"] = "scale"
    dtype: str
    n_non_null: int
    n_missing: int
    n_unique: int
    sample_values: list[Any] = Field(default_factory=list)
    levels: list[str] = Field(default_factory=list)
    value_labels: dict[str, str] = Field(default_factory=dict)


class DataTransform(BaseModel):
    """A single non-destructive, reversible Data Preparation step."""

    op: Literal["filter", "compute", "missing_values", "recode"]
    column: str | None = None
    columns: list[str] = Field(default_factory=list)
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "in", "not_in", "notna", "isna"] | None = None
    value: Any = None
    values: list[Any] = Field(default_factory=list)
    new_column: str | None = None
    formula_kind: Literal[
        "mean_score",
        "sum_score",
        "reverse_code",
        "log1p",
        "log",
        "sqrt",
        "zscore",
        "center",
        "diff",
        "ratio",
    ] | None = None
    scale_min: float | None = None
    scale_max: float | None = None
    mapping: dict[str, str] = Field(default_factory=dict)
    default_value: str | None = None
    description: str = ""


class DatasetSummary(BaseModel):
    """Summary metadata & preview returned when loading or inspecting a dataset."""

    dataset_id: str
    name: str
    source_format: str
    n_rows: int
    raw_n_rows: int = 0
    n_cols: int
    variables: list[VariableInfo]
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    transforms: list[DataTransform] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class KpiMetric(BaseModel):
    label: str
    value: str
    sub: str = ""


class ResultTable(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[Any]]
    align: list[Literal["left", "right"]] = Field(default_factory=list)
    note: str = ""


class AssumptionCheck(BaseModel):
    name: str
    statistic: str
    p_value: float | None = None
    status: Literal["ok", "warning", "info"] = "info"
    detail: str = ""


class DesignBridgeSpec(BaseModel):
    """Parameters to pre-fill the Design pillar for post-hoc / sensitivity power."""

    test_family: str
    total_n: int
    effect_size: float
    effect_label: str
    extra_params: dict[str, Any] = Field(default_factory=dict)


class AnalysisResult(BaseModel):
    """Unified output emitted by every Standard, General Linear, and Generalized model."""

    analysis_type: str
    analysis_label: str
    category: Literal["standard", "general_linear", "generalized"]
    dataset_name: str
    n_used: int
    n_dropped: int = 0
    kpis: list[KpiMetric] = Field(default_factory=list)
    tables: list[ResultTable] = Field(default_factory=list)
    assumptions: list[AssumptionCheck] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    narrative: str = ""
    plot_data: dict[str, Any] | None = None
    diagnostic_plot_data: dict[str, Any] | None = None
    design_bridge: DesignBridgeSpec | None = None


class AnalyzeRequest(BaseModel):
    """Unified request payload for running any Analyze module on a loaded dataset."""

    dataset_id: str
    analysis_type: str

    # Common variable roles
    outcome: str | None = None
    outcomes: list[str] = Field(default_factory=list)
    group_var: str | None = None
    group_level_1: str | None = None
    group_level_2: str | None = None
    predictors: list[str] = Field(default_factory=list)
    categorical_predictors: list[str] = Field(default_factory=list)
    reference_levels: dict[str, str] = Field(default_factory=dict)
    blocking_factors: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    var1: str | None = None
    var2: str | None = None
    row_vars: list[str] = Field(default_factory=list)
    col_vars: list[str] = Field(default_factory=list)
    layer_var: str | None = None
    crosstab_cells: list[Literal["expected", "row_pct", "col_pct", "total_pct", "std_resid"]] = Field(
        default_factory=lambda: ["row_pct"]
    )
    items: list[str] = Field(default_factory=list)
    cluster_var: str | None = None
    time_var: str | None = None
    between_var: str | None = None
    random_slope_var: str | None = None
    weight_var: str | None = None
    offset_var: str | None = None
    inflation_predictors: list[str] = Field(default_factory=list)

    # Statistical options
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    mu0: float = 0.0
    equal_var: bool = False  # Default Welch t-test (modern academic best practice)
    ss_type: Literal[1, 2, 3] = 3  # SPSS default: Type III sums of squares
    include_interactions: bool = False
    posthoc: Literal["tukey", "games_howell", "holm", "none"] = "tukey"
    corr_method: Literal["pearson", "spearman", "kendall"] = "pearson"

    # Esoteric GLM / Generalized options
    robust_norm: Literal["huber", "tukey", "andrew", "hampel"] = "huber"
    quantiles: list[float] = Field(default_factory=lambda: [0.25, 0.50, 0.75])
    glm_family: Literal[
        "gaussian",
        "binomial",
        "poisson",
        "negative_binomial",
        "gamma",
        "inverse_gaussian",
        "tweedie",
    ] = "binomial"
    glm_link: Literal["auto", "identity", "log", "logit", "probit", "cloglog", "inverse"] = "auto"
    tweedie_var_power: float = Field(1.5, ge=1.0, le=2.0)
    nb_alpha: float = Field(1.0, gt=0.0, le=100.0)
    ordinal_link: Literal["logit", "probit"] = "logit"
    zero_inflated_dist: Literal["poisson", "negative_binomial"] = "poisson"
    gee_cov_struct: Literal["exchangeable", "independence", "ar1"] = "exchangeable"

    # Psychometrics (EFA / PCA) & Survival options
    extraction: Literal["pca", "efa"] = "pca"
    rotation: Literal["varimax", "none"] = "varimax"
    n_factors: int | None = Field(default=None, ge=1, le=20)
    duration_var: str | None = None
    event_var: str | None = None
