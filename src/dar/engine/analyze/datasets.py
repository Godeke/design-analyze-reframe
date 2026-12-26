"""M1 Data Workspace: ingestion for CSV, Excel, SPSS (.sav), SAS (.sas7bdat/.xpt), and Stata (.dta)."""

from __future__ import annotations

from collections import OrderedDict
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat

from dar.engine.analyze.models import DatasetSummary, DataTransform, VariableInfo

SUPPORTED_EXTENSIONS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".xlsx": "excel",
    ".sav": "spss",
    ".zsav": "spss",
    ".dta": "stata",
    ".sas7bdat": "sas",
    ".xpt": "sas_xport",
}


@dataclass
class StoredDataset:
    dataset_id: str
    name: str
    source_format: str
    df: pd.DataFrame
    variable_labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    variable_measures: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    raw_df: pd.DataFrame | None = None
    transforms: list[DataTransform] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.raw_df is None:
            self.raw_df = self.df.copy()


_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]")


def normalize_session_id(raw: str | None) -> str:
    """Sanitize a caller-provided X-DAR-Session header, defaulting to 'local'."""
    if not raw:
        return "local"
    cleaned = _SESSION_RE.sub("", raw.strip())[:64]
    return cleaned or "local"


class DatasetStore:
    """Session-scoped, bounded LRU workspace store (local-first & multi-user hosted-ready)."""

    def __init__(
        self,
        max_datasets_per_session: int | None = None,
        max_sessions: int | None = None,
    ) -> None:
        self.max_datasets_per_session = max_datasets_per_session or int(
            os.environ.get("DAR_MAX_DATASETS_PER_SESSION", "20")
        )
        self.max_sessions = max_sessions or int(os.environ.get("DAR_MAX_SESSIONS", "200"))
        self._sessions: OrderedDict[str, OrderedDict[str, StoredDataset]] = OrderedDict()

    def _bucket(self, session_id: str, create: bool = False) -> OrderedDict[str, StoredDataset]:
        sid = normalize_session_id(session_id)
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        if not create:
            return OrderedDict()
        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)
        bucket: OrderedDict[str, StoredDataset] = OrderedDict()
        self._sessions[sid] = bucket
        return bucket

    def put(self, ds: StoredDataset, session_id: str = "local") -> DatasetSummary:
        bucket = self._bucket(session_id, create=True)
        if ds.dataset_id in bucket:
            bucket.move_to_end(ds.dataset_id)
        bucket[ds.dataset_id] = ds
        while len(bucket) > self.max_datasets_per_session:
            bucket.popitem(last=False)
        return summarize_dataset(ds)

    def get(self, dataset_id: str, session_id: str = "local") -> StoredDataset:
        bucket = self._bucket(session_id, create=False)
        if dataset_id not in bucket:
            raise KeyError(f"Dataset '{dataset_id}' not found. Load a file or sample dataset first.")
        bucket.move_to_end(dataset_id)
        return bucket[dataset_id]

    def list_summaries(self, session_id: str = "local") -> list[dict[str, Any]]:
        bucket = self._bucket(session_id, create=False)
        return [
            {
                "dataset_id": ds.dataset_id,
                "name": ds.name,
                "source_format": ds.source_format,
                "n_rows": int(len(ds.df)),
                "n_cols": int(len(ds.df.columns)),
            }
            for ds in bucket.values()
        ]

    def delete(self, dataset_id: str, session_id: str = "local") -> None:
        bucket = self._bucket(session_id, create=False)
        bucket.pop(dataset_id, None)


def _clean_json_val(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 6)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return None
    return str(val)


def _infer_variable_type(series: pd.Series) -> str:
    non_null = series.dropna()
    n_unique = int(non_null.nunique())
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "binary"
    if pd.api.types.is_numeric_dtype(series):
        if n_unique == 2:
            vals = set(non_null.unique().tolist())
            if vals <= {0, 1, 0.0, 1.0}:
                return "binary"
        return "numeric"
    if n_unique <= 2:
        return "binary"
    if n_unique <= max(20, int(0.15 * max(len(non_null), 1))):
        return "categorical"
    return "text"


def summarize_dataset(ds: StoredDataset, preview_limit: int = 12) -> DatasetSummary:
    df = ds.df
    variables: list[VariableInfo] = []
    for col in df.columns:
        ser = df[col]
        non_null = ser.dropna()
        samples = [_clean_json_val(v) for v in non_null.unique()[:5]]
        inf_type = _infer_variable_type(ser)
        n_uniq = int(non_null.nunique())
        is_int_like = pd.api.types.is_integer_dtype(ser) or (
            pd.api.types.is_numeric_dtype(ser)
            and n_uniq <= 20
            and len(non_null) > 0
            and bool(np.allclose(non_null.to_numpy(dtype=float), np.round(non_null.to_numpy(dtype=float))))
        )
        levels: list[str] = []
        if (inf_type in ("categorical", "binary") or is_int_like or str(col) in ds.value_labels) and 2 <= n_uniq <= 50:
            levels = sorted(str(v) for v in non_null.unique().tolist())
        val_lbls = {str(k): str(v) for k, v in ds.value_labels.get(col, {}).items()}

        raw_measure = ds.variable_measures.get(str(col), "").lower()
        if raw_measure in ("nominal", "ordinal", "scale"):
            measure: str = raw_measure
        elif inf_type in ("categorical", "binary"):
            measure = "nominal"
        elif is_int_like and 2 <= n_uniq <= 15:
            measure = "ordinal"
        elif str(col) in ds.value_labels and 2 <= n_uniq <= 50:
            measure = "ordinal" if pd.api.types.is_numeric_dtype(ser) else "nominal"
        else:
            measure = "scale"

        variables.append(
            VariableInfo(
                name=str(col),
                label=ds.variable_labels.get(str(col)),
                inferred_type=inf_type,
                measurement_level=measure,
                dtype=str(ser.dtype),
                n_non_null=int(len(non_null)),
                n_missing=int(ser.isna().sum()),
                n_unique=int(non_null.nunique()),
                sample_values=samples,
                levels=levels,
                value_labels=val_lbls,
            )
        )

    preview_rows: list[dict[str, Any]] = []
    for _, row in df.head(preview_limit).iterrows():
        preview_rows.append({str(k): _clean_json_val(v) for k, v in row.items()})

    return DatasetSummary(
        dataset_id=ds.dataset_id,
        name=ds.name,
        source_format=ds.source_format,
        n_rows=int(len(df)),
        raw_n_rows=int(len(ds.raw_df)) if ds.raw_df is not None else int(len(df)),
        n_cols=int(len(df.columns)),
        variables=variables,
        preview_rows=preview_rows,
        transforms=list(ds.transforms),
        notes=ds.notes,
    )


def _extract_pyreadstat_metadata(
    meta: Any,
) -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, str]]:
    var_labels: dict[str, str] = {}
    if getattr(meta, "column_names_to_labels", None):
        for k, v in meta.column_names_to_labels.items():
            if v:
                var_labels[str(k)] = str(v)

    val_labels: dict[str, dict[str, str]] = {}
    if getattr(meta, "variable_value_labels", None):
        for col, mapping in meta.variable_value_labels.items():
            if mapping:
                val_labels[str(col)] = {str(k): str(v) for k, v in mapping.items()}

    var_measures: dict[str, str] = {}
    if getattr(meta, "variable_measure", None):
        for col, meas in meta.variable_measure.items():
            if meas and str(meas).lower() in ("nominal", "ordinal", "scale"):
                var_measures[str(col)] = str(meas).lower()
    return var_labels, val_labels, var_measures


def load_dataset_from_bytes(filename: str, content: bytes) -> StoredDataset:
    """Parse CSV, TSV, Excel, SPSS (.sav/.zsav), Stata (.dta), or SAS (.sas7bdat/.xpt)."""
    ext = Path(filename).suffix.lower()
    if ext == ".xls":
        raise ValueError(
            "Legacy binary Excel (.xls) files are not supported by openpyxl. "
            "Please save the workbook as .xlsx or .csv and upload again."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext}'. Supported formats: {supported}.")

    fmt = SUPPORTED_EXTENSIONS[ext]
    var_labels: dict[str, str] = {}
    val_labels: dict[str, dict[str, str]] = {}
    var_measures: dict[str, str] = {}
    notes: list[str] = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if fmt == "csv":
            df = pd.read_csv(tmp_path)
        elif fmt == "tsv":
            df = pd.read_csv(tmp_path, sep="\t")
        elif fmt == "excel":
            df = pd.read_excel(tmp_path, engine="openpyxl")
        elif fmt == "spss":
            df, meta = pyreadstat.read_sav(tmp_path)
            var_labels, val_labels, var_measures = _extract_pyreadstat_metadata(meta)
            notes.append("Imported SPSS metadata (variable labels, value labels, and measurement levels preserved).")
        elif fmt == "stata":
            df, meta = pyreadstat.read_dta(tmp_path)
            var_labels, val_labels, var_measures = _extract_pyreadstat_metadata(meta)
            notes.append("Imported Stata metadata (variable labels and value labels preserved).")
        elif fmt == "sas":
            df, meta = pyreadstat.read_sas7bdat(tmp_path)
            var_labels, val_labels, var_measures = _extract_pyreadstat_metadata(meta)
            notes.append("Imported SAS7BDAT dataset and variable labels.")
        elif fmt == "sas_xport":
            df, meta = pyreadstat.read_xport(tmp_path)
            var_labels, val_labels, var_measures = _extract_pyreadstat_metadata(meta)
            notes.append("Imported SAS XPORT (.xpt) dataset and variable labels.")
        else:
            raise ValueError(f"Unsupported format: {fmt}")
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    if df.empty or len(df.columns) == 0:
        raise ValueError("Uploaded dataset contains no rows or columns.")

    # Normalize column names to clean strings
    df.columns = [str(c).strip() for c in df.columns]

    return StoredDataset(
        dataset_id=uuid.uuid4().hex[:10],
        name=Path(filename).name,
        source_format=fmt,
        df=df,
        variable_labels=var_labels,
        value_labels=val_labels,
        variable_measures=var_measures,
        notes=notes,
    )


def build_sample_dataset(sample_id: str) -> StoredDataset:
    """Create deterministic, realistic academic datasets to exercise every Analyze model."""
    rng = np.random.default_rng(42)

    if sample_id == "clinical_trial":
        n = 150
        arms = np.repeat(["Control", "Drug_Low", "Drug_High"], n // 3)
        site = np.tile(["Urban", "Rural"], n // 2)
        clinic_id = np.repeat([f"Clinic_{i:02d}" for i in range(1, 16)], 10)
        age = np.round(rng.normal(48, 11, n), 1)
        baseline = np.round(rng.normal(52, 8.5, n), 2)

        arm_eff = np.where(arms == "Control", 0.0, np.where(arms == "Drug_Low", 5.8, 10.6))
        site_eff = np.where(site == "Urban", 1.8, 0.0)
        inter_eff = np.where((arms == "Drug_High") & (site == "Urban"), 2.4, 0.0)
        clinic_re = np.repeat(rng.normal(0, 2.2, 15), 10)

        post_score = np.round(
            18.0 + 0.68 * baseline + arm_eff + site_eff + inter_eff + clinic_re + rng.normal(0, 5.2, n),
            2,
        )
        # Inject 3 realistic outliers for robust/quantile regression demonstrations
        post_score[4] += 26.0
        post_score[71] -= 22.0
        post_score[123] += 24.0

        biomarker_b = np.round(
            30.0 + 0.35 * baseline + 0.75 * arm_eff - 0.15 * age + rng.normal(0, 4.5, n),
            2,
        )

        # Binary remission (Logistic / Probit)
        logits = -2.1 + 0.03 * (baseline - 50) + 0.24 * arm_eff - 0.02 * (age - 48)
        remission = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))

        # Ordinal clinical improvement (1=Worse .. 5=Markedly Improved)
        latent_ord = 0.22 * arm_eff + 0.04 * (baseline - 50) + rng.logistic(0, 1.0, n)
        severity_rating = np.digitize(latent_ord, bins=[-1.2, 0.2, 1.5, 2.9]) + 1

        # Zero-inflated adverse event counts (Poisson / NB / ZIP / ZINB)
        is_struct_zero = rng.binomial(1, 0.42, n)
        lam = np.exp(0.35 + 0.08 * (arms == "Drug_Low") + 0.48 * (arms == "Drug_High") + 0.015 * (age - 48))
        adverse_events = np.where(is_struct_zero == 1, 0, rng.poisson(lam))

        # Tweedie-like healthcare cost: point mass at 0 + right-skewed positive Gamma costs
        has_cost = rng.binomial(1, 0.72, n)
        cost_mu = np.exp(6.1 - 0.18 * (arms == "Drug_Low") - 0.36 * (arms == "Drug_High") + 0.012 * (age - 48))
        raw_cost = rng.gamma(shape=2.4, scale=cost_mu / 2.4)
        healthcare_cost = np.round(np.where(has_cost == 1, raw_cost, 0.0), 2)

        # 5-item Likert satisfaction scale (Cronbach's alpha ~ 0.84)
        latent_sat = rng.normal(3.4, 0.85, n) + 0.05 * arm_eff
        items = {}
        for j in range(1, 6):
            raw = np.clip(np.round(latent_sat + rng.normal(0, 0.55, n)), 1, 5).astype(int)
            items[f"scale_item{j}"] = raw

        # Time-to-event survival follow-up (days) & event indicator (0=Censored, 1=Event)
        haz_rate = 0.008 * np.exp(-0.55 * (arms == "Drug_Low") - 0.95 * (arms == "Drug_High") + 0.02 * (age - 48))
        true_time = rng.exponential(1.0 / haz_rate)
        censor_time = rng.uniform(90, 365, n)
        followup_days = np.round(np.minimum(true_time, censor_time), 1)
        event_occurred = (true_time <= censor_time).astype(int)

        df = pd.DataFrame(
            {
                "subject_id": [f"S{i:03d}" for i in range(1, n + 1)],
                "clinic_id": clinic_id,
                "treatment": arms,
                "site": site,
                "age": age,
                "baseline_score": baseline,
                "post_score": post_score,
                "biomarker_b": biomarker_b,
                "remission": remission,
                "improvement_ordinal": severity_rating,
                "adverse_events": adverse_events,
                "healthcare_cost": healthcare_cost,
                "followup_days": followup_days,
                "event_occurred": event_occurred,
                **items,
            }
        )
        return StoredDataset(
            dataset_id="sample_clinical_trial",
            name="clinical_trial_sample.sav (built-in)",
            source_format="sample",
            df=df,
            variable_labels={
                "treatment": "Randomized Treatment Arm",
                "site": "Clinical Site Stratum",
                "baseline_score": "Baseline Symptom Score",
                "post_score": "Post-Treatment Outcome Score",
                "biomarker_b": "Secondary Biomarker Outcome",
                "remission": "Clinical Remission (0=No, 1=Yes)",
                "improvement_ordinal": "Clinician Global Improvement (1-5)",
                "adverse_events": "Count of Adverse Events (Zero-Inflated)",
                "healthcare_cost": "90-Day Healthcare Cost USD (Tweedie/Gamma)",
                "followup_days": "Follow-Up Time to Event / Censoring (Days)",
                "event_occurred": "Clinical Event Indicator (0=Censored, 1=Event)",
            },
            value_labels={
                "remission": {"0": "No Remission", "1": "Remission"},
                "event_occurred": {"0": "Censored", "1": "Event"},
                "improvement_ordinal": {
                    "1": "Worse",
                    "2": "No Change",
                    "3": "Minimal",
                    "4": "Much Improved",
                    "5": "Markedly Improved",
                },
            },
            notes=[
                "Built-in multi-purpose clinical trial dataset (N = 150, 15 clinics) suitable for t-tests, ANOVA/ANCOVA, MANOVA, MixedLM, RLM/Quantile, Logistic/Ordinal, Zero-Inflated Counts, and Tweedie GLMs."
            ],
        )

    if sample_id == "longitudinal_growth":
        n_subj = 50
        times = np.array([0, 1, 2, 3])
        rows = []
        for i in range(n_subj):
            subj = f"P{i + 1:03d}"
            grp = "Intervention" if i >= n_subj // 2 else "Control"
            b0 = rng.normal(0.0, 4.2)
            b1 = rng.normal(0.0, 1.1)
            cov = float(np.round(rng.normal(0.0, 1.0), 2))
            for t in times:
                trt_slope = 2.4 if grp == "Intervention" else 0.7
                y = 45.0 + b0 + (trt_slope + b1) * t + 1.9 * cov + rng.normal(0, 2.3)
                logit_p = -1.1 + 0.55 * t + (0.95 if grp == "Intervention" else 0.0) + 0.25 * b0 / 4.2
                bin_y = int(rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_p))))
                rows.append(
                    {
                        "subject_id": subj,
                        "group": grp,
                        "time": int(t),
                        "covariate": cov,
                        "outcome": round(float(y), 2),
                        "binary_success": bin_y,
                    }
                )
        df = pd.DataFrame(rows)
        return StoredDataset(
            dataset_id="sample_longitudinal_growth",
            name="longitudinal_growth_sample.dta (built-in)",
            source_format="sample",
            df=df,
            variable_labels={
                "subject_id": "Participant Cluster ID",
                "group": "Experimental Condition",
                "time": "Measurement Wave (0-3)",
                "covariate": "Standardized Baseline Covariate",
                "outcome": "Repeated Continuous Outcome",
                "binary_success": "Repeated Binary Success Indicator",
            },
            notes=[
                "Built-in longitudinal panel dataset (50 participants × 4 waves = 200 observations) ideal for Linear Mixed-Effects Models (MixedLM) and Generalized Estimating Equations (GEE)."
            ],
        )

    raise ValueError(f"Unknown sample dataset '{sample_id}'. Available: clinical_trial, longitudinal_growth.")


# Module-level store instance (pre-seeded lazily or on startup)
DATASET_STORE = DatasetStore()
