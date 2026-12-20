"""Analyze pillar API routes: dataset workspace (CSV/XLSX/SPSS/SAS/Stata) & statistical execution."""

from __future__ import annotations

import os

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from dar.engine.analyze.datasets import (
    DATASET_STORE,
    SUPPORTED_EXTENSIONS,
    build_sample_dataset,
    load_dataset_from_bytes,
    normalize_session_id,
    summarize_dataset,
)
from dar.engine.analyze.models import AnalysisResult, AnalyzeRequest, DatasetSummary
from dar.engine.analyze.runner import ANALYSIS_CATALOG, run_analysis
from dar.engine.review.tables import render_analysis_tables

router = APIRouter(prefix="/api/analyze", tags=["Analyze"])


class AnalyzeTablesPayload(BaseModel):
    html: str
    markdown: str
    latex: str


class AnalyzeBundleResponse(BaseModel):
    result: AnalysisResult
    tables: AnalyzeTablesPayload


@router.get("/status")
def analyze_status() -> dict:
    """Return status and available modules for the Analyze pillar."""
    return {
        "status": "active",
        "supported_formats": sorted(SUPPORTED_EXTENSIONS.keys()),
        "available_analyses": len(ANALYSIS_CATALOG),
        "sample_datasets": [
            {"id": "clinical_trial", "label": "Clinical Trial (N = 150, 15 clinics, Likert/counts/costs)"},
            {"id": "longitudinal_growth", "label": "Longitudinal Panel (50 subjects × 4 waves = 200 rows)"},
        ],
    }


@router.get("/catalog")
def get_analysis_catalog() -> list[dict]:
    """Return the full catalog of supported statistical analyses."""
    return ANALYSIS_CATALOG


@router.get("/datasets")
def list_datasets(x_dar_session: str | None = Header(default=None, alias="X-DAR-Session")) -> dict:
    """List loaded workspace datasets and built-in sample datasets."""
    sid = normalize_session_id(x_dar_session)
    return {
        "loaded": DATASET_STORE.list_summaries(session_id=sid),
        "samples": [
            {"id": "clinical_trial", "label": "Clinical Trial (N = 150 · multi-model)"},
            {"id": "longitudinal_growth", "label": "Longitudinal Panel (N = 200 · MixedLM / GEE)"},
        ],
        "supported_formats": sorted(SUPPORTED_EXTENSIONS.keys()),
    }


@router.post("/datasets/upload", response_model=DatasetSummary)
async def upload_dataset(
    file: UploadFile = File(...),
    x_dar_session: str | None = Header(default=None, alias="X-DAR-Session"),
) -> DatasetSummary:
    """Upload CSV, TSV, Excel (.xlsx), SPSS (.sav/.zsav), Stata (.dta), or SAS (.sas7bdat/.xpt)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    max_mb = float(os.environ.get("DAR_MAX_UPLOAD_MB", "50"))
    max_bytes = int(max_mb * 1024 * 1024)
    content = await file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds the maximum allowed size of {max_mb:g} MB.",
        )
    try:
        ds = load_dataset_from_bytes(file.filename, content)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DATASET_STORE.put(ds, session_id=normalize_session_id(x_dar_session))


@router.post("/datasets/sample/{sample_id}", response_model=DatasetSummary)
def load_sample_dataset(
    sample_id: str,
    x_dar_session: str | None = Header(default=None, alias="X-DAR-Session"),
) -> DatasetSummary:
    """Load one of the built-in academic sample datasets into the local workspace."""
    try:
        ds = build_sample_dataset(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DATASET_STORE.put(ds, session_id=normalize_session_id(x_dar_session))


@router.get("/datasets/{dataset_id}", response_model=DatasetSummary)
def get_dataset_summary(
    dataset_id: str,
    x_dar_session: str | None = Header(default=None, alias="X-DAR-Session"),
) -> DatasetSummary:
    """Retrieve variable metadata, SPSS/SAS/Stata labels, and row preview for a loaded dataset."""
    try:
        ds = DATASET_STORE.get(dataset_id, session_id=normalize_session_id(x_dar_session))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return summarize_dataset(ds)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    x_dar_session: str | None = Header(default=None, alias="X-DAR-Session"),
) -> dict[str, str]:
    """Remove a dataset from the current workspace session."""
    sid = normalize_session_id(x_dar_session)
    try:
        DATASET_STORE.get(dataset_id, session_id=sid)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    DATASET_STORE.delete(dataset_id, session_id=sid)
    return {"status": "deleted", "dataset_id": dataset_id}


@router.post("/run", response_model=AnalyzeBundleResponse)
def execute_analysis(
    req: AnalyzeRequest,
    x_dar_session: str | None = Header(default=None, alias="X-DAR-Session"),
) -> AnalyzeBundleResponse:
    """Run any supported statistical model and return results + APA HTML/Markdown/LaTeX tables."""
    try:
        ds = DATASET_STORE.get(req.dataset_id, session_id=normalize_session_id(x_dar_session))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        result = run_analysis(ds, req)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    tables = render_analysis_tables(result)
    return AnalyzeBundleResponse(
        result=result,
        tables=AnalyzeTablesPayload(html=tables.html, markdown=tables.markdown, latex=tables.latex),
    )
