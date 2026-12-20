"""Design pillar API routes: power & sample size, effect-size converters, and study design/blocking."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from dar.engine.design.blocking import (
    StudyDesignRequest,
    StudyDesignResult,
    export_allocation_csv,
    export_allocation_xlsx,
    generate_study_design,
)
from dar.engine.design.models import (
    EffectSizeConvertRequest,
    EffectSizeConvertResponse,
    PowerRequest,
    PowerResult,
)
from dar.engine.design.power import FAMILY_META, convert_effect_size, run_power_analysis
from dar.engine.review.narrative import generate_methods_narrative
from dar.engine.review.tables import render_apa_tables

router = APIRouter(prefix="/api/design", tags=["Design"])


class TablesPayload(BaseModel):
    html: str
    markdown: str
    latex: str


class PowerBundleResponse(BaseModel):
    result: PowerResult
    narrative: str
    tables: TablesPayload


@router.get("/families")
def list_test_families() -> list[dict]:
    """Return metadata and Cohen benchmarks for all supported v1 test families."""
    items = []
    for fam, meta in FAMILY_META.items():
        items.append(
            {
                "id": fam.value,
                "label": meta.label,
                "metric_name": meta.metric_name,
                "symbol": meta.symbol,
                "supports_tails": meta.supports_tails,
                "benchmarks": meta.benchmarks,
            }
        )
    return items


@router.post("/power", response_model=PowerBundleResponse)
def compute_power(req: PowerRequest) -> PowerBundleResponse:
    """Compute exact power/sample size + APA tables + draft Methods narrative."""
    try:
        result = run_power_analysis(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    tables = render_apa_tables(result)
    narrative = generate_methods_narrative(result)
    return PowerBundleResponse(
        result=result,
        narrative=narrative,
        tables=TablesPayload(
            html=tables.html,
            markdown=tables.markdown,
            latex=tables.latex,
        ),
    )


@router.post("/convert-effect-size", response_model=EffectSizeConvertResponse)
def convert_es(req: EffectSizeConvertRequest) -> EffectSizeConvertResponse:
    """Convert raw means/SDs, eta-squared, R-squared, proportions, or Cramer's V."""
    try:
        return convert_effect_size(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/study-design", response_model=StudyDesignResult)
def build_study_design(req: StudyDesignRequest) -> StudyDesignResult:
    """Generate a reproducible blocked/unblocked randomization plan and pre-data Skeleton ANOVA."""
    try:
        return generate_study_design(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/study-design/export")
def export_study_design(
    req: StudyDesignRequest,
    format: Literal["csv", "xlsx"] = Query("csv"),
) -> Response:
    """Download the generated restricted randomization run-sheet as CSV or multi-sheet Excel (.xlsx)."""
    try:
        result = generate_study_design(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if format == "xlsx":
        payload = export_allocation_xlsx(result)
        return Response(
            content=payload,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="dar_allocation_{result.design_type}_seed{result.seed}.xlsx"'
            },
        )
    csv_bytes = export_allocation_csv(result)
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="dar_allocation_{result.design_type}_seed{result.seed}.csv"'
        },
    )
