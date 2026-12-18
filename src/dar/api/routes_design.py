"""Design pillar API routes: power & sample size and effect-size converters."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from dar.engine.design.models import (
    EffectSizeConvertRequest,
    EffectSizeConvertResponse,
    PowerRequest,
    PowerResult,
)
from dar.engine.design.power import FAMILY_META, convert_effect_size, run_power_analysis
from dar.engine.reframe.narrative import generate_methods_narrative
from dar.engine.reframe.tables import render_apa_tables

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
