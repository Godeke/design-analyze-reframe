"""Reproducible Python script generators for Design and Analyze runs."""

from __future__ import annotations

import pprint

from dar.engine.analyze.models import AnalyzeRequest
from dar.engine.design.models import PowerRequest


def generate_design_python_script(req: PowerRequest) -> str:
    """Return a clean, self-contained Python script reproducing a Design power calculation."""
    payload = req.model_dump(mode="json", exclude_none=True)
    formatted = pprint.pformat(payload, indent=4, sort_dicts=False)
    return f'''"""Reproducible Power & Sample Size Script (Design-Analyze-Review)."""

from dar.engine.design.models import PowerRequest
from dar.engine.design.power import run_power_analysis
from dar.engine.review.narrative import generate_methods_narrative
from dar.engine.review.tables import render_apa_tables

request = PowerRequest(**{formatted})
result = run_power_analysis(request)
tables = render_apa_tables(result)

print("=== Draft APA Methods ===")
print(generate_methods_narrative(result))
print("\\n=== APA Markdown Table ===")
print(tables.markdown)
'''


def generate_analyze_python_script(
    req: AnalyzeRequest,
    dataset_name: str,
    source_format: str,
    transforms: list | None = None,
) -> str:
    """Return a clean, self-contained Python script reproducing an Analyze model run."""
    payload = req.model_dump(mode="json", exclude_defaults=True)
    payload["dataset_id"] = req.dataset_id
    payload["analysis_type"] = req.analysis_type
    formatted = pprint.pformat(payload, indent=4, sort_dicts=False)

    if source_format == "sample":
        sample_id = req.dataset_id.removeprefix("sample_")
        load_block = (
            "from dar.engine.analyze.datasets import build_sample_dataset\n\n"
            f'ds = build_sample_dataset("{sample_id}")'
        )
    else:
        load_block = (
            "from pathlib import Path\n"
            "from dar.engine.analyze.datasets import load_dataset_from_bytes\n\n"
            f'data_path = Path("{dataset_name}")  # Update path to your local dataset file\n'
            "ds = load_dataset_from_bytes(data_path.name, data_path.read_bytes())"
        )

    prep_block = ""
    if transforms:
        t_dicts = [t.model_dump(mode="json", exclude_defaults=True) for t in transforms]
        t_fmt = pprint.pformat(t_dicts, indent=4, sort_dicts=False)
        prep_block = (
            "\nfrom dar.engine.analyze.models import DataTransform\n"
            "from dar.engine.analyze.prep import apply_transforms\n\n"
            f"transforms = [DataTransform(**step) for step in {t_fmt}]\n"
            "ds.df, ds.transforms = apply_transforms(ds.raw_df, transforms)\n"
        )

    return f'''"""Reproducible Statistical Analysis Script (Design-Analyze-Review)."""

{load_block}
{prep_block}
from dar.engine.analyze.models import AnalyzeRequest
from dar.engine.analyze.runner import run_analysis
from dar.engine.review.tables import render_analysis_tables

request = AnalyzeRequest(**{formatted})
result = run_analysis(ds, request)
tables = render_analysis_tables(result)

print("=== Draft APA Results ===")
print(result.narrative)
print("\\n=== APA Markdown Tables ===")
print(tables.markdown)
'''
