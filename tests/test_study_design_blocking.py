"""Tests for Study Design & Blocking (Skeleton ANOVA, restricted randomization, exports, and Analyze blocking RE)."""

from __future__ import annotations

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dar.engine.analyze.datasets import StoredDataset, build_sample_dataset, load_dataset_from_bytes
from dar.engine.analyze.models import AnalyzeRequest
from dar.engine.analyze.runner import run_analysis
from dar.engine.design.blocking import (
    StudyDesignRequest,
    export_allocation_csv,
    export_allocation_xlsx,
    generate_study_design,
)
from dar.main import app

client = TestClient(app)


def _assert_skeleton_df_conservation(res):
    """Non-total rows in the pre-data Skeleton ANOVA must sum exactly to Total df = N - 1."""
    total_rows = [r for r in res.skeleton_anova if r.role == "total"]
    non_total_rows = [r for r in res.skeleton_anova if r.role != "total"]
    err_rows = [r for r in res.skeleton_anova if r.role == "error"]
    assert len(total_rows) == 1
    assert len(err_rows) == 1
    assert total_rows[0].df == res.total_units - 1
    assert sum(r.df for r in non_total_rows) == total_rows[0].df
    assert err_rows[0].df == res.residual_df


class TestStudyDesignEngine:
    def test_crd_skeleton_and_balanced_randomization(self):
        req = StudyDesignRequest(
            design_type="crd",
            treatments=["Control", "Drug_A", "Drug_B"],
            replicates_per_treatment=5,
            seed=42,
        )
        res = generate_study_design(req)
        assert res.total_units == 15
        assert res.residual_df == 12
        _assert_skeleton_df_conservation(res)

        trt_col = res.allocation_columns.index("Treatment")
        counts = pd.Series([r[trt_col] for r in res.allocation_rows]).value_counts().to_dict()
        assert counts == {"Control": 5, "Drug_A": 5, "Drug_B": 5}

    def test_rcbd_single_and_replicated_cells(self):
        # Single replicate per block × treatment (m = 1)
        req1 = StudyDesignRequest(
            design_type="rcbd",
            treatments=["Control", "Low", "High"],
            num_blocks=6,
            cell_replicates=1,
            block_label="Litter",
            seed=2026,
            expected_block_rho=0.40,
        )
        res1 = generate_study_design(req1)
        assert res1.total_units == 18
        assert res1.residual_df == 10  # (6-1)*(3-1)
        assert res1.expected_relative_efficiency is not None and res1.expected_relative_efficiency > 1.4
        _assert_skeleton_df_conservation(res1)

        # Restricted randomization: every treatment appears exactly once in every block
        blk_idx = res1.allocation_columns.index("Litter")
        trt_idx = res1.allocation_columns.index("Treatment")
        df1 = pd.DataFrame(res1.allocation_rows, columns=res1.allocation_columns)
        for blk, grp in df1.groupby("Litter"):
            assert sorted(grp["Treatment"].tolist()) == ["Control", "High", "Low"]

        # Replicated cells (m = 2) includes Block × Treatment interaction row
        req2 = StudyDesignRequest(
            design_type="rcbd",
            treatments=["Control", "Low", "High"],
            num_blocks=4,
            cell_replicates=2,
            block_label="Batch",
            seed=2026,
        )
        res2 = generate_study_design(req2)
        assert res2.total_units == 24
        assert res2.residual_df == 12  # b*t*(m-1) = 4*3*1
        assert any(r.role == "interaction" for r in res2.skeleton_anova)
        _assert_skeleton_df_conservation(res2)

        # Deterministic seed reproducibility
        res1_again = generate_study_design(req1)
        assert res1.allocation_rows == res1_again.allocation_rows

    def test_latin_square_single_and_replicated_uniqueness(self):
        for s in (1, 2):
            req = StudyDesignRequest(
                design_type="latin_square",
                treatments=["T1", "T2", "T3", "T4"],
                num_squares=s,
                row_block_label="Batch",
                col_block_label="Time",
                seed=77,
            )
            res = generate_study_design(req)
            assert res.total_units == 16 * s
            assert len(res.matrices) == s
            _assert_skeleton_df_conservation(res)

            # Verify every row and every column in each square contains all 4 treatments exactly once
            for mat in res.matrices:
                grid = [row[1:] for row in mat.rows]
                for r in grid:
                    assert sorted(r) == ["T1", "T2", "T3", "T4"]
                for c in range(4):
                    assert sorted(grid[r_i][c] for r_i in range(4)) == ["T1", "T2", "T3", "T4"]

    @pytest.mark.parametrize("t", [3, 4, 5, 7, 8, 9])
    def test_graeco_latin_exact_orthogonality_all_supported_orders(self, t: int):
        trts = [f"T{i + 1}" for i in range(t)]
        req = StudyDesignRequest(
            design_type="graeco_latin",
            treatments=trts,
            num_squares=1,
            row_block_label="RowB",
            col_block_label="ColB",
            third_block_label="Chamber",
            seed=101 + t,
        )
        res = generate_study_design(req)
        assert res.total_units == t * t
        _assert_skeleton_df_conservation(res)

        df = pd.DataFrame(res.allocation_rows, columns=res.allocation_columns)
        # All t^2 (Treatment, Chamber) pairs must be mutually distinct (orthogonal MOLS!)
        pairs = list(zip(df["Treatment"], df["Chamber"]))
        assert len(set(pairs)) == t * t
        # Every row and column has each treatment and each Greek factor once
        for _, grp in df.groupby("RowB"):
            assert len(set(grp["Treatment"])) == t
            assert len(set(grp["Chamber"])) == t
        for _, grp in df.groupby("ColB"):
            assert len(set(grp["Treatment"])) == t
            assert len(set(grp["Chamber"])) == t

    def test_graeco_latin_rejects_order_6_euler_theorem(self):
        with pytest.raises(ValueError, match="Euler"):
            StudyDesignRequest(
                design_type="graeco_latin",
                treatments=["T1", "T2", "T3", "T4", "T5", "T6"],
            )

    def test_bibd_exact_and_custom_blocks(self):
        # Exact C(4, 2) = 6 blocks: r = 3, lambda = 1, E = 4*1 / (2*3) = 2/3
        req = StudyDesignRequest(
            design_type="bibd",
            treatments=["A", "B", "C", "D"],
            block_size=2,
            auto_bibd_blocks=True,
            seed=99,
        )
        res = generate_study_design(req)
        assert res.total_units == 12
        assert res.bibd_efficiency_factor == pytest.approx(2.0 / 3.0, abs=1e-4)
        _assert_skeleton_df_conservation(res)

        # Custom block count (near-balanced IBD)
        req_custom = StudyDesignRequest(
            design_type="bibd",
            treatments=["A", "B", "C", "D", "E"],
            block_size=3,
            num_blocks=5,
            auto_bibd_blocks=False,
            seed=99,
        )
        res_c = generate_study_design(req_custom)
        assert res_c.total_units == 15
        _assert_skeleton_df_conservation(res_c)

    def test_csv_and_excel_exporters_and_api_routes(self):
        payload = {
            "design_type": "rcbd",
            "treatments": ["Vehicle", "Compound_1", "Compound_2"],
            "num_blocks": 5,
            "cell_replicates": 1,
            "block_label": "Litter",
            "seed": 1234,
            "expected_block_rho": 0.35,
        }
        resp = client.post("/api/design/study-design", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_units"] == 15
        assert data["residual_df"] == 8

        csv_resp = client.post("/api/design/study-design/export?format=csv", json=payload)
        assert csv_resp.status_code == 200
        assert "Unit_ID" in csv_resp.text
        assert "Litter" in csv_resp.text
        assert "Within_Block_Order" in csv_resp.text

        xlsx_resp = client.post("/api/design/study-design/export?format=xlsx", json=payload)
        assert xlsx_resp.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.content))
        assert set(wb.sheetnames) >= {"Allocation_Plan", "Skeleton_ANOVA", "Design_Summary"}


class TestAnalyzeAdditiveBlockingAndRE:
    def test_rcbd_one_obs_per_cell_never_saturates_even_with_interactions_enabled(self):
        """Construct a true 1-obs-per-cell RCBD with strong block effects and verify additive blocking & RE > 1."""
        rng = np.random.default_rng(2026)
        blocks = [f"Litter_{i + 1}" for i in range(8)]
        treatments = ["Control", "Low", "High"]
        block_eff = np.linspace(-10.0, 10.0, len(blocks))
        trt_eff = {"Control": 0.0, "Low": 4.0, "High": 9.0}

        rows = []
        for bi, blk in enumerate(blocks):
            for trt in treatments:
                y = 50.0 + block_eff[bi] + trt_eff[trt] + float(rng.normal(0, 1.5))
                rows.append({"litter": blk, "treatment": trt, "score": y})
        df = pd.DataFrame(rows)
        ds = load_dataset_from_bytes("rcbd_sim.csv", df.to_csv(index=False).encode("utf-8"))

        # Even if include_interactions=True, blocking_factors must stay strictly additive -> df_resid = (8-1)*(3-1) = 14!
        req = AnalyzeRequest(
            dataset_id=ds.dataset_id,
            analysis_type="anova",
            outcome="score",
            categorical_predictors=["treatment"],
            blocking_factors=["litter"],
            include_interactions=True,
        )
        res = run_analysis(ds, req)
        assert "Randomized Complete Block" in res.analysis_label
        # Verify residual df = 14 (not saturated!) and block row annotated
        aov_tbl = res.tables[0]
        sources = [r[0] for r in aov_tbl.rows]
        assert any("[Block]" in s for s in sources)
        resid_row = [r for r in aov_tbl.rows if r[0] == "Residual"][0]
        assert resid_row[2] == 14

        # Blocking Efficiency Summary table must report RE >> 1.0
        eff_tables = [t for t in res.tables if "Blocking Efficiency" in t.title]
        assert len(eff_tables) == 1
        fisher_re_row = [r for r in eff_tables[0].rows if "Fisher df-Adjusted" in r[0]][0]
        re_val = float(str(fisher_re_row[1]).replace("×", ""))
        assert re_val > 3.0
        assert any(k.label == "Blocking RE" for k in res.kpis)
        assert res.design_bridge is not None
        assert res.design_bridge.test_family == "anova_rcbd"

    def test_blocked_ancova_with_covariate_and_blocking_factor(self):
        """Ensure EMM calculation works cleanly when both covariates AND additive blocking_factors are active."""
        ds = build_sample_dataset("clinical_trial")
        req = AnalyzeRequest(
            dataset_id=ds.dataset_id,
            analysis_type="anova",
            outcome="post_score",
            categorical_predictors=["treatment"],
            blocking_factors=["clinic_id"],
            covariates=["baseline_score"],
            include_interactions=True,
        )
        res = run_analysis(ds, req)
        assert "Blocked ANCOVA" in res.analysis_label
        assert any("Estimated Marginal Means" in t.title for t in res.tables)
        assert any("Blocking Efficiency" in t.title for t in res.tables)
