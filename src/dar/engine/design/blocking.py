"""Study Design, Pre-Data Skeleton ANOVA (df) Tables, and Restricted Randomization Plans.

Aligned with Reynolds (2026), *eNeuro* 13(2), ENEURO.0006-26.2026:
"Experimental Designs for Preclinical Neuroscience Experiments: Part 2—Blocking and Blocked Designs".
"""

from __future__ import annotations

import csv
import io
import itertools
import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator


class StudyDesignRequest(BaseModel):
    """Input configuration for generating a reproducible experimental layout & Skeleton ANOVA."""

    design_type: Literal["crd", "rcbd", "latin_square", "graeco_latin", "bibd"] = "rcbd"
    treatments: list[str] = Field(
        default_factory=lambda: ["Control", "Drug_Low", "Drug_High"],
        min_length=2,
        max_length=12,
    )
    seed: int = Field(default=2026, ge=0, le=2_147_483_647)

    # CRD / RCBD parameters
    replicates_per_treatment: int = Field(default=6, ge=2, le=200, description="CRD replicates per treatment")
    num_blocks: int = Field(default=6, ge=2, le=100, description="RCBD or BIBD number of blocks")
    cell_replicates: int = Field(default=1, ge=1, le=20, description="RCBD sub-replicates per block × treatment cell")
    block_label: str = Field(default="Block", min_length=1, max_length=32)

    # Latin / Graeco-Latin Square parameters
    num_squares: int = Field(default=1, ge=1, le=20, description="Number of replicated Latin / Graeco-Latin squares")
    row_block_label: str = Field(default="RowBlock", min_length=1, max_length=32)
    col_block_label: str = Field(default="ColBlock", min_length=1, max_length=32)
    third_block_label: str = Field(default="Factor3", min_length=1, max_length=32)

    # BIBD parameters
    block_size: int = Field(default=2, ge=2, le=11, description="Incomplete block size k (must be < num treatments)")
    auto_bibd_blocks: bool = Field(
        default=True,
        description="Automatically choose minimal balanced block count C(t, k) when practical",
    )

    # Expected blocking variance reduction (for prospective Relative Efficiency & 3Rs estimate)
    expected_block_rho: float = Field(
        default=0.35,
        ge=0.0,
        le=0.90,
        description="Expected share of residual variance explained by blocking factor(s) (0 to 0.90)",
    )

    @model_validator(mode="after")
    def validate_design(self) -> "StudyDesignRequest":
        cleaned = [t.strip() for t in self.treatments if t.strip()]
        if len(cleaned) < 2:
            raise ValueError("Provide at least 2 distinct treatment names.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Treatment names must be unique.")
        self.treatments = cleaned
        t = len(cleaned)

        if self.design_type == "latin_square" and t < 3:
            raise ValueError("Latin Square designs require at least 3 treatments.")
        if self.design_type == "graeco_latin":
            if t < 3 or t > 9:
                raise ValueError("Graeco-Latin Squares are supported for 3 to 9 treatments (excluding t = 6).")
            if t == 6:
                raise ValueError(
                    "No 6×6 Graeco-Latin Square exists (Euler's 36 Officers Theorem / Tarry 1900). "
                    "Use a 5×5, 7×7, or Replicated Latin Square instead."
                )
        if self.design_type == "bibd":
            if t < 3:
                raise ValueError("Incomplete Block Designs require at least 3 treatments.")
            if self.block_size >= t:
                raise ValueError(
                    f"Incomplete block size k ({self.block_size}) must be strictly less than "
                    f"the number of treatments t ({t}). Use RCBD when k = t."
                )
        return self


class SkeletonAnovaRow(BaseModel):
    source: str
    df_formula: str
    df: int
    role: Literal["treatment", "blocking", "interaction", "error", "total"]


class MatrixPreview(BaseModel):
    title: str
    row_header: str
    col_headers: list[str]
    rows: list[list[str]]


class StudyDesignKpi(BaseModel):
    label: str
    value: str
    sub: str = ""


class StudyDesignResult(BaseModel):
    design_type: str
    design_label: str
    seed: int
    num_treatments: int
    total_units: int
    residual_df: int
    expected_relative_efficiency: float | None = None
    bibd_efficiency_factor: float | None = None
    kpis: list[StudyDesignKpi] = Field(default_factory=list)
    skeleton_anova: list[SkeletonAnovaRow] = Field(default_factory=list)
    matrices: list[MatrixPreview] = Field(default_factory=list)
    allocation_columns: list[str] = Field(default_factory=list)
    allocation_rows: list[list[Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    narrative: str = ""


def _fisher_expected_re(rho: float, df_blocked: int, df_crd: int) -> float:
    """Fisher df-adjusted expected Relative Efficiency of blocking vs unblocked CRD."""
    if df_blocked <= 0 or df_crd <= 0:
        return 1.0
    df_factor = ((df_blocked + 1.0) * (df_crd + 3.0)) / ((df_blocked + 3.0) * (df_crd + 1.0))
    return float((1.0 / max(1.0 - rho, 1e-6)) * df_factor)


def _mead_df_note(residual_df: int, design_label: str) -> str:
    """Mead's Resource Equation guideline (10 <= error df <= 20 for preclinical studies)."""
    if residual_df < 6:
        return (
            f"Warning: Residual error df = {residual_df} is very small (< 6), yielding low power and wide "
            f"confidence intervals. Increase blocks/replicates (or replicate squares) to reach ≥ 10 error df."
        )
    if residual_df < 10:
        return (
            f"Caution: Residual error df = {residual_df} is below Mead's recommended preclinical minimum (10–20 df). "
            f"Adding 1–2 blocks/replicates will substantially stabilize error variance estimation."
        )
    if residual_df <= 20:
        return (
            f"Residual error df = {residual_df} sits squarely within Mead's resource-equation sweet spot (10–20 df) "
            f"for {design_label}, balancing statistical precision against experimental unit count (3Rs)."
        )
    return (
        f"Residual error df = {residual_df} provides high precision for error variance estimation (> 20 df). "
        f"Verify with Power & Sample Size that total N matches your minimum detectable effect."
    )


def _orthogonal_latin_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct a pair of mutually orthogonal Latin squares (MOLS) of order n (n in {3,4,5,7,8,9})."""
    if n in (3, 5, 7):
        # Prime field Z_p: A[i,j] = (i + j) mod n, B[i,j] = (i + 2j) mod n
        a = np.array([[(i + j) % n for j in range(n)] for i in range(n)], dtype=int)
        b = np.array([[(i + 2 * j) % n for j in range(n)] for i in range(n)], dtype=int)
        return a, b

    if n == 4:
        # Exact GF(2^2) multiplication with primitive polynomial x^2 + x + 1
        add4 = [[i ^ j for j in range(4)] for i in range(4)]
        mul4 = [
            [0, 0, 0, 0],
            [0, 1, 2, 3],
            [0, 2, 3, 1],
            [0, 3, 1, 2],
        ]
        a = np.array([[add4[i][j] for j in range(4)] for i in range(4)], dtype=int)
        b = np.array([[add4[mul4[2][i]][j] for j in range(4)] for i in range(4)], dtype=int)
        return a, b

    if n == 8:
        # Exact GF(2^3) with primitive polynomial x^3 + x + 1 (0b1011)
        def gf8_mul(x: int, y: int) -> int:
            res = 0
            for _ in range(3):
                if y & 1:
                    res ^= x
                hi = x & 4
                x = (x << 1) & 7
                if hi:
                    x ^= 0b011
                y >>= 1
            return res

        a = np.array([[i ^ j for j in range(8)] for i in range(8)], dtype=int)
        b = np.array([[gf8_mul(2, i) ^ j for j in range(8)] for i in range(8)], dtype=int)
        return a, b

    if n == 9:
        # Exact GF(3^2) with irreducible polynomial x^2 + 1 over GF(3) (elements encoded as 3*a + b)
        def gf9_add(u: int, v: int) -> int:
            return ((u // 3 + v // 3) % 3) * 3 + ((u % 3 + v % 3) % 3)

        def gf9_mul(u: int, v: int) -> int:
            a1, b1 = divmod(u, 3)
            a2, b2 = divmod(v, 3)
            # (a1*x + b1)(a2*x + b2) mod (x^2 + 1) = (a1*b2 + b1*a2)*x + (b1*b2 - a1*a2)
            c1 = (a1 * b2 + b1 * a2) % 3
            c0 = (b1 * b2 - a1 * a2) % 3
            return c1 * 3 + c0

        a = np.array([[gf9_add(i, j) for j in range(9)] for i in range(9)], dtype=int)
        b = np.array([[gf9_add(gf9_mul(3, i), j) for j in range(9)] for i in range(9)], dtype=int)
        return a, b

    raise ValueError(f"Orthogonal Graeco-Latin square construction not supported for order t = {n}.")


def _generate_bibd_blocks(t: int, k: int, b: int, rng: np.random.Generator) -> tuple[list[list[int]], bool, dict[str, Any]]:
    """Generate a balanced (or near-balanced optimal) incomplete block layout of b blocks of size k."""
    all_combos = list(itertools.combinations(range(t), k))
    n_combos = len(all_combos)

    # Exact symmetric/complete combination BIBD when b is a multiple of C(t, k)
    if b % n_combos == 0:
        reps = b // n_combos
        blocks = [list(c) for _ in range(reps) for c in all_combos]
        rng.shuffle(blocks)
        for blk in blocks:
            rng.shuffle(blk)
        lam = reps * math.comb(t - 2, k - 2)
        r = b * k // t
        eff = (t * (k - 1)) / (k * (t - 1))
        return blocks, True, {"replicates_per_trt": r, "concurrence_min": lam, "concurrence_max": lam, "efficiency": eff}

    # Greedy concurrence-minimizing construction (optimizes equal replication & pairwise balance)
    trt_counts = np.zeros(t, dtype=int)
    pair_counts = np.zeros((t, t), dtype=int)
    blocks: list[list[int]] = []

    for _ in range(b):
        # Score candidate blocks (use all combos if <= 300, else random sample of 200)
        candidates = all_combos if n_combos <= 300 else [tuple(sorted(rng.choice(t, size=k, replace=False).tolist())) for _ in range(200)]
        best_score = float("inf")
        best_cands: list[tuple[int, ...]] = []
        for cand in candidates:
            # Penalize uneven treatment replication heavily, then uneven pair concurrence
            tc = trt_counts[list(cand)]
            pc = [pair_counts[i, j] for i, j in itertools.combinations(cand, 2)]
            score = 100.0 * float(np.sum(tc**2 + 2 * tc)) + float(np.sum([v**2 + 2 * v for v in pc]))
            if score < best_score - 1e-9:
                best_score = score
                best_cands = [cand]
            elif abs(score - best_score) <= 1e-9:
                best_cands.append(cand)
        chosen = list(best_cands[int(rng.integers(0, len(best_cands)))])
        rng.shuffle(chosen)
        blocks.append(chosen)
        for item in chosen:
            trt_counts[item] += 1
        for i, j in itertools.combinations(chosen, 2):
            pair_counts[i, j] += 1
            pair_counts[j, i] += 1

    off = pair_counts[np.triu_indices(t, k=1)]
    c_min, c_max = int(np.min(off)), int(np.max(off))
    r_min, r_max = int(np.min(trt_counts)), int(np.max(trt_counts))
    is_exact_bibd = (c_min == c_max and r_min == r_max and c_min > 0)
    eff = (t * (k - 1)) / (k * (t - 1)) if is_exact_bibd else (t * (k - 1)) / (k * (t - 1)) * (r_min / max(r_max, 1))
    return blocks, is_exact_bibd, {
        "replicates_per_trt": r_min if r_min == r_max else f"{r_min}–{r_max}",
        "concurrence_min": c_min,
        "concurrence_max": c_max,
        "efficiency": eff,
    }


def generate_study_design(req: StudyDesignRequest) -> StudyDesignResult:
    """Build a complete pre-data experimental layout, Skeleton ANOVA (df) table, and allocation run-sheet."""
    rng = np.random.default_rng(req.seed)
    trts = req.treatments
    t = len(trts)
    notes: list[str] = []

    # =========================================================================
    # 1. Completely Randomized Design (CRD)
    # =========================================================================
    if req.design_type == "crd":
        r = req.replicates_per_treatment
        total_n = t * r
        res_df = t * (r - 1)
        pool = [trt for trt in trts for _ in range(r)]
        rng.shuffle(pool)

        alloc_cols = ["Unit_ID", "Run_Order", "Treatment", "Outcome_Placeholder"]
        alloc_rows = [[f"U{i + 1:03d}", i + 1, trt, ""] for i, trt in enumerate(pool)]

        skeleton = [
            SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=t - 1, role="treatment"),
            SkeletonAnovaRow(source="Residual Error", df_formula="t(r − 1)", df=res_df, role="error"),
            SkeletonAnovaRow(source="Total", df_formula="tr − 1", df=total_n - 1, role="total"),
        ]
        notes.append(_mead_df_note(res_df, "CRD"))
        notes.append(
            "Consider RCBD if any nuisance variable (litter, cage, batch, or session) could explain ≥ 15% of outcome variance."
        )
        kpis = [
            StudyDesignKpi(label="Total Units (N)", value=f"{total_n:,}", sub=f"{t} treatments × {r} replicates"),
            StudyDesignKpi(label="Residual Error df", value=str(res_df), sub="Mead target: 10–20 df"),
            StudyDesignKpi(label="Randomization", value="Unrestricted", sub=f"Seed = {req.seed}"),
            StudyDesignKpi(label="Blocking Efficiency", value="1.00× (Baseline)", sub="Unblocked CRD"),
        ]
        narrative = (
            f"A completely randomized design (CRD) was generated across t = {t} treatment groups "
            f"({', '.join(trts)}) with r = {r} replicates per group (total N = {total_n}, residual error df = {res_df}). "
            f"Experimental units were assigned to treatments via unrestricted randomization (PRNG seed = {req.seed})."
        )
        return StudyDesignResult(
            design_type="crd",
            design_label="Completely Randomized Design (CRD)",
            seed=req.seed,
            num_treatments=t,
            total_units=total_n,
            residual_df=res_df,
            expected_relative_efficiency=1.0,
            kpis=kpis,
            skeleton_anova=skeleton,
            allocation_columns=alloc_cols,
            allocation_rows=alloc_rows,
            notes=notes,
            narrative=narrative,
        )

    # =========================================================================
    # 2. Randomized Complete Block Design (RCBD)
    # =========================================================================
    if req.design_type == "rcbd":
        b = req.num_blocks
        m = req.cell_replicates
        total_n = b * t * m
        blk_lbl = req.block_label
        df_blk = b - 1
        df_trt = t - 1

        if m == 1:
            res_df = (b - 1) * (t - 1)
            skeleton = [
                SkeletonAnovaRow(source=f"{blk_lbl} (Blocking Factor)", df_formula="b − 1", df=df_blk, role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=df_trt, role="treatment"),
                SkeletonAnovaRow(source="Residual Error", df_formula="(b − 1)(t − 1)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="bt − 1", df=total_n - 1, role="total"),
            ]
        else:
            df_int = (b - 1) * (t - 1)
            res_df = b * t * (m - 1)
            skeleton = [
                SkeletonAnovaRow(source=f"{blk_lbl} (Blocking Factor)", df_formula="b − 1", df=df_blk, role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=df_trt, role="treatment"),
                SkeletonAnovaRow(source=f"{blk_lbl} × Treatments", df_formula="(b − 1)(t − 1)", df=df_int, role="interaction"),
                SkeletonAnovaRow(source="Residual Error", df_formula="bt(m − 1)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="btm − 1", df=total_n - 1, role="total"),
            ]

        df_crd = total_n - t
        exp_re = _fisher_expected_re(req.expected_block_rho, res_df, df_crd)
        equiv_crd_n = int(math.ceil(total_n * exp_re))
        saved_pct = max(0.0, (1.0 - 1.0 / exp_re) * 100.0)

        alloc_cols = ["Unit_ID", blk_lbl, "Within_Block_Order", "Treatment", "Outcome_Placeholder"]
        alloc_rows: list[list[Any]] = []
        uid = 1
        for bi in range(1, b + 1):
            blk_name = f"{blk_lbl}_{bi:02d}"
            cell_pool = [trt for trt in trts for _ in range(m)]
            rng.shuffle(cell_pool)
            for pos, trt in enumerate(cell_pool, start=1):
                alloc_rows.append([f"U{uid:03d}", blk_name, pos, trt, ""])
                uid += 1

        notes.append(_mead_df_note(res_df, "RCBD"))
        notes.append(
            f"Analyze guidance: Enter '{blk_lbl}' as an additive Blocking Factor in Analyze → ANOVA / ANCOVA "
            f"(or as Cluster ID in MixedLM) so it partitions nuisance variance without saturating residual df."
        )
        kpis = [
            StudyDesignKpi(label="Total Units (N)", value=f"{total_n:,}", sub=f"{b} blocks × {t} trts" + (f" × {m}/cell" if m > 1 else "")),
            StudyDesignKpi(label="Residual Error df", value=str(res_df), sub=f"Blocks df = {df_blk}, Trt df = {df_trt}"),
            StudyDesignKpi(label="Expected Relative Eff.", value=f"{exp_re:.2f}×", sub=f"At ρ_block = {req.expected_block_rho:.2f} (~{saved_pct:.0f}% N saved)"),
            StudyDesignKpi(label="Equivalent CRD N", value=f"{equiv_crd_n:,}", sub=f"Restricted within {blk_lbl} · Seed {req.seed}"),
        ]
        narrative = (
            f"A randomized complete block design (RCBD) was constructed with t = {t} treatments ({', '.join(trts)}) "
            f"across b = {b} complete blocks of '{blk_lbl}'"
            f"{(f' ({m} replicates per cell)') if m > 1 else ''} (total N = {total_n}, residual error df = {res_df}). "
            f"Treatments were randomly allocated independently within each block (restricted randomization, seed = {req.seed}). "
            f"Assuming '{blk_lbl}' accounts for {req.expected_block_rho * 100:.0f}% of error variance, the expected Fisher "
            f"relative efficiency is RE = {exp_re:.2f}× relative to an unblocked CRD (equivalent precision to N ≈ {equiv_crd_n})."
        )
        return StudyDesignResult(
            design_type="rcbd",
            design_label="Randomized Complete Block Design (RCBD)",
            seed=req.seed,
            num_treatments=t,
            total_units=total_n,
            residual_df=res_df,
            expected_relative_efficiency=round(exp_re, 3),
            kpis=kpis,
            skeleton_anova=skeleton,
            allocation_columns=alloc_cols,
            allocation_rows=alloc_rows,
            notes=notes,
            narrative=narrative,
        )

    # =========================================================================
    # 3. Latin Square / Replicated Latin Square
    # =========================================================================
    if req.design_type == "latin_square":
        s = req.num_squares
        total_n = s * t * t
        r_lbl = req.row_block_label
        c_lbl = req.col_block_label

        if s == 1:
            res_df = (t - 1) * (t - 2)
            skeleton = [
                SkeletonAnovaRow(source=f"{r_lbl} (Row Block)", df_formula="t − 1", df=t - 1, role="blocking"),
                SkeletonAnovaRow(source=f"{c_lbl} (Col Block)", df_formula="t − 1", df=t - 1, role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=t - 1, role="treatment"),
                SkeletonAnovaRow(source="Residual Error", df_formula="(t − 1)(t − 2)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="t² − 1", df=total_n - 1, role="total"),
            ]
        else:
            res_df = (t - 1) * (s * t - s - 1)
            skeleton = [
                SkeletonAnovaRow(source="Squares (Replicates)", df_formula="s − 1", df=s - 1, role="blocking"),
                SkeletonAnovaRow(source=f"{r_lbl} (within Squares)", df_formula="s(t − 1)", df=s * (t - 1), role="blocking"),
                SkeletonAnovaRow(source=f"{c_lbl} (within Squares)", df_formula="s(t − 1)", df=s * (t - 1), role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=t - 1, role="treatment"),
                SkeletonAnovaRow(source="Residual Error", df_formula="(t − 1)(st − s − 1)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="st² − 1", df=total_n - 1, role="total"),
            ]

        base = np.array([[(i + j) % t for j in range(t)] for i in range(t)], dtype=int)
        matrices: list[MatrixPreview] = []
        alloc_cols = ["Unit_ID", "Square", r_lbl, c_lbl, "Treatment", "Outcome_Placeholder"]
        alloc_rows = []
        uid = 1

        for sq in range(1, s + 1):
            row_perm = rng.permutation(t)
            col_perm = rng.permutation(t)
            sym_perm = rng.permutation(t)
            sq_mat = sym_perm[base[np.ix_(row_perm, col_perm)]]

            col_hdrs = [f"{c_lbl}_{j + 1}" for j in range(t)]
            m_rows: list[list[str]] = []
            for i in range(t):
                r_name = f"{r_lbl}_{i + 1}" if s == 1 else f"S{sq}_{r_lbl}_{i + 1}"
                row_display = [r_name]
                for j in range(t):
                    c_name = f"{c_lbl}_{j + 1}" if s == 1 else f"S{sq}_{c_lbl}_{j + 1}"
                    trt_name = trts[int(sq_mat[i, j])]
                    row_display.append(trt_name)
                    alloc_rows.append([f"U{uid:03d}", f"Square_{sq}", r_name, c_name, trt_name, ""])
                    uid += 1
                m_rows.append(row_display)
            matrices.append(
                MatrixPreview(
                    title=f"Latin Square {sq} ({t}×{t})" if s > 1 else f"Randomized {t}×{t} Latin Square",
                    row_header=r_lbl,
                    col_headers=col_hdrs,
                    rows=m_rows,
                )
            )

        df_crd = total_n - t
        exp_re = _fisher_expected_re(req.expected_block_rho, res_df, df_crd)
        notes.append(_mead_df_note(res_df, "Latin Square"))
        notes.append(
            f"Analyze guidance: Enter '{r_lbl}' and '{c_lbl}' (plus 'Square' if s > 1) as additive Blocking Factors "
            f"in Analyze → ANOVA / ANCOVA. Assumes negligible Row × Col × Treatment interaction."
        )
        kpis = [
            StudyDesignKpi(label="Total Units (N)", value=f"{total_n:,}", sub=f"{s} square(s) × {t}×{t}"),
            StudyDesignKpi(label="Residual Error df", value=str(res_df), sub=f"Controls {r_lbl} & {c_lbl}"),
            StudyDesignKpi(label="Expected Relative Eff.", value=f"{exp_re:.2f}×", sub=f"At ρ_block = {req.expected_block_rho:.2f}"),
            StudyDesignKpi(label="Replicates / Trt", value=str(s * t), sub=f"Seed = {req.seed}"),
        ]
        narrative = (
            f"A {'replicated ' if s > 1 else ''}{t}×{t} Latin square design ({s} square(s), total N = {total_n}, "
            f"residual error df = {res_df}) was generated to simultaneously control two orthogonal nuisance factors "
            f"('{r_lbl}' and '{c_lbl}'). Every treatment ({', '.join(trts)}) occurs exactly once in every row and column "
            f"(randomly permuted rows, columns, and symbols; seed = {req.seed})."
        )
        return StudyDesignResult(
            design_type="latin_square",
            design_label=f"{'Replicated ' if s > 1 else ''}Latin Square Design ({t}×{t})",
            seed=req.seed,
            num_treatments=t,
            total_units=total_n,
            residual_df=res_df,
            expected_relative_efficiency=round(exp_re, 3),
            kpis=kpis,
            skeleton_anova=skeleton,
            matrices=matrices,
            allocation_columns=alloc_cols,
            allocation_rows=alloc_rows,
            notes=notes,
            narrative=narrative,
        )

    # =========================================================================
    # 4. Graeco-Latin Square (3 simultaneous nuisance factors)
    # =========================================================================
    if req.design_type == "graeco_latin":
        s = req.num_squares
        total_n = s * t * t
        r_lbl = req.row_block_label
        c_lbl = req.col_block_label
        f3_lbl = req.third_block_label
        greek = ["α", "β", "γ", "δ", "ε", "ζ", "η", "θ", "ι"][:t]

        if s == 1:
            res_df = (t - 1) * (t - 3)
            skeleton = [
                SkeletonAnovaRow(source=f"{r_lbl} (Row Block)", df_formula="t − 1", df=t - 1, role="blocking"),
                SkeletonAnovaRow(source=f"{c_lbl} (Col Block)", df_formula="t − 1", df=t - 1, role="blocking"),
                SkeletonAnovaRow(source=f"{f3_lbl} (3rd Block)", df_formula="t − 1", df=t - 1, role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=t - 1, role="treatment"),
                SkeletonAnovaRow(source="Residual Error", df_formula="(t − 1)(t − 3)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="t² − 1", df=total_n - 1, role="total"),
            ]
        else:
            res_df = (t - 1) * (s * t - 2 * s - 1)
            skeleton = [
                SkeletonAnovaRow(source="Squares (Replicates)", df_formula="s − 1", df=s - 1, role="blocking"),
                SkeletonAnovaRow(source=f"{r_lbl} (within Squares)", df_formula="s(t − 1)", df=s * (t - 1), role="blocking"),
                SkeletonAnovaRow(source=f"{c_lbl} (within Squares)", df_formula="s(t − 1)", df=s * (t - 1), role="blocking"),
                SkeletonAnovaRow(source=f"{f3_lbl} (within Squares)", df_formula="s(t − 1)", df=s * (t - 1), role="blocking"),
                SkeletonAnovaRow(source="Treatments", df_formula="t − 1", df=t - 1, role="treatment"),
                SkeletonAnovaRow(source="Residual Error", df_formula="(t − 1)(st − 2s − 1)", df=res_df, role="error"),
                SkeletonAnovaRow(source="Total", df_formula="st² − 1", df=total_n - 1, role="total"),
            ]

        base_a, base_b = _orthogonal_latin_pair(t)
        matrices = []
        alloc_cols = ["Unit_ID", "Square", r_lbl, c_lbl, f3_lbl, "Treatment", "Outcome_Placeholder"]
        alloc_rows = []
        uid = 1

        for sq in range(1, s + 1):
            row_perm = rng.permutation(t)
            col_perm = rng.permutation(t)
            sym_a = rng.permutation(t)
            sym_b = rng.permutation(t)
            mat_a = sym_a[base_a[np.ix_(row_perm, col_perm)]]
            mat_b = sym_b[base_b[np.ix_(row_perm, col_perm)]]

            col_hdrs = [f"{c_lbl}_{j + 1}" for j in range(t)]
            m_rows = []
            for i in range(t):
                r_name = f"{r_lbl}_{i + 1}" if s == 1 else f"S{sq}_{r_lbl}_{i + 1}"
                row_display = [r_name]
                for j in range(t):
                    c_name = f"{c_lbl}_{j + 1}" if s == 1 else f"S{sq}_{c_lbl}_{j + 1}"
                    trt_name = trts[int(mat_a[i, j])]
                    f3_name = f"{f3_lbl}_{greek[int(mat_b[i, j])]}" if s == 1 else f"S{sq}_{f3_lbl}_{greek[int(mat_b[i, j])]}"
                    row_display.append(f"{trt_name} ({greek[int(mat_b[i, j])]})")
                    alloc_rows.append([f"U{uid:03d}", f"Square_{sq}", r_name, c_name, f3_name, trt_name, ""])
                    uid += 1
                m_rows.append(row_display)
            matrices.append(
                MatrixPreview(
                    title=f"Graeco-Latin Square {sq} ({t}×{t})" if s > 1 else f"Randomized {t}×{t} Graeco-Latin Square",
                    row_header=r_lbl,
                    col_headers=col_hdrs,
                    rows=m_rows,
                )
            )

        if res_df == 0:
            notes.append(
                "Critical: A single 3×3 Graeco-Latin Square has 0 residual degrees of freedom (saturated)! "
                "Increase 'Number of Squares' to at least 2 (or use t ≥ 4 treatments) to estimate residual error."
            )
        else:
            notes.append(_mead_df_note(res_df, "Graeco-Latin Square"))
        exp_re = _fisher_expected_re(req.expected_block_rho, res_df, total_n - t) if res_df > 0 else 1.0
        kpis = [
            StudyDesignKpi(label="Total Units (N)", value=f"{total_n:,}", sub=f"{s} square(s) × {t}×{t}"),
            StudyDesignKpi(label="Residual Error df", value=str(res_df), sub=f"Controls {r_lbl}, {c_lbl}, {f3_lbl}"),
            StudyDesignKpi(label="Expected Relative Eff.", value=f"{exp_re:.2f}×" if res_df > 0 else "Saturated", sub=f"At ρ_block = {req.expected_block_rho:.2f}"),
            StudyDesignKpi(label="Orthogonal Pairs", value=f"{t * t} / sq", sub=f"Seed = {req.seed}"),
        ]
        narrative = (
            f"A {'replicated ' if s > 1 else ''}{t}×{t} Graeco-Latin square design ({s} square(s), total N = {total_n}, "
            f"residual error df = {res_df}) was constructed via mutually orthogonal Latin squares to control three "
            f"nuisance factors simultaneously ('{r_lbl}', '{c_lbl}', and '{f3_lbl}'; seed = {req.seed})."
        )
        return StudyDesignResult(
            design_type="graeco_latin",
            design_label=f"{'Replicated ' if s > 1 else ''}Graeco-Latin Square Design ({t}×{t})",
            seed=req.seed,
            num_treatments=t,
            total_units=total_n,
            residual_df=res_df,
            expected_relative_efficiency=round(exp_re, 3) if res_df > 0 else None,
            kpis=kpis,
            skeleton_anova=skeleton,
            matrices=matrices,
            allocation_columns=alloc_cols,
            allocation_rows=alloc_rows,
            notes=notes,
            narrative=narrative,
        )

    # =========================================================================
    # 5. Balanced Incomplete Block Design (BIBD)
    # =========================================================================
    k = req.block_size
    n_combos = math.comb(t, k)
    if req.auto_bibd_blocks and n_combos <= 36:
        b = n_combos
    else:
        b = req.num_blocks
    if b * k - b - t + 1 < 1:
        raise ValueError(
            f"Too few blocks (b = {b}) for t = {t} treatments and block size k = {k}; "
            f"intra-block error df would be < 1."
        )

    blocks, is_exact_bibd, bibd_stats = _generate_bibd_blocks(t, k, b, rng)
    total_n = b * k
    res_df = total_n - b - t + 1
    blk_lbl = req.block_label
    eff_factor = float(bibd_stats["efficiency"])

    skeleton = [
        SkeletonAnovaRow(source=f"{blk_lbl} (Unadjusted)", df_formula="b − 1", df=b - 1, role="blocking"),
        SkeletonAnovaRow(source="Treatments (Adj. for Blocks)", df_formula="t − 1", df=t - 1, role="treatment"),
        SkeletonAnovaRow(source="Intra-Block Error", df_formula="bk − b − t + 1", df=res_df, role="error"),
        SkeletonAnovaRow(source="Total", df_formula="bk − 1", df=total_n - 1, role="total"),
    ]

    alloc_cols = ["Unit_ID", blk_lbl, "Position_In_Block", "Treatment", "Outcome_Placeholder"]
    alloc_rows = []
    uid = 1
    for bi, blk_indices in enumerate(blocks, start=1):
        blk_name = f"{blk_lbl}_{bi:02d}"
        for pos, ti in enumerate(blk_indices, start=1):
            alloc_rows.append([f"U{uid:03d}", blk_name, pos, trts[ti], ""])
            uid += 1

    notes.append(_mead_df_note(res_df, "Incomplete Block Design"))
    if is_exact_bibd:
        notes.append(
            f"Exact Balanced Incomplete Block Design (BIBD): every pair of treatments concurs together in "
            f"λ = {bibd_stats['concurrence_min']} block(s), with BIBD efficiency factor E = {eff_factor:.3f}."
        )
    else:
        notes.append(
            f"Near-balanced Incomplete Block Design (pair concurrences λ = {bibd_stats['concurrence_min']}–{bibd_stats['concurrence_max']}). "
            f"For exact pairwise balance (BIBD), use b = {n_combos} blocks (or a multiple of {n_combos})."
        )
    notes.append(
        f"Analyze guidance: Because blocks are incomplete, analyze using Type III sums of squares (Analyze → ANOVA "
        f"with '{blk_lbl}' as additive Blocking Factor) or Linear Mixed-Effects (MixedLM with '{blk_lbl}' as random intercept) "
        f"to recover inter-block information."
    )

    kpis = [
        StudyDesignKpi(label="Total Units (N)", value=f"{total_n:,}", sub=f"{b} blocks × k={k} units/block"),
        StudyDesignKpi(label="Intra-Block Error df", value=str(res_df), sub=f"Blocks df={b - 1}, Trt df={t - 1}"),
        StudyDesignKpi(label="BIBD Efficiency (E)", value=f"{eff_factor:.3f}", sub="Exact BIBD" if is_exact_bibd else "Near-balanced IBD"),
        StudyDesignKpi(label="Reps / Trt (r)", value=str(bibd_stats["replicates_per_trt"]), sub=f"λ = {bibd_stats['concurrence_min']}–{bibd_stats['concurrence_max']} · Seed {req.seed}"),
    ]
    narrative = (
        f"A {'balanced' if is_exact_bibd else 'near-balanced'} incomplete block design was constructed for "
        f"t = {t} treatments ({', '.join(trts)}) with block size k = {k} across b = {b} blocks of '{blk_lbl}' "
        f"(total N = {total_n}, r = {bibd_stats['replicates_per_trt']} replicates/treatment, intra-block error df = {res_df}, "
        f"efficiency factor E = {eff_factor:.3f}; seed = {req.seed})."
    )
    return StudyDesignResult(
        design_type="bibd",
        design_label="Balanced Incomplete Block Design (BIBD)" if is_exact_bibd else "Incomplete Block Design (Near-Balanced)",
        seed=req.seed,
        num_treatments=t,
        total_units=total_n,
        residual_df=res_df,
        bibd_efficiency_factor=round(eff_factor, 4),
        kpis=kpis,
        skeleton_anova=skeleton,
        allocation_columns=alloc_cols,
        allocation_rows=alloc_rows,
        notes=notes,
        narrative=narrative,
    )


def export_allocation_csv(result: StudyDesignResult) -> bytes:
    """Serialize the restricted randomization allocation run-sheet to UTF-8 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(result.allocation_columns)
    writer.writerows(result.allocation_rows)
    return buf.getvalue().encode("utf-8")


def export_allocation_xlsx(result: StudyDesignResult) -> bytes:
    """Serialize the allocation run-sheet + Skeleton ANOVA table to a multi-sheet Excel workbook."""
    buf = io.BytesIO()
    alloc_df = pd.DataFrame(result.allocation_rows, columns=result.allocation_columns)
    skel_df = pd.DataFrame(
        [
            {"Source of Variation": r.source, "df Formula": r.df_formula, "Expected df": r.df, "Role": r.role}
            for r in result.skeleton_anova
        ]
    )
    meta_df = pd.DataFrame(
        [
            {"Field": "Design", "Value": result.design_label},
            {"Field": "Randomization Seed", "Value": result.seed},
            {"Field": "Total Units (N)", "Value": result.total_units},
            {"Field": "Residual Error df", "Value": result.residual_df},
            {"Field": "Expected Relative Efficiency", "Value": result.expected_relative_efficiency or result.bibd_efficiency_factor or "—"},
            {"Field": "Draft Methods Paragraph", "Value": result.narrative},
        ]
    )
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        alloc_df.to_excel(writer, sheet_name="Allocation_Plan", index=False)
        skel_df.to_excel(writer, sheet_name="Skeleton_ANOVA", index=False)
        meta_df.to_excel(writer, sheet_name="Design_Summary", index=False)
    return buf.getvalue()
