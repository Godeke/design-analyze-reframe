"""Psychometrics & Dimension Reduction: Exploratory Factor Analysis (PAF) & PCA with Varimax rotation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dar.engine.analyze._helpers import coerce_numeric, fmt_num, fmt_p, require_columns
from dar.engine.analyze.datasets import StoredDataset
from dar.engine.analyze.models import (
    AnalysisResult,
    AnalyzeRequest,
    AssumptionCheck,
    KpiMetric,
    ResultTable,
)


def _varimax_kaiser(loadings: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Kaiser-normalized orthogonal Varimax rotation via SVD iterations."""
    p, k = loadings.shape
    if k < 2:
        return loadings.copy()
    row_norms = np.sqrt(np.sum(loadings**2, axis=1, keepdims=True))
    row_norms = np.where(row_norms > 1e-12, row_norms, 1.0)
    normed = loadings / row_norms

    rot = np.eye(k)
    prev_d = 0.0
    for _ in range(max_iter):
        lam = normed @ rot
        u, s, vt = np.linalg.svd(
            normed.T @ (lam**3 - (1.0 / p) * lam @ np.diag(np.sum(lam**2, axis=0))),
            full_matrices=False,
        )
        rot = u @ vt
        d = float(np.sum(s))
        if abs(d - prev_d) < tol:
            break
        prev_d = d

    rotated = (normed @ rot) * row_norms
    # Flip each factor's sign so its largest-magnitude loading is positive
    for j in range(k):
        if rotated[int(np.argmax(np.abs(rotated[:, j]))), j] < 0:
            rotated[:, j] *= -1.0
    # Order factors by descending sum of squared loadings
    order = np.argsort(-np.sum(rotated**2, axis=0))
    return rotated[:, order]


def _kmo_and_bartlett(corr: np.ndarray, n: int) -> tuple[float, float, int, float]:
    """Compute overall KMO sampling adequacy and Bartlett's test of sphericity."""
    p = corr.shape[0]
    try:
        inv_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv_corr = np.linalg.pinv(corr)

    # Partial correlation matrix P_ij = -inv_ij / sqrt(inv_ii * inv_jj)
    d = np.sqrt(np.maximum(np.diag(inv_corr), 1e-12))
    partial = -inv_corr / np.outer(d, d)
    np.fill_diagonal(partial, 0.0)
    corr_off = corr.copy()
    np.fill_diagonal(corr_off, 0.0)

    r2_sum = float(np.sum(corr_off**2))
    p2_sum = float(np.sum(partial**2))
    kmo = r2_sum / (r2_sum + p2_sum) if (r2_sum + p2_sum) > 0 else float("nan")

    det_r = float(np.linalg.det(corr))
    df_b = int(p * (p - 1) // 2)
    if det_r > 0 and n > (2 * p + 5) / 6.0 + 1:
        chi2_b = -(n - 1.0 - (2.0 * p + 5.0) / 6.0) * math.log(det_r)
        p_b = float(stats.chi2.sf(max(chi2_b, 0.0), df_b))
    else:
        chi2_b, p_b = float("nan"), float("nan")
    return kmo, chi2_b, df_b, p_b


def run_efa_pca(ds: StoredDataset, req: AnalyzeRequest) -> AnalysisResult:
    """Run Exploratory Factor Analysis (Principal Axis Factoring) or Principal Component Analysis."""
    items = list(dict.fromkeys(req.items or req.outcomes or req.predictors))
    if len(items) < 3:
        raise ValueError("Factor Analysis / PCA requires at least 3 numeric variables.")
    require_columns(ds.df, items)

    sub = pd.DataFrame({c: coerce_numeric(ds.df[c], c) for c in items}).dropna()
    n_used = len(sub)
    p = len(items)
    if n_used <= p + 1:
        raise ValueError(f"Insufficient complete cases ({n_used}) for {p} variables (need at least {p + 2}).")

    mat = sub.to_numpy(dtype=float)
    stds = np.std(mat, axis=0, ddof=1)
    if np.any(stds <= 0):
        zero_cols = [items[i] for i, s in enumerate(stds) if s <= 0]
        raise ValueError(f"Constant column(s) cannot be factored: {', '.join(zero_cols)}")

    corr = np.corrcoef(mat, rowvar=False)
    eigvals_raw, eigvecs_raw = np.linalg.eigh(corr)
    order = np.argsort(-eigvals_raw)
    eigvals = np.maximum(eigvals_raw[order], 0.0)
    eigvecs = eigvecs_raw[:, order]

    kmo, chi2_b, df_b, p_b = _kmo_and_bartlett(corr, n_used)

    # Determine number of factors (explicit or Kaiser criterion lambda > 1)
    kaiser_k = max(1, int(np.sum(eigvals > 1.0)))
    n_fac = min(req.n_factors if req.n_factors is not None else kaiser_k, p - 1 if req.extraction == "efa" else p)
    n_fac = max(1, n_fac)

    if req.extraction == "pca":
        loadings = eigvecs[:, :n_fac] * np.sqrt(eigvals[:n_fac])
        method_label = "Principal Component Analysis (PCA)"
        fac_prefix = "PC"
    else:
        # Principal Axis Factoring (PAF) initialized from Squared Multiple Correlations (SMC)
        try:
            inv_r = np.linalg.inv(corr)
            smc = np.clip(1.0 - 1.0 / np.maximum(np.diag(inv_r), 1e-6), 0.05, 0.999)
        except np.linalg.LinAlgError:
            smc = np.max(np.abs(corr - np.eye(p)), axis=1)
        comm = smc.copy()
        loadings = np.zeros((p, n_fac), dtype=float)
        for _ in range(40):
            reduced = corr.copy()
            np.fill_diagonal(reduced, comm)
            ev, evec = np.linalg.eigh(reduced)
            ord_i = np.argsort(-ev)
            ev_top = np.maximum(ev[ord_i[:n_fac]], 0.0)
            loadings = evec[:, ord_i[:n_fac]] * np.sqrt(ev_top)
            new_comm = np.clip(np.sum(loadings**2, axis=1), 0.0, 0.9999)
            if np.max(np.abs(new_comm - comm)) < 1e-5:
                comm = new_comm
                break
            comm = new_comm
        method_label = "Exploratory Factor Analysis (Principal Axis Factoring)"
        fac_prefix = "Factor"

    # Flip unrotated sign conventions cleanly
    for j in range(n_fac):
        if loadings[int(np.argmax(np.abs(loadings[:, j]))), j] < 0:
            loadings[:, j] *= -1.0

    rot_label = "Unrotated"
    if req.rotation == "varimax" and n_fac >= 2:
        loadings = _varimax_kaiser(loadings)
        rot_label = "Varimax (Orthogonal)"

    ss_loadings = np.sum(loadings**2, axis=0)
    communalities = np.sum(loadings**2, axis=1)
    uniquenesses = np.maximum(1.0 - communalities, 0.0)
    total_var_pct = float(np.sum(ss_loadings) / p * 100.0)

    # Table 1: Eigenvalues & Variance Explained
    eig_rows: list[list[Any]] = []
    cum_init = 0.0
    cum_ext = 0.0
    for idx in range(p):
        ev = float(eigvals[idx])
        pct = ev / p * 100.0
        cum_init += pct
        if idx < n_fac:
            ss_j = float(ss_loadings[idx])
            pct_ext = ss_j / p * 100.0
            cum_ext += pct_ext
            eig_rows.append(
                [
                    f"{fac_prefix} {idx + 1}",
                    fmt_num(ev, 3),
                    f"{pct:.1f}%",
                    f"{cum_init:.1f}%",
                    fmt_num(ss_j, 3),
                    f"{pct_ext:.1f}%",
                    f"{cum_ext:.1f}%",
                ]
            )
        else:
            eig_rows.append([f"Component {idx + 1}", fmt_num(ev, 3), f"{pct:.1f}%", f"{cum_init:.1f}%", "—", "—", "—"])

    # Table 2: Factor / Component Loadings
    fac_names = [f"{fac_prefix} {j + 1}" for j in range(n_fac)]
    load_rows: list[list[Any]] = []
    for i, col in enumerate(items):
        row = [col] + [fmt_num(float(loadings[i, j]), 3) for j in range(n_fac)] + [fmt_num(float(communalities[i]), 3), fmt_num(float(uniquenesses[i]), 3)]
        load_rows.append(row)

    kmo_label = (
        "Marvelous (≥ .90)" if kmo >= 0.90 else (
            "Meritorious (.80–.89)" if kmo >= 0.80 else (
                "Middling (.70–.79)" if kmo >= 0.70 else (
                    "Mediocre (.60–.69)" if kmo >= 0.60 else "Unacceptable (< .60)"
                )
            )
        )
    ) if math.isfinite(kmo) else "Undefined"

    assumptions = [
        AssumptionCheck(
            name="Kaiser–Meyer–Olkin (KMO) Sampling Adequacy",
            statistic=f"KMO = {fmt_num(kmo, 3)}",
            status="ok" if (math.isfinite(kmo) and kmo >= 0.60) else "warning",
            detail=f"Adequacy rating: {kmo_label}. Values ≥ 0.60 indicate sufficient shared variance for factor analysis.",
        ),
        AssumptionCheck(
            name="Bartlett's Test of Sphericity",
            statistic=f"χ²({df_b}) = {fmt_num(chi2_b, 2)}",
            p_value=p_b if math.isfinite(p_b) else None,
            status="ok" if (math.isfinite(p_b) and p_b < 0.05) else "warning",
            detail=(
                "Correlation matrix differs significantly from an identity matrix (suitable for factoring)."
                if (math.isfinite(p_b) and p_b < 0.05)
                else "Sphericity test was not significant; variables may be too weakly correlated to factor."
            ),
        ),
    ]

    tables = [
        ResultTable(
            title=f"Total Variance Explained ({method_label})",
            columns=["Component / Factor", "Initial λ", "% Var", "Cum. %", "Extracted SS", "Ext. % Var", "Ext. Cum. %"],
            rows=eig_rows,
            align=["left"] + ["right"] * 6,
            note=f"Retained {n_fac} factor(s) ({'user-specified' if req.n_factors else 'Kaiser criterion λ > 1'}); rotation: {rot_label}.",
        ),
        ResultTable(
            title=f"Factor Loadings Matrix ({rot_label})",
            columns=["Variable", *fac_names, "h² (Comm.)", "u² (Uniq.)"],
            rows=load_rows,
            align=["left"] + ["right"] * (n_fac + 2),
            note="Substantive loadings are typically interpreted at |loading| ≥ 0.40.",
        ),
    ]
    kpis = [
        KpiMetric(label="Retained Factors", value=str(n_fac), sub=f"Kaiser λ > 1 suggests {kaiser_k}"),
        KpiMetric(label="Variance Explained", value=f"{total_var_pct:.1f}%", sub=f"{rot_label} · {p} items"),
        KpiMetric(label="KMO Adequacy", value=fmt_num(kmo, 3), sub=kmo_label),
        KpiMetric(label="Bartlett's p", value=fmt_p(p_b), sub=f"χ²({df_b}) = {fmt_num(chi2_b, 1)} · N = {n_used}"),
    ]
    narrative = (
        f"A {method_label} with {rot_label.lower()} rotation was conducted across {p} items (N = {n_used}). "
        f"Sampling adequacy was verified by KMO = {fmt_num(kmo, 3)} and Bartlett's test of sphericity, "
        f"χ²({df_b}) = {fmt_num(chi2_b, 2)}, p {('= ' + fmt_p(p_b)) if math.isfinite(p_b) and p_b >= 0.001 else fmt_p(p_b)}. "
        f"Retaining {n_fac} factor(s) accounted for {total_var_pct:.1f}% of the total variance."
    )
    return AnalysisResult(
        analysis_type="efa_pca",
        analysis_label=f"{'PCA' if req.extraction == 'pca' else 'EFA (PAF)'} — {rot_label}",
        category="standard",
        dataset_name=ds.name,
        n_used=n_used,
        n_dropped=len(ds.df) - n_used,
        kpis=kpis,
        tables=tables,
        assumptions=assumptions,
        narrative=narrative,
        plot_data={
            "type": "scree",
            "title": f"Scree Plot ({method_label}, N = {n_used})",
            "eigenvalues": [round(float(e), 4) for e in eigvals],
        },
        diagnostic_plot_data={
            "type": "heatmap",
            "title": f"Factor Loadings Heatmap ({rot_label})",
            "x_labels": fac_names,
            "y_labels": items,
            "matrix": [[round(float(loadings[i, j]), 3) for j in range(n_fac)] for i in range(p)],
        },
    )
