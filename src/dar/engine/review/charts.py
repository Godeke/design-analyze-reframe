"""Publication-grade Matplotlib figures for academic reporting (SVG and 300-DPI PNG)."""

from __future__ import annotations

import io
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dar.engine.design.models import PowerResult  # noqa: E402

# Colorblind-safe palettes
PALETTES: dict[str, dict[str, object]] = {
    "academic": {
        "primary": "#1B4F72",
        "accent": "#B91C1C",
        "series": ["#1B4F72", "#0E7490", "#B45309", "#6D28D9", "#047857", "#64748B"],
        "bench": ["#64748B", "#0E7490", "#B45309", "#6D28D9"],
        "cmap": "RdBu_r",
    },
    "viridis": {
        "primary": "#2A788E",
        "accent": "#440154",
        "series": ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725", "#2A788E"],
        "bench": ["#440154", "#3B528B", "#21918C", "#5EC962"],
        "cmap": "viridis",
    },
    "grayscale": {
        "primary": "#111827",
        "accent": "#374151",
        "series": ["#111827", "#4B5563", "#9CA3AF", "#D1D5DB", "#374151", "#6B7280"],
        "bench": ["#4B5563", "#6B7280", "#9CA3AF", "#1F2937"],
        "cmap": "Greys",
    },
}

PRIMARY_COLOR = "#1B4F72"
BENCHMARK_COLORS = ["#64748B", "#0E7490", "#B45309", "#6D28D9"]
BENCHMARK_STYLES = ["--", "-.", ":"]


def _get_palette(name: str) -> dict[str, object]:
    return PALETTES.get(name, PALETTES["academic"])


def render_power_curve(
    result: PowerResult,
    fmt: Literal["svg", "png"] = "svg",
    dpi: int = 300,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    palette: str = "academic",
    width: float | None = None,
    height: float | None = None,
) -> bytes:
    """Render a clean, journal-ready Power vs. Sample Size curve."""
    pal = _get_palette(palette)
    primary_color = str(pal["primary"])
    accent_color = str(pal["accent"])
    bench_colors = list(pal["bench"])  # type: ignore[arg-type]

    fig_w = float(np.clip(width, 4.0, 14.0)) if width else 7.2
    fig_h = float(np.clip(height, 2.8, 12.0)) if height else 4.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi if fmt == "png" else 120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bench_idx = 0
    for series in result.curves:
        xs = [pt.n for pt in series.points]
        ys = [pt.power for pt in series.points]
        if not xs:
            continue
        if series.is_primary:
            ax.plot(
                xs,
                ys,
                label=series.label,
                color=primary_color,
                linewidth=2.4,
                zorder=4,
            )
        else:
            color = bench_colors[bench_idx % len(bench_colors)]
            style = BENCHMARK_STYLES[bench_idx % len(BENCHMARK_STYLES)]
            bench_idx += 1
            ax.plot(
                xs,
                ys,
                label=series.label,
                color=color,
                linestyle=style,
                linewidth=1.45,
                alpha=0.82,
                zorder=2,
            )

    # Reference power thresholds (0.80 and 0.90)
    for thresh, txt in ((0.80, "0.80"), (0.90, "0.90")):
        ax.axhline(thresh, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        ax.text(
            0.012,
            thresh + 0.012,
            f"Power = {txt}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=8.0,
            color="#64748B",
            bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=5,
        )

    # Highlight solved / evaluated operating point
    ax.scatter(
        [result.total_n],
        [result.achieved_power],
        color=accent_color,
        edgecolor="white",
        linewidth=1.4,
        s=58,
        zorder=6,
    )
    ax.axvline(result.total_n, color=accent_color, linestyle="--", linewidth=0.95, alpha=0.55, zorder=3)

    # Position callout cleanly away from borders
    x_min, x_max = ax.get_xlim()
    x_span = max(x_max - x_min, 1.0)
    rel_x = (result.total_n - x_min) / x_span
    dx = -16 if rel_x > 0.65 else 14
    ha = "right" if rel_x > 0.65 else "left"
    dy = -26 if result.achieved_power > 0.86 else 14

    callout = f"N = {result.total_n}\nPower = {result.achieved_power:.3f}"
    ax.annotate(
        callout,
        xy=(result.total_n, result.achieved_power),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va="center",
        fontsize=8.5,
        fontweight="semibold",
        color="#1E293B",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=0.9,
        ),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9),
        zorder=7,
    )

    # Academic figure styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B", labelsize=9)
    ax.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0", alpha=0.8)

    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel(x_label or "Total Sample Size (N)", fontsize=10, fontweight="semibold", color="#0F172A", labelpad=7)
    ax.set_ylabel(y_label or "Statistical Power (1 − β)", fontsize=10, fontweight="semibold", color="#0F172A", labelpad=7)

    tails_note = ""
    if result.tails is not None:
        tails_note = f", {'two-tailed' if result.tails.value == 'two_sided' else 'one-tailed'}"
    fig_title = title or f"{result.test_label} — Power Curve"
    subtitle = (
        f"α = {result.alpha:g}{tails_note}  |  "
        f"{result.effect_size_symbol} = {result.effect_size:.3g}  |  {result.df_label}"
    )

    ax.set_title(fig_title, loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=22)
    ax.text(
        0.0,
        1.03,
        subtitle,
        transform=ax.transAxes,
        fontsize=8.6,
        color="#475569",
        va="bottom",
        ha="left",
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.3,
    )

    fig.tight_layout()
    buf = io.BytesIO()
    if fmt == "svg":
        fig.savefig(buf, format="svg", bbox_inches="tight")
    else:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_analysis_plot(
    plot_data: dict,
    fmt: Literal["svg", "png"] = "svg",
    dpi: int = 300,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    palette: str = "academic",
    width: float | None = None,
    height: float | None = None,
) -> bytes:
    """Render publication-grade group-mean, multi-panel, coefficient, scatter, heatmap, or bar figures."""
    ptype = plot_data.get("type")
    pal = _get_palette(palette)
    primary_color = str(pal["primary"])
    accent_color = str(pal["accent"])
    series_colors = list(pal["series"])  # type: ignore[arg-type]
    cmap_name = str(pal["cmap"])

    if ptype == "group_means_multi":
        panels = plot_data.get("panels", [])
        n_panels = max(len(panels), 1)
        ncols = 2 if n_panels > 1 else 1
        nrows = (n_panels + ncols - 1) // ncols
        fig_w = float(np.clip(width, 4.0, 14.0)) if width else 7.6
        fig_h = float(np.clip(height, 2.8, 14.0)) if height else max(3.2, 2.75 * nrows)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(fig_w, fig_h),
            dpi=dpi if fmt == "png" else 120,
            squeeze=False,
        )
        fig.patch.set_facecolor("white")
        flat_axes = [ax for row in axes for ax in row]
        for idx, ax in enumerate(flat_axes):
            if idx >= len(panels):
                ax.set_visible(False)
                continue
            panel = panels[idx]
            groups = panel.get("groups", [])
            xs = list(range(len(groups)))
            means = [g["mean"] for g in groups]
            yerr_low = [max(0.0, g["mean"] - g["ci_low"]) for g in groups]
            yerr_high = [max(0.0, g["ci_high"] - g["mean"]) for g in groups]
            labels = [f"{g['label']}\n(n={g['n']})" for g in groups]
            ax.set_facecolor("white")
            ax.errorbar(
                xs,
                means,
                yerr=[yerr_low, yerr_high],
                fmt="o",
                color=primary_color,
                ecolor="#334155",
                elinewidth=1.6,
                capsize=5,
                markersize=6.5,
                zorder=4,
            )
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=8.2)
            ax.set_ylabel(y_label or panel.get("variable", ""), fontsize=9, fontweight="semibold", color="#0F172A")
            ax.set_title(panel.get("variable", ""), loc="left", fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
            ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#334155")
            ax.spines["bottom"].set_color("#334155")

        fig.suptitle(title or plot_data.get("title", "Stratified Group Means (95% CI)"), x=0.02, ha="left", fontsize=11.5, fontweight="bold", color="#0F172A", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        buf = io.BytesIO()
        if fmt == "svg":
            fig.savefig(buf, format="svg", bbox_inches="tight")
        else:
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    if ptype == "regression_diagnostics":
        from scipy import stats as sp_stats

        fitted = np.asarray(plot_data.get("fitted", []), dtype=float)
        resid = np.asarray(plot_data.get("resid", []), dtype=float)
        std_resid = np.asarray(plot_data.get("std_resid", []), dtype=float)
        influential = set(plot_data.get("influential_idx", []))

        fig_w = float(np.clip(width, 5.0, 14.0)) if width else 8.6
        fig_h = float(np.clip(height, 3.0, 10.0)) if height else 4.0
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=dpi if fmt == "png" else 120)
        fig.patch.set_facecolor("white")

        # Panel A: Residuals vs. Fitted
        ax1.set_facecolor("white")
        ax1.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=2)
        if len(fitted) > 0:
            norm_mask = np.array([i not in influential for i in range(len(fitted))], dtype=bool)
            if np.any(norm_mask):
                ax1.scatter(fitted[norm_mask], resid[norm_mask], color=primary_color, alpha=0.62, edgecolor="white", linewidth=0.4, s=30, zorder=3)
            if np.any(~norm_mask):
                ax1.scatter(fitted[~norm_mask], resid[~norm_mask], color=accent_color, alpha=0.9, edgecolor="white", linewidth=0.6, s=46, label="High Cook's D", zorder=5)
                ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8)
            # Binned smooth trend line
            if len(fitted) >= 12:
                order = np.argsort(fitted)
                n_bins = min(8, max(3, len(fitted) // 10))
                chunks = np.array_split(order, n_bins)
                bx = [float(np.mean(fitted[c])) for c in chunks if len(c)]
                by = [float(np.median(resid[c])) for c in chunks if len(c)]
                ax1.plot(bx, by, color=accent_color, linewidth=1.6, alpha=0.85, zorder=4)
        ax1.set_title("A. Residuals vs. Fitted", loc="left", fontsize=10, fontweight="bold", color="#0F172A")
        ax1.set_xlabel(x_label or "Fitted Values", fontsize=9.2, fontweight="semibold", color="#0F172A")
        ax1.set_ylabel(y_label or "Residuals", fontsize=9.2, fontweight="semibold", color="#0F172A")
        ax1.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0")

        # Panel B: Normal Q-Q Plot
        ax2.set_facecolor("white")
        if len(std_resid) >= 3:
            sr = std_resid[np.isfinite(std_resid)]
            sr_sorted = np.sort(sr)
            probs = (np.arange(1, len(sr_sorted) + 1) - 0.5) / len(sr_sorted)
            theo_q = sp_stats.norm.ppf(probs)
            ax2.scatter(theo_q, sr_sorted, color=primary_color, alpha=0.68, edgecolor="white", linewidth=0.4, s=28, zorder=3)
            q_lo, q_hi = float(np.min(theo_q)), float(np.max(theo_q))
            ax2.plot([q_lo, q_hi], [q_lo, q_hi], color=accent_color, linestyle="--", linewidth=1.3, zorder=4)
        ax2.set_title("B. Normal Q–Q Plot", loc="left", fontsize=10, fontweight="bold", color="#0F172A")
        ax2.set_xlabel("Theoretical Quantiles (Normal)", fontsize=9.2, fontweight="semibold", color="#0F172A")
        ax2.set_ylabel("Standardized Residuals", fontsize=9.2, fontweight="semibold", color="#0F172A")
        ax2.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0")

        for ax_sub in (ax1, ax2):
            ax_sub.spines["top"].set_visible(False)
            ax_sub.spines["right"].set_visible(False)
            ax_sub.spines["left"].set_color("#334155")
            ax_sub.spines["bottom"].set_color("#334155")

        fig.suptitle(title or plot_data.get("title", "Regression Diagnostics"), x=0.02, ha="left", fontsize=11.5, fontweight="bold", color="#0F172A", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        buf = io.BytesIO()
        if fmt == "svg":
            fig.savefig(buf, format="svg", bbox_inches="tight")
        else:
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    default_h = 4.4
    default_w = 7.2
    if ptype == "coefficients":
        n_terms = len(plot_data.get("terms", []))
        default_h = max(4.2, 0.36 * n_terms + 1.4)
    elif ptype == "heatmap":
        n_lbl = len(plot_data.get("labels", []))
        default_w = max(5.6, 0.72 * n_lbl + 2.2)
        default_h = max(4.8, 0.65 * n_lbl + 1.8)

    fig_w = float(np.clip(width, 4.0, 14.0)) if width else default_w
    fig_h = float(np.clip(height, 2.8, 12.0)) if height else default_h
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi if fmt == "png" else 120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if ptype == "group_means":
        groups = plot_data.get("groups", [])
        xs = list(range(len(groups)))
        means = [g["mean"] for g in groups]
        yerr_low = [max(0.0, g["mean"] - g["ci_low"]) for g in groups]
        yerr_high = [max(0.0, g["ci_high"] - g["mean"]) for g in groups]
        labels = [f"{g['label']}\n(n={g['n']})" for g in groups]

        ax.errorbar(
            xs,
            means,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            color=primary_color,
            ecolor="#334155",
            elinewidth=1.8,
            capsize=6,
            markersize=8,
            zorder=4,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9.0, rotation=15 if len(labels) > 5 else 0)
        if x_label:
            ax.set_xlabel(x_label, fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Value"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")

    elif ptype == "coefficients":
        terms = plot_data.get("terms", [])
        if terms:
            ys = list(range(len(terms)))[::-1]
            ests = [t["estimate"] for t in terms]
            err_lo = [max(0.0, t["estimate"] - t["ci_low"]) for t in terms]
            err_hi = [max(0.0, t["ci_high"] - t["estimate"]) for t in terms]
            ref = plot_data.get("ref_line", 0.0)
            ax.axvline(ref, color=accent_color, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
            ax.errorbar(
                ests,
                ys,
                xerr=[err_lo, err_hi],
                fmt="o",
                color=primary_color,
                ecolor="#334155",
                elinewidth=1.6,
                capsize=4,
                markersize=6.5,
                zorder=4,
            )
            ax.set_yticks(ys)
            ax.set_yticklabels([t["label"] for t in terms], fontsize=9)
            ax.set_xlabel(x_label or plot_data.get("x_label", "Estimate (95% CI)"), fontsize=10, fontweight="semibold", color="#0F172A")
            if y_label:
                ax.set_ylabel(y_label, fontsize=10, fontweight="semibold", color="#0F172A")
            ax.grid(axis="x", linestyle="-", linewidth=0.5, color="#E2E8F0")

    elif ptype == "scatter":
        pts = plot_data.get("points", [])
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        ax.scatter(xs, ys, color=primary_color, alpha=0.62, edgecolor="white", linewidth=0.5, s=34, zorder=3)
        trend = plot_data.get("trendline", [])
        if len(trend) == 2:
            ax.plot(
                [trend[0]["x"], trend[1]["x"]],
                [trend[0]["y"], trend[1]["y"]],
                color=accent_color,
                linewidth=2.0,
                zorder=4,
            )
        ax.set_xlabel(x_label or plot_data.get("x_label", "X"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Y"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0")

    elif ptype == "bar":
        bars = plot_data.get("bars", [])
        xs = list(range(len(bars)))
        vals = [b["value"] for b in bars]
        labels = [b["label"] for b in bars]
        rects = ax.bar(xs, vals, color=primary_color, width=0.58, edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for rect, val in zip(rects, vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#0F172A",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9, rotation=15 if len(labels) > 4 else 0)
        if x_label:
            ax.set_xlabel(x_label, fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Value"), fontsize=10, fontweight="semibold", color="#0F172A")
        y_lim = plot_data.get("y_lim")
        if y_lim and len(y_lim) == 2:
            ax.set_ylim(y_lim[0], max(y_lim[1], max(vals, default=0.0) * 1.12))
        ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")

    elif ptype == "grouped_bar":
        categories = plot_data.get("categories", [])
        series_list = plot_data.get("series", [])
        n_cat = len(categories)
        n_ser = max(len(series_list), 1)
        x = np.arange(n_cat, dtype=float)
        bar_w = min(0.75 / n_ser, 0.32)
        for s_idx, ser in enumerate(series_list):
            offset = (s_idx - (n_ser - 1) / 2.0) * bar_w
            color = series_colors[s_idx % len(series_colors)]
            ax.bar(
                x + offset,
                ser.get("values", []),
                width=bar_w,
                label=ser.get("name", f"Series {s_idx + 1}"),
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=9.2)
        ax.set_xlabel(x_label or plot_data.get("x_label", ""), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Percentage (%)"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    elif ptype == "heatmap":
        labels = plot_data.get("labels", [])
        x_labels = plot_data.get("x_labels", labels)
        y_labels = plot_data.get("y_labels", labels)
        mat = np.asarray(plot_data.get("matrix", []), dtype=float)
        im = ax.imshow(mat, cmap=cmap_name, vmin=-1.0, vmax=1.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5)
        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels, rotation=32, ha="right", fontsize=8.8)
        ax.set_yticklabels(y_labels, fontsize=8.8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if abs(val) > 0.55 and palette != "grayscale" else ("white" if palette == "grayscale" and val > 0.4 else "#0F172A")
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.3, fontweight="semibold")

    elif ptype == "interaction_plot":
        x_levels = plot_data.get("x_levels", [])
        series_list = plot_data.get("series", [])
        xs = np.arange(len(x_levels), dtype=float)
        n_ser = max(len(series_list), 1)
        markers = ["o", "s", "^", "D", "v", "P"]
        for s_idx, ser in enumerate(series_list):
            dodge = (s_idx - (n_ser - 1) / 2.0) * 0.06
            color = series_colors[s_idx % len(series_colors)]
            means = ser.get("means", [])
            ci_lo = ser.get("ci_low", means)
            ci_hi = ser.get("ci_high", means)
            yerr_lo = [max(0.0, m - lo) for m, lo in zip(means, ci_lo)]
            yerr_hi = [max(0.0, hi - m) for m, hi in zip(means, ci_hi)]
            ax.errorbar(
                xs + dodge,
                means,
                yerr=[yerr_lo, yerr_hi],
                fmt=f"-{markers[s_idx % len(markers)]}",
                color=color,
                linewidth=2.0,
                elinewidth=1.4,
                capsize=4.5,
                markersize=7,
                label=ser.get("name", f"Level {s_idx + 1}"),
                zorder=4,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(x_levels, fontsize=9.2)
        ax.set_xlabel(x_label or plot_data.get("x_label", ""), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Mean (± 95% CI)"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")
        ax.legend(title=plot_data.get("legend_title", ""), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, title_fontsize=8.5)

    elif ptype == "raincloud":
        from scipy import stats as sp_stats

        groups = plot_data.get("groups", [])
        rng = np.random.default_rng(7)
        positions = np.arange(len(groups), dtype=float)
        labels = []
        for idx, grp in enumerate(groups):
            vals = np.asarray(grp.get("values", []), dtype=float)
            vals = vals[np.isfinite(vals)]
            color = series_colors[idx % len(series_colors)]
            labels.append(f"{grp['label']}\n(n={grp.get('n', len(vals))})")
            if len(vals) == 0:
                continue
            # Jittered raw data points (left of center)
            jitter = rng.uniform(-0.24, -0.07, size=len(vals))
            ax.scatter(
                positions[idx] + jitter,
                vals,
                color=color,
                alpha=0.45,
                s=22,
                edgecolor="none",
                zorder=3,
            )
            # Half-violin KDE (right of center)
            if len(vals) >= 4 and float(np.std(vals)) > 0:
                try:
                    kde = sp_stats.gaussian_kde(vals)
                    y_grid = np.linspace(float(np.min(vals)), float(np.max(vals)), 80)
                    dens = kde(y_grid)
                    if np.max(dens) > 0:
                        dens_scaled = dens / float(np.max(dens)) * 0.34
                        ax.fill_betweenx(
                            y_grid,
                            positions[idx] + 0.04,
                            positions[idx] + 0.04 + dens_scaled,
                            color=color,
                            alpha=0.28,
                            edgecolor=color,
                            linewidth=1.1,
                            zorder=2,
                        )
                except Exception:
                    pass
            # Compact boxplot at center
            bp = ax.boxplot(
                [vals],
                positions=[positions[idx]],
                widths=0.11,
                patch_artist=True,
                showfliers=False,
                zorder=4,
            )
            for patch in bp["boxes"]:
                patch.set_facecolor("white")
                patch.set_edgecolor(color)
                patch.set_linewidth(1.4)
            for med in bp["medians"]:
                med.set_color(accent_color)
                med.set_linewidth(2.0)
            for whisk in bp["whiskers"] + bp["caps"]:
                whisk.set_color("#334155")
                whisk.set_linewidth(1.1)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=9.0, rotation=12 if len(labels) > 4 else 0)
        if x_label:
            ax.set_xlabel(x_label, fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or plot_data.get("y_label", "Value"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E2E8F0")

    elif ptype == "scree":
        eigs = plot_data.get("eigenvalues", [])
        xs = list(range(1, len(eigs) + 1))
        ax.plot(xs, eigs, marker="o", color=primary_color, linewidth=2.2, markersize=7, zorder=4)
        ax.axhline(1.0, color=accent_color, linestyle="--", linewidth=1.2, label="Kaiser Criterion (λ = 1.0)", zorder=2)
        for x_i, ev in zip(xs, eigs):
            ax.text(x_i, ev + 0.08, f"{ev:.2f}", ha="center", va="bottom", fontsize=8.3, color="#0F172A")
        ax.set_xticks(xs)
        ax.set_xlabel(x_label or "Component / Factor Number", fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or "Eigenvalue (λ)", fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylim(0, max(max(eigs, default=1.0) * 1.18, 1.3))
        ax.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0")
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    elif ptype == "km_curve":
        curves = plot_data.get("curves", [])
        for idx, c in enumerate(curves):
            color = series_colors[idx % len(series_colors)]
            ts = c.get("times", [])
            surv = c.get("survival", [])
            ci_lo = c.get("ci_low", [])
            ci_hi = c.get("ci_high", [])
            if not ts:
                continue
            ax.step(ts, surv, where="post", color=color, linewidth=2.1, label=c.get("label", f"Group {idx + 1}"), zorder=4)
            if len(ci_lo) == len(ts) and len(ci_hi) == len(ts):
                ax.fill_between(ts, ci_lo, ci_hi, step="post", color=color, alpha=0.14, zorder=2)
            cens_t = c.get("censored_times", [])
            cens_s = c.get("censored_surv", [])
            if cens_t and cens_s:
                ax.scatter(cens_t, cens_s, marker="+", color=color, s=42, linewidths=1.3, zorder=5)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel(x_label or plot_data.get("x_label", "Time"), fontsize=10, fontweight="semibold", color="#0F172A")
        ax.set_ylabel(y_label or "Survival Probability S(t)", fontsize=10, fontweight="semibold", color="#0F172A")
        ax.grid(axis="both", linestyle="-", linewidth=0.5, color="#E2E8F0")
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, loc="lower left")

    if ptype != "heatmap":
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
    ax.set_title(title or plot_data.get("title", "Analysis Figure"), loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)

    fig.tight_layout()
    buf = io.BytesIO()
    if fmt == "svg":
        fig.savefig(buf, format="svg", bbox_inches="tight")
    else:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

