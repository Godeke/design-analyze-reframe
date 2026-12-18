"""Publication-grade Matplotlib figures for academic reporting (SVG and 300-DPI PNG)."""

from __future__ import annotations

import io
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dar.engine.design.models import PowerResult  # noqa: E402

# Colorblind-safe Okabe-Ito inspired academic palette
PRIMARY_COLOR = "#1B4F72"
BENCHMARK_COLORS = ["#64748B", "#0E7490", "#B45309", "#6D28D9"]
BENCHMARK_STYLES = ["--", "-.", ":"]


def render_power_curve(
    result: PowerResult,
    fmt: Literal["svg", "png"] = "svg",
    dpi: int = 300,
    title: str | None = None,
) -> bytes:
    """Render a clean, journal-ready Power vs. Sample Size curve."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=dpi if fmt == "png" else 120)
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
                color=PRIMARY_COLOR,
                linewidth=2.4,
                zorder=4,
            )
        else:
            color = BENCHMARK_COLORS[bench_idx % len(BENCHMARK_COLORS)]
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
        color="#B91C1C",
        edgecolor="white",
        linewidth=1.4,
        s=58,
        zorder=6,
    )
    ax.axvline(result.total_n, color="#B91C1C", linestyle="--", linewidth=0.95, alpha=0.55, zorder=3)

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
    ax.set_xlabel("Total Sample Size (N)", fontsize=10, fontweight="semibold", color="#0F172A", labelpad=7)
    ax.set_ylabel("Statistical Power (1 − β)", fontsize=10, fontweight="semibold", color="#0F172A", labelpad=7)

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
