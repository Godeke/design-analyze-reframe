"""APA 7th-edition academic table formatters (HTML for Word/Docs, Markdown, and LaTeX)."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any

from dar.engine.design.models import PowerResult


@dataclass(frozen=True)
class FormattedTables:
    html: str
    markdown: str
    latex: str


def _fmt_num(val: int | None) -> str:
    return f"{val:,}" if val is not None else "—"


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "α": r"$\alpha$",
        "β": r"$\beta$",
        "χ²": r"$\chi^2$",
        "f²": r"$f^2$",
        "η²": r"$\eta^2$",
        "ε": r"$\varepsilon$",
        "ρ_s": r"$\rho_s$",
        "ρ": r"$\rho$",
        "−": "-",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _summary_pairs(result: PowerResult) -> list[tuple[str, str]]:
    mode_labels = {
        "a_priori": "A priori (Required Sample Size)",
        "post_hoc": "Post-hoc (Achieved Power)",
        "sensitivity": "Sensitivity (Minimum Detectable Effect)",
    }
    pairs: list[tuple[str, str]] = [
        ("Statistical Test", result.test_label),
        ("Analysis Mode", mode_labels[result.mode.value]),
        ("Significance Level (α)", f"{result.alpha:g}"),
    ]
    if result.tails is not None:
        pairs.append(("Test Directionality", "Two-tailed" if result.tails.value == "two_sided" else "One-tailed"))

    pairs.extend(
        [
            (
                f"Effect Size ({result.effect_size_metric})",
                f"{result.effect_size_symbol} = {result.effect_size:.3f} ({result.effect_magnitude_label})",
            ),
            ("Total Sample Size (N)", f"{result.total_n:,}"),
        ]
    )

    if result.group_sizes:
        grp_text = ", ".join(f"n{i + 1} = {n:,}" for i, n in enumerate(result.group_sizes))
        pairs.append(("Group Allocation", grp_text))

    if result.target_power is not None:
        pairs.append(("Target Power (1 − β)", f"{result.target_power:.3f}"))

    pairs.append(("Actual / Achieved Power (1 − β)", f"{result.achieved_power:.4f}"))

    if result.recruitment_total_n is not None and result.attrition_rate > 0:
        rec_text = f"N = {result.recruitment_total_n:,} (assuming {result.attrition_rate * 100:.0f}% attrition)"
        if result.recruitment_group_sizes:
            rec_grps = ", ".join(f"n{i + 1} = {n:,}" for i, n in enumerate(result.recruitment_group_sizes))
            rec_text += f" [{rec_grps}]"
        pairs.append(("Recruitment Target", rec_text))

    pairs.extend(
        [
            ("Degrees of Freedom", result.df_label),
            (f"Critical {result.critical_value_symbol}", f"{result.critical_value:.4f}"),
            ("Noncentrality Parameter", f"{result.noncentrality_param:.4f}"),
        ]
    )
    return pairs


def render_apa_tables(result: PowerResult) -> FormattedTables:
    """Render APA-formatted Summary + Sensitivity tables in HTML, Markdown, and LaTeX."""
    summary = _summary_pairs(result)
    sens = result.sensitivity_table

    # --- 1. APA HTML (inline styles so copy/paste into Word & Google Docs preserves rules) ---
    html_parts: list[str] = [
        '<div style="font-family: \'Times New Roman\', Georgia, serif; color: #111827; font-size: 11pt; line-height: 1.45;">',
        '<p style="margin: 0 0 2px 0; font-weight: bold;">Table 1</p>',
        f'<p style="margin: 0 0 8px 0; font-style: italic;">Power Analysis Summary for {html.escape(result.test_label)}</p>',
        '<table style="width: 100%; border-collapse: collapse; border-top: 2px solid #111827; border-bottom: 2px solid #111827;">',
        '<thead><tr>',
        '<th style="text-align: left; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Parameter</th>',
        '<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Value</th>',
        '</tr></thead><tbody>',
    ]
    for k, v in summary:
        html_parts.append(
            f'<tr><td style="padding: 4px 8px; text-align: left;">{html.escape(k)}</td>'
            f'<td style="padding: 4px 8px; text-align: right;">{html.escape(v)}</td></tr>'
        )
    html_parts.append("</tbody></table>")

    if sens:
        html_parts.extend(
            [
                '<p style="margin: 18px 0 2px 0; font-weight: bold;">Table 2</p>',
                f'<p style="margin: 0 0 8px 0; font-style: italic;">Required Total Sample Size (N) Across Effect Sizes and Power Thresholds (α = {result.alpha:g})</p>',
                '<table style="width: 100%; border-collapse: collapse; border-top: 2px solid #111827; border-bottom: 2px solid #111827;">',
                "<thead><tr>",
                '<th style="text-align: left; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Benchmark / Scenario</th>',
                f'<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">{html.escape(result.effect_size_symbol)}</th>',
                '<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Power = .70</th>',
                '<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Power = .80</th>',
                '<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Power = .90</th>',
                '<th style="text-align: right; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">Power = .95</th>',
                "</tr></thead><tbody>",
            ]
        )
        for row in sens:
            weight = "font-weight: bold;" if row.effect_size_label.startswith("Target") else ""
            html_parts.append(
                f'<tr style="{weight}">'
                f'<td style="padding: 4px 8px; text-align: left;">{html.escape(row.effect_size_label)}</td>'
                f'<td style="padding: 4px 8px; text-align: right;">{row.effect_size:.3f}</td>'
                f'<td style="padding: 4px 8px; text-align: right;">{_fmt_num(row.n_at_70)}</td>'
                f'<td style="padding: 4px 8px; text-align: right;">{_fmt_num(row.n_at_80)}</td>'
                f'<td style="padding: 4px 8px; text-align: right;">{_fmt_num(row.n_at_90)}</td>'
                f'<td style="padding: 4px 8px; text-align: right;">{_fmt_num(row.n_at_95)}</td>'
                "</tr>"
            )
        html_parts.append("</tbody></table>")
        html_parts.append(
            '<p style="margin: 6px 0 0 0; font-size: 9.5pt;"><em>Note.</em> Exact sample sizes computed via noncentral '
            "distributions using Design–Analyze–Review (DAR).</p>"
        )
    html_parts.append("</div>")
    html_out = "\n".join(html_parts)

    # --- 2. Markdown ---
    md_lines = [
        f"**Table 1.** *Power Analysis Summary for {result.test_label}*",
        "",
        "| Parameter | Value |",
        "| :--- | ---: |",
    ]
    for k, v in summary:
        md_lines.append(f"| {k} | {v} |")

    if sens:
        md_lines.extend(
            [
                "",
                f"**Table 2.** *Required Total Sample Size (N) Across Effect Sizes and Power Thresholds (α = {result.alpha:g})*",
                "",
                f"| Benchmark / Scenario | {result.effect_size_symbol} | Power = .70 | Power = .80 | Power = .90 | Power = .95 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sens:
            md_lines.append(
                f"| {row.effect_size_label} | {row.effect_size:.3f} | "
                f"{_fmt_num(row.n_at_70)} | {_fmt_num(row.n_at_80)} | "
                f"{_fmt_num(row.n_at_90)} | {_fmt_num(row.n_at_95)} |"
            )
    md_out = "\n".join(md_lines)

    # --- 3. LaTeX (booktabs + threeparttable) ---
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        rf"\caption{{Power Analysis Summary for {_latex_escape(result.test_label)}}}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"\textit{Parameter} & \textit{Value} \\",
        r"\midrule",
    ]
    for k, v in summary:
        tex_lines.append(f"{_latex_escape(k)} & {_latex_escape(v)} \\\\")
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]",
            r"\small",
            r"\item \textit{Note.} Exact noncentral distribution calculations generated by Design--Analyze--Review (DAR).",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )

    if sens:
        tex_lines.extend(
            [
                "",
                r"\begin{table}[htbp]",
                r"\centering",
                r"\begin{threeparttable}",
                rf"\caption{{Required Total Sample Size ($N$) Across Effect Sizes and Power Thresholds ($\alpha = {result.alpha:g}$)}}",
                r"\begin{tabular}{lrrrrr}",
                r"\toprule",
                rf"\textit{{Scenario}} & {_latex_escape(result.effect_size_symbol)} & .70 & .80 & .90 & .95 \\",
                r"\midrule",
            ]
        )
        for row in sens:
            tex_lines.append(
                f"{_latex_escape(row.effect_size_label)} & {row.effect_size:.3f} & "
                f"{_fmt_num(row.n_at_70)} & {_fmt_num(row.n_at_80)} & "
                f"{_fmt_num(row.n_at_90)} & {_fmt_num(row.n_at_95)} \\\\"
            )
        tex_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{threeparttable}",
                r"\end{table}",
            ]
        )
    tex_out = "\n".join(tex_lines)

    return FormattedTables(html=html_out, markdown=md_out, latex=tex_out)


def render_analysis_tables(result: Any) -> FormattedTables:
    """Render all ResultTables from an Analyze run into APA HTML, Markdown, and LaTeX."""
    html_parts: list[str] = [
        '<div style="font-family: \'Times New Roman\', Georgia, serif; color: #111827; font-size: 11pt; line-height: 1.45;">'
    ]
    md_parts: list[str] = []
    tex_parts: list[str] = []

    for idx, tbl in enumerate(result.tables, start=1):
        aligns = tbl.align or (["left"] + ["right"] * max(len(tbl.columns) - 1, 0))
        # HTML
        margin_top = "0" if idx == 1 else "18px"
        html_parts.append(f'<p style="margin: {margin_top} 0 2px 0; font-weight: bold;">Table {idx}</p>')
        html_parts.append(f'<p style="margin: 0 0 8px 0; font-style: italic;">{html.escape(tbl.title)}</p>')
        html_parts.append(
            '<table style="width: 100%; border-collapse: collapse; border-top: 2px solid #111827; border-bottom: 2px solid #111827;">'
        )
        html_parts.append("<thead><tr>")
        for col, al in zip(tbl.columns, aligns):
            html_parts.append(
                f'<th style="text-align: {al}; padding: 6px 8px; border-bottom: 1px solid #111827; font-weight: normal; font-style: italic;">{html.escape(str(col))}</th>'
            )
        html_parts.append("</tr></thead><tbody>")
        for row in tbl.rows:
            html_parts.append("<tr>")
            for cell, al in zip(row, aligns):
                html_parts.append(f'<td style="padding: 4px 8px; text-align: {al};">{html.escape(str(cell))}</td>')
            html_parts.append("</tr>")
        html_parts.append("</tbody></table>")
        if tbl.note:
            html_parts.append(
                f'<p style="margin: 6px 0 0 0; font-size: 9.5pt;"><em>Note.</em> {html.escape(tbl.note)}</p>'
            )

        # Markdown
        md_parts.append(f"**Table {idx}.** *{tbl.title}*")
        md_parts.append("")
        md_parts.append("| " + " | ".join(str(c) for c in tbl.columns) + " |")
        md_parts.append("| " + " | ".join(":---" if al == "left" else "---:" for al in aligns) + " |")
        for row in tbl.rows:
            md_parts.append("| " + " | ".join(str(cell) for cell in row) + " |")
        if tbl.note:
            md_parts.append(f"\n*Note.* {tbl.note}")
        md_parts.append("")

        # LaTeX
        col_spec = "".join("l" if al == "left" else "r" for al in aligns)
        tex_parts.extend(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\begin{threeparttable}",
                rf"\caption{{{_latex_escape(tbl.title)}}}",
                rf"\begin{{tabular}}{{{col_spec}}}",
                r"\toprule",
                " & ".join(rf"\textit{{{_latex_escape(str(c))}}}" for c in tbl.columns) + r" \\",
                r"\midrule",
            ]
        )
        for row in tbl.rows:
            tex_parts.append(" & ".join(_latex_escape(str(cell)) for cell in row) + r" \\")
        tex_parts.extend([r"\bottomrule", r"\end{tabular}"])
        if tbl.note:
            tex_parts.extend(
                [
                    r"\begin{tablenotes}[flushleft]",
                    r"\small",
                    rf"\item \textit{{Note.}} {_latex_escape(tbl.note)}",
                    r"\end{tablenotes}",
                ]
            )
        tex_parts.extend([r"\end{threeparttable}", r"\end{table}", ""])

    html_parts.append("</div>")
    return FormattedTables(
        html="\n".join(html_parts),
        markdown="\n".join(md_parts).strip(),
        latex="\n".join(tex_parts).strip(),
    )

