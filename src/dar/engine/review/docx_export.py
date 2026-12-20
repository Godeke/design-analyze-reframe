"""Zero-dependency APA 7th-edition OOXML (.docx) document generator."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import escape

from dar.engine.design.models import PowerResult
from dar.engine.review.tables import _fmt_num, _summary_pairs


@dataclass
class DocxTableSpec:
    title: str
    columns: list[str]
    rows: list[list[Any]]
    align: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class DocxSectionSpec:
    heading: str
    subtitle: str = ""
    narrative: str = ""
    tables: list[DocxTableSpec] = field(default_factory=list)


_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

_DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="22"/>
        <w:szCs w:val="22"/>
        <w:color w:val="111827"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="120" w:line="276" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
</w:styles>"""


def _p(text: str, *, bold: bool = False, italic: bool = False, size_half_pt: int = 22, space_before: int = 0, space_after: int = 120) -> str:
    rpr = f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>'
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    return (
        f'<w:p><w:pPr><w:spacing w:before="{space_before}" w:after="{space_after}"/></w:pPr>'
        f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def _apa_table_xml(tbl: DocxTableSpec, table_num: int) -> str:
    aligns = tbl.align or (["left"] + ["right"] * max(len(tbl.columns) - 1, 0))
    parts = [
        _p(f"Table {table_num}", bold=True, size_half_pt=22, space_before=160, space_after=40),
        _p(tbl.title, italic=True, size_half_pt=22, space_before=0, space_after=80),
        '<w:tbl><w:tblPr>'
        '<w:tblW w:w="9360" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
        '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar>'
        "</w:tblPr>",
    ]

    # Header row with bottom rule
    parts.append("<w:tr><w:trPr><w:tblHeader/></w:trPr>")
    for col, al in zip(tbl.columns, aligns):
        jc = "right" if al == "right" else "left"
        parts.append(
            "<w:tc><w:tcPr><w:tcBorders>"
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="111827"/>'
            "</w:tcBorders></w:tcPr>"
            f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:before="20" w:after="20"/></w:pPr>'
            f'<w:r><w:rPr><w:i/><w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">{escape(str(col))}</w:t></w:r></w:p></w:tc>'
        )
    parts.append("</w:tr>")

    # Data rows
    for row in tbl.rows:
        parts.append("<w:tr>")
        for cell, al in zip(row, aligns):
            jc = "right" if al == "right" else "left"
            parts.append(
                "<w:tc>"
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:before="20" w:after="20"/></w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">{escape(str(cell))}</w:t></w:r></w:p></w:tc>'
            )
        parts.append("</w:tr>")

    parts.append("</w:tbl>")
    if tbl.note:
        parts.append(
            '<w:p><w:pPr><w:spacing w:before="60" w:after="140"/></w:pPr>'
            '<w:r><w:rPr><w:i/><w:sz w:val="19"/></w:rPr><w:t xml:space="preserve">Note. </w:t></w:r>'
            f'<w:r><w:rPr><w:sz w:val="19"/></w:rPr><w:t xml:space="preserve">{escape(tbl.note)}</w:t></w:r></w:p>'
        )
    return "".join(parts)


def build_apa_docx(title: str, subtitle: str, sections: list[DocxSectionSpec]) -> bytes:
    """Compile a valid OOXML .docx document with APA 7th-edition headings, narratives, and tables."""
    body_parts: list[str] = [
        _p(title, bold=True, size_half_pt=32, space_before=0, space_after=80),
    ]
    if subtitle:
        body_parts.append(_p(subtitle, italic=True, size_half_pt=21, space_before=0, space_after=180))

    table_counter = 1
    for sec in sections:
        body_parts.append(_p(sec.heading, bold=True, size_half_pt=26, space_before=220, space_after=80))
        if sec.subtitle:
            body_parts.append(_p(sec.subtitle, italic=True, size_half_pt=20, space_before=0, space_after=80))
        if sec.narrative:
            body_parts.append(_p(sec.narrative, size_half_pt=22, space_before=0, space_after=120))
        for tbl in sec.tables:
            body_parts.append(_apa_table_xml(tbl, table_counter))
            table_counter += 1

    body_parts.append(
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _RELS_XML)
        zf.writestr("word/_rels/document.xml.rels", _DOC_RELS_XML)
        zf.writestr("word/styles.xml", _STYLES_XML)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def power_result_to_docx_tables(result: PowerResult) -> list[DocxTableSpec]:
    summary_pairs = _summary_pairs(result)
    tables = [
        DocxTableSpec(
            title=f"Power Analysis Summary for {result.test_label}",
            columns=["Parameter", "Value"],
            rows=[[k, v] for k, v in summary_pairs],
            align=["left", "right"],
            note="Exact noncentral distribution calculations generated by Design–Analyze–Review (DAR).",
        )
    ]
    if result.sensitivity_table:
        tables.append(
            DocxTableSpec(
                title=f"Required Total Sample Size (N) Across Effect Sizes and Power Thresholds (α = {result.alpha:g})",
                columns=["Benchmark / Scenario", result.effect_size_symbol, "Power = .70", "Power = .80", "Power = .90", "Power = .95"],
                rows=[
                    [
                        r.effect_size_label,
                        f"{r.effect_size:.3f}",
                        _fmt_num(r.n_at_70),
                        _fmt_num(r.n_at_80),
                        _fmt_num(r.n_at_90),
                        _fmt_num(r.n_at_95),
                    ]
                    for r in result.sensitivity_table
                ],
                align=["left", "right", "right", "right", "right", "right"],
            )
        )
    return tables
