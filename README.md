# Design · Analyze · Review (`dar`)

A local-first, hosted-ready academic research workbench built with a **Python (FastAPI + SciPy + Matplotlib)** statistical backend and a zero-build **Vanilla JS (HTML/CSS/ES Modules)** frontend.

- **Design:** Exact power & sample size analysis aligned with G\*Power 3.1 and R `pwr` (11 test families including Spearman's rank correlation), with effect-size converters and attrition adjustment.
- **Analyze:** SPSS-style & advanced statistical analysis suite supporting **CSV, TSV, Excel (`.xlsx`), SPSS (`.sav`/`.zsav`), Stata (`.dta`), and SAS (`.sas7bdat`/`.xpt`)** files with metadata labels—covering standard parametric/non-parametric tests, General Linear Models (Type I/II/III ANOVA/ANCOVA, MANOVA, MixedLM, Robust RLM, Quantile Regression, WLS), and Generalized Models (full GLM Family × Link matrix including Tweedie, Ordinal & Multinomial Logistic, Zero-Inflated ZIP/ZINB, and GEE).
- **Review:** Publication-ready vector SVG and 300-DPI PNG figures, APA 7th-edition tables (rich HTML for Word/Google Docs, Markdown, and LaTeX `booktabs`), and draft APA Methods/Results paragraphs synced from both Design and Analyze.

---

## v1 Capabilities (Power & Sample Size)

- **Calculation Modes:**
  - **A priori:** Required total and per-group sample size (`N`), plus optional anticipated attrition/dropout recruitment inflation.
  - **Sensitivity:** Minimum detectable effect size for a fixed `N` and target power.
  - **Post-hoc:** Achieved power for an observed `N` and effect size (with methodological guidance).
- **11 Statistical Test Families:**
  - Independent-samples *t*-test (equal & unequal allocation), paired-samples *t*-test, one-sample *t*-test
  - One-way fixed-effects ANOVA, factorial ANOVA (main effects & interactions), repeated-measures ANOVA (within-factors with nonsphericity $\varepsilon$)
  - Pearson correlation (*r*), multiple linear regression (overall $R^2$ and incremental $\Delta R^2$)
  - Two independent proportions (*z*-test / Cohen's *h*), $\chi^2$ goodness-of-fit and contingency tables
  - **Non-Parametric:** Spearman's rank correlation ($\rho_s$, Bonett & Wright, 2000)
- **Built-In Effect-Size Converters:** Convert raw means/SDs, partial $\eta^2$, $R^2$/$\Delta R^2$, proportions, or Cramér's *V* directly into standardized effect sizes.
- **Academic Exports:** Interactive SVG curves with hover inspection, downloadable publication-grade SVG & 300-DPI PNG figures, one-click rich APA table copy for Word/Google Docs, Markdown, LaTeX (`booktabs` + `threeparttable`), and standalone HTML/LaTeX/Markdown reports.

---

## Quick Start (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
dar
```

Then open **http://127.0.0.1:8000** in your browser.

Optional server flags:

```bash
dar --host 127.0.0.1 --port 8000 --reload
# or:
python -m dar --port 8000
```

---

## Running Tests

```bash
# Fast core suite (parity & integration tests):
pytest -v

# Optional heavy numerical stability & cross-software validity suite
# (NIST StRD, Wilkinson invariance/edge cases, SPSS/R/GLM benchmarks, Hypothesis fuzzing):
pytest --run-stability -v
```

`tests/test_power_parity.py` verifies exact sample size and power outputs against G\*Power 3.1 / R `pwr` benchmarks and checks round-trip consistency across `a_priori`, `post_hoc`, and `sensitivity` modes for every test family.

---

## Project Layout

```text
design-analyze-review/
├── pyproject.toml
├── src/dar/
│   ├── main.py                     # FastAPI app, static mount & `dar` CLI
│   ├── api/
│   │   ├── routes_design.py        # Power, families & effect-size converter API
│   │   ├── routes_analyze.py       # Phase 2 roadmap placeholder
│   │   └── routes_review.py        # SVG/PNG curve & APA HTML/LaTeX/MD exports
│   └── engine/                     # Pure Python (zero web/UI dependencies)
│       ├── design/
│       │   ├── models.py           # Typed Pydantic schemas
│       │   └── power.py            # Exact noncentral distribution solvers
│       ├── analyze/                # Phase 2 SPSS-style stats engine
│       └── review/
│           ├── charts.py           # Publication-grade Matplotlib renderer
│           ├── tables.py           # APA HTML / Markdown / LaTeX formatters
│           └── narrative.py        # APA 7th-ed draft Methods generator
├── frontend/                       # Vanilla HTML / CSS / ES Modules (works offline)
│   ├── index.html
│   ├── styles/main.css
│   └── js/
│       ├── app.js
│       ├── api.js
│       ├── chart.js
│       └── views/power.js
└── tests/
    ├── test_power_parity.py
    └── test_api_and_review.py
```
