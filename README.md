# Design · Analyze · Review (`dar`)

A local-first, hosted-ready academic research workbench built with a **Python (FastAPI + SciPy + statsmodels + Matplotlib)** statistical backend and a zero-build **Vanilla JS (HTML/CSS/ES Modules)** frontend.

- **Design:** Exact power & sample size analysis aligned with G\*Power 3.1 and R `pwr` (**12 test families**, including Randomized Complete Block ANOVA with Relative Efficiency gains and Spearman's rank correlation), 8 effect-size converters, attrition adjustment, plus a **Study Design & Blocking Workbench** (CRD, RCBD, Latin Square, Graeco-Latin Square, and BIBD/IBD with pre-data Skeleton ANOVA `df` tables, Mead's error-`df` check, and seeded CSV/Excel restricted-randomization run-sheets).
- **Analyze:** SPSS-style & advanced statistical analysis suite (**24 models**) supporting **CSV, TSV, Excel (`.xlsx`), SPSS (`.sav`/`.zsav`), Stata (`.dta`), and SAS (`.sas7bdat`/`.xpt`)** files with metadata & value labels—covering standard parametric/non-parametric tests, full nominal & ordinal Crosstabs (2-way/3-way, Fisher/Mantel–Haenszel/Goodman–Kruskal $\gamma$/Kendall $\tau_b$/Somers' $d$), correlation matrices, General Linear Models (Type I/II/III ANOVA/ANCOVA with **dedicated additive Blocking Factor(s)**, empirical Fisher **Relative Efficiency** vs. CRD, and covariate-adjusted EMMs; Repeated-Measures / Mixed ANOVA with GG/HF sphericity; MANOVA; MixedLM; Robust RLM; Quantile Regression; WLS), and Generalized Models (full GLM Family × Link matrix including Tweedie & offset/exposure support, Ordinal & Multinomial Logistic, Zero-Inflated ZIP/ZINB with inflation predictors, and GEE with time ordering).
- **Review:** Publication-ready vector SVG and 150/300/600-DPI PNG figures with live style customization (custom title, axis labels, Okabe–Ito / Viridis / Grayscale palettes, dimensions), APA 7th-edition tables (rich HTML for Word/Google Docs, Markdown, LaTeX `booktabs`, and native Word `.docx`), multi-analysis **Pinned Manuscript Bundles**, reproducible Python script export, and `.dar.json` workspace save/load.

---

## Capabilities

### 1. Design (Power & Sample Size + Study Design & Blocking)
- **Calculation Modes:** A priori (required $N$ + attrition inflation), Sensitivity (minimum detectable effect size), and Post-hoc (achieved power with methodological guidance).
- **12 Statistical Test Families:** Independent/paired/one-sample *t*-tests, one-way/RCBD blocked/factorial/repeated-measures ANOVA, Pearson & Spearman correlations, multiple linear regression ($R^2$ / $\Delta R^2$), two independent proportions (*z*-test / Cohen's *h*), and $\chi^2$.
- **Study Design & Blocking Workbench (Reynolds, 2026):** Generate reproducible **CRD**, **RCBD**, **Latin Square** (single & replicated), **Graeco-Latin Square** (exact MOLS for $t \in \{3,4,5,7,8,9\}$), and **BIBD / IBD** plans with **pre-data Skeleton ANOVA (`df`) tables**, Mead's `10–20` error-`df` guidance, expected Fisher Relative Efficiency, visual orthogonal square matrices, and downloadable CSV / 3-sheet Excel (`.xlsx`) allocation run-sheets.
- **Built-In Effect-Size Converters:** Raw means/SDs, partial $\eta^2$, $R^2$ / $\Delta R^2$, proportions, and Cramér's *V*.

### 2. Analyze (Data Workspace & 24 Statistical Models)
- **Data Workspace:** Multi-format import (`.csv`, `.tsv`, `.xlsx`, `.sav`, `.zsav`, `.dta`, `.sas7bdat`, `.xpt`), SPSS/Stata variable & value label display, built-in `clinical_trial` and `longitudinal_growth` datasets, session-scoped workspace storage, and dataset deletion.
- **Standard & Non-Parametric (11):** Descriptives & Normality (overall & stratified), Crosstabs (all nominal & ordinal variables, 2-way/3-way layers, Cochran–Mantel–Haenszel & ordinal measures), Independent/Paired/One-Sample *t*-tests, Mann–Whitney *U*, Wilcoxon Signed-Rank, Kruskal–Wallis *H* + Dunn post-hoc, Correlation (bivariate scatter or multi-variable correlation matrix + heatmap), Chi-Square & Fisher's Exact, Cronbach's $\alpha$ reliability. Supports multi-outcome batch testing with Holm adjustment and SPSS-style Define Groups.
- **General Linear Models (8):** OLS (standardized $\beta$, VIF, Breusch–Pagan), ANOVA/ANCOVA (Type I/II/III SS, **dedicated additive Blocking Factor(s)** with post-analysis Fisher **Relative Efficiency** vs. CRD, covariate-adjusted EMMs, Tukey HSD / Games–Howell / Holm), Repeated-Measures / Mixed ANOVA (Mauchly's $W$, Greenhouse–Geisser & Huynh–Feldt corrections), MANOVA/MANCOVA, MixedLM (random intercept/slope + ICC), Robust RLM, Quantile Regression, and WLS/FGLS.
- **Generalized & Esoteric Models (5):** GLM Family × Link matrix (Gaussian, Binomial, Poisson, Negative Binomial, Gamma, Inverse Gaussian, Tweedie + offset), Ordinal Logistic/Probit, Multinomial Logit (MNLogit), Zero-Inflated ZIP/ZINB (custom inflation predictors & offset), and GEE (Exchangeable, AR(1) with time ordering, Independence).
- **Analyze → Design Bridge:** Jump directly from observed *t*-test, ANOVA, RM-ANOVA, correlation, $\chi^2$, or OLS results into Design Sensitivity / Post-Hoc power analysis.

### 3. Review (Publication & Manuscript Export Studio)
- **Publication Figures:** Customizable Matplotlib SVG & high-DPI PNG figures for all Design curves and Analyze plots (group means, multi-panel, coefficient forest, scatter, correlation heatmap, bar, grouped bar).
- **APA Reports & Manuscript Bundles:** Copy rich HTML directly into Word/Google Docs, or export standalone `.docx`, `.html`, `.tex`, and `.md` reports—or pin multiple Design & Analyze runs into a combined Methods + Results manuscript bundle.
- **Reproducibility:** One-click reproducible Python script generation and `.dar.json` workspace snapshots.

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

Optional server flags & hosted environment variables:

```bash
dar --host 127.0.0.1 --port 8000 --reload
# Hosted configuration (optional):
# DAR_MAX_UPLOAD_MB=50
# DAR_MAX_DATASETS_PER_SESSION=20
# DAR_MAX_SESSIONS=200
# DAR_CORS_ORIGINS=https://your-domain.example
```

Or run with Docker:

```bash
docker build -t dar .
docker run -p 8000:8000 dar
```

---

## Running Tests

```bash
# Fast core suite (parity & integration tests):
pytest -v

# Full suite including NIST StRD, Wilkinson invariance/edge cases, SPSS/R parity & Hypothesis fuzzing:
pytest --run-stability -v
```

---

## Project Layout

```text
design-analyze-review/
├── pyproject.toml
├── Dockerfile
├── .github/workflows/ci.yml
├── src/dar/
│   ├── main.py                         # FastAPI app, CORS, static mount & `dar` CLI
│   ├── api/
│   │   ├── routes_design.py            # Power, families, effect-size converter & study design API
│   │   ├── routes_analyze.py           # Session-scoped datasets & statistical execution API
│   │   └── routes_review.py            # SVG/PNG plots, APA/DOCX reports, bundles & codegen API
│   └── engine/                         # Pure Python (zero web/UI dependencies)
│       ├── design/
│       │   ├── models.py               # Power & converter Pydantic schemas
│       │   ├── power.py                # Exact noncentral distribution solvers (incl. RCBD)
│       │   └── blocking.py             # Study designs, Skeleton ANOVA & restricted randomization
│       ├── analyze/
│       │   ├── models.py               # Dataset & unified AnalysisResult schemas
│       │   ├── datasets.py             # Multi-format ingestion & bounded session store
│       │   ├── _helpers.py             # Formula quoting, APA formatting, value labels, checks
│       │   ├── standard.py             # Standard parametric/non-parametric, Crosstabs & correlation matrix
│       │   ├── glm_general.py          # OLS, ANOVA/ANCOVA (blocking RE & EMMs), RM-ANOVA, MANOVA, MixedLM, RLM, QuantReg, WLS
│       │   ├── glm_generalized.py      # GLM matrix, Ordinal, MNLogit, ZIP/ZINB, GEE
│       │   └── runner.py               # Central 24-model dispatcher & catalog
│       └── review/
│           ├── charts.py               # Customizable Matplotlib SVG/PNG renderer
│           ├── tables.py               # APA HTML / Markdown / LaTeX formatters
│           ├── narrative.py            # APA 7th-ed draft Methods generator
│           ├── docx_export.py          # Zero-dependency OOXML Word (.docx) generator
│           └── codegen.py              # Reproducible Python script generator
├── frontend/                           # Vanilla HTML / CSS / ES Modules (works offline)
│   ├── index.html
│   ├── styles/main.css
│   └── js/
│       ├── app.js                      # Pillar tabs, Review studio, pinned bundle, workspace save/load
│       ├── api.js                      # Session-aware Fetch client
│       ├── chart.js                    # Interactive SVG power curve
│       └── views/
│           ├── power.js                # Power & sample size workbench & effect-size converter
│           ├── study_design.js         # Study design, Skeleton ANOVA & randomization workbench
│           └── analyze.js              # Analyze workbench & role-exclusion guards
└── tests/
    ├── test_power_parity.py
    ├── test_study_design_blocking.py
    ├── test_analyze_pass1.py
    ├── test_analyze_pass2.py
    ├── test_api_and_review.py
    └── test_numerical_stability.py
```
