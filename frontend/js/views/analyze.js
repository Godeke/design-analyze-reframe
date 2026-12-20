/** Analyze Pillar workbench controller (M1 Data + M2 Standard + M3 GLMs + M4 Generalized). */

import {
  deleteDataset,
  downloadAnalysisPlot,
  downloadAnalysisReport,
  fetchAnalysisPlotSvgText,
  fetchAnalyzeCatalog,
  fetchAnalyzeCode,
  fetchDatasets,
  fetchDatasetSummary,
  loadSampleDataset,
  runAnalyzeModel,
  uploadDatasetFile,
} from "../api.js";

function escapeHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function makeSelectField(id, label, options, selectedVal = "", includeEmpty = false, emptyLabel = "— None —") {
  const opts = [];
  if (includeEmpty) opts.push(`<option value="" ${selectedVal === "" ? "selected" : ""}>${escapeHtml(emptyLabel)}</option>`);
  for (const opt of options) {
    const val = typeof opt === "string" ? opt : opt.value;
    const lbl = typeof opt === "string" ? opt : opt.label;
    const sel = val === selectedVal ? "selected" : "";
    opts.push(`<option value="${escapeHtml(val)}" ${sel}>${escapeHtml(lbl)}</option>`);
  }
  return `
    <div class="field">
      <label for="${id}">${escapeHtml(label)}</label>
      <select id="${id}">${opts.join("")}</select>
    </div>`;
}

function makeCheckPills(name, label, options, checkedSet = new Set()) {
  const pills = options
    .map((opt) => {
      const checked = checkedSet.has(opt) ? "checked" : "";
      return `<label class="check-pill"><input type="checkbox" name="${name}" value="${escapeHtml(opt)}" ${checked} /><span>${escapeHtml(opt)}</span></label>`;
    })
    .join("");
  return `
    <div class="field">
      <label>${escapeHtml(label)}</label>
      <div class="check-pills">${pills || '<span class="muted small">No matching columns</span>'}</div>
    </div>`;
}

export async function initAnalyzeWorkbench({ onResultUpdated, onSendToDesign, onPinToReview }) {
  const state = {
    catalog: [],
    dataset: null,
    activeTableTab: "html",
    lastPayload: null,
    lastBundle: null,
  };

  const analysisSelect = document.getElementById("analysis_type");
  const dynamicFields = document.getElementById("analyze-dynamic-fields");
  const dsSelect = document.getElementById("dataset-select");
  const dsName = document.getElementById("ds-name");
  const dsMeta = document.getElementById("ds-meta");
  const dsUploadErr = document.getElementById("ds-upload-error");
  const analyzeErr = document.getElementById("analyze-error");
  const inspector = document.getElementById("dataset-inspector");

  // Populate grouped catalog dropdown
  state.catalog = await fetchAnalyzeCatalog();
  const grouped = new Map();
  for (const item of state.catalog) {
    if (!grouped.has(item.group)) grouped.set(item.group, []);
    grouped.get(item.group).push(item);
  }
  analysisSelect.innerHTML = "";
  for (const [grpName, items] of grouped.entries()) {
    const og = document.createElement("optgroup");
    og.label = grpName;
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      og.appendChild(opt);
    }
    analysisSelect.appendChild(og);
  }
  analysisSelect.value = "anova";

  function getNumericCols() {
    if (!state.dataset) return [];
    return state.dataset.variables
      .filter((v) => v.inferred_type === "numeric" || (v.inferred_type === "binary" && /^(int|float|uint|bool)/i.test(v.dtype)))
      .map((v) => v.name);
  }

  function getGroupingCols() {
    if (!state.dataset) return [];
    return state.dataset.variables
      .filter(
        (v) =>
          v.measurement_level === "nominal" ||
          v.measurement_level === "ordinal" ||
          v.inferred_type === "categorical" ||
          v.inferred_type === "binary" ||
          (v.levels && v.levels.length >= 2 && v.levels.length <= 50) ||
          (v.value_labels && Object.keys(v.value_labels).length >= 2)
      )
      .map((v) => v.name);
  }

  function getNominalOrdinalVars() {
    if (!state.dataset) return [];
    return state.dataset.variables.filter(
      (v) =>
        v.measurement_level === "nominal" ||
        v.measurement_level === "ordinal" ||
        v.inferred_type === "categorical" ||
        v.inferred_type === "binary" ||
        (v.levels && v.levels.length >= 2 && v.levels.length <= 50)
    );
  }

  function getMultiClassCols() {
    if (!state.dataset) return [];
    const multi = state.dataset.variables
      .filter((v) => !v.name.endsWith("_id") && v.levels && v.levels.length >= 3 && v.levels.length <= 20)
      .map((v) => v.name);
    return multi.length ? multi : getGroupingCols();
  }

  function getColsByType(types) {
    if (!state.dataset) return [];
    return state.dataset.variables.filter((v) => types.includes(v.inferred_type)).map((v) => v.name);
  }

  function allCols() {
    return state.dataset ? state.dataset.variables.map((v) => v.name) : [];
  }

  function pickDefault(preferredList, fallbackList) {
    const avail = new Set(allCols());
    for (const name of preferredList) {
      if (avail.has(name)) return name;
    }
    return fallbackList[0] || allCols()[0] || "";
  }

  function getIntFactorCols() {
    if (!state.dataset) return [];
    return state.dataset.variables
      .filter(
        (v) =>
          (v.inferred_type === "numeric" || v.inferred_type === "binary") &&
          ((v.levels && v.levels.length >= 2 && v.levels.length <= 20) ||
            (v.value_labels && Object.keys(v.value_labels).length >= 2))
      )
      .map((v) => v.name);
  }

  function formatValueLabelsPreview(valLabels) {
    if (!valLabels || !Object.keys(valLabels).length) return "";
    const pairs = Object.entries(valLabels)
      .slice(0, 4)
      .map(([k, v]) => `${k}=${v}`);
    const more = Object.keys(valLabels).length > 4 ? "…" : "";
    return ` [${pairs.join(", ")}${more}]`;
  }

  function renderDatasetBar(summary) {
    state.dataset = summary;
    dsName.textContent = summary.name;
    dsMeta.textContent = ` · ${summary.n_rows.toLocaleString()} rows × ${summary.n_cols} columns (${summary.source_format.toUpperCase()})`;

    // Variables inspector table (including measurement level & SPSS/Stata value labels)
    const varRows = summary.variables
      .map((v) => {
        const lblText = (v.label || "—") + formatValueLabelsPreview(v.value_labels);
        const meas = v.measurement_level || "scale";
        return `
        <tr>
          <td><strong>${escapeHtml(v.name)}</strong></td>
          <td><span class="type-badge">${escapeHtml(meas)}</span></td>
          <td>${v.n_unique}</td>
          <td>${v.n_missing}</td>
          <td>${escapeHtml(lblText)}</td>
        </tr>`;
      })
      .join("");
    document.getElementById("ds-variables-table").innerHTML = `
      <table class="mini-table">
        <thead><tr><th>Column</th><th>Level</th><th>Unique</th><th>Missing</th><th>Label &amp; Value Labels (SPSS/SAS/Stata)</th></tr></thead>
        <tbody>${varRows}</tbody>
      </table>`;

    // Data preview table
    const cols = summary.variables.map((v) => v.name);
    const prevHead = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const prevBody = summary.preview_rows
      .map((r) => `<tr>${cols.map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`).join("")}</tr>`)
      .join("");
    document.getElementById("ds-preview-table").innerHTML = `
      <table class="mini-table">
        <thead><tr>${prevHead}</tr></thead>
        <tbody>${prevBody}</tbody>
      </table>`;

    renderDynamicFields();
  }

  async function refreshDatasetDropdown(selectedId) {
    const info = await fetchDatasets();
    dsSelect.innerHTML = "";
    for (const d of info.loaded) {
      const opt = document.createElement("option");
      opt.value = d.dataset_id;
      opt.textContent = `${d.name} (${d.n_rows}×${d.n_cols})`;
      if (d.dataset_id === selectedId) opt.selected = true;
      dsSelect.appendChild(opt);
    }
  }

  function renderDynamicFields() {
    if (!state.dataset) return;
    const type = analysisSelect.value;
    const numCols = getNumericCols();
    const catCols = getGroupingCols();
    const intFactorCols = getIntFactorCols();
    const multiClassCols = getMultiClassCols();
    const cols = allCols();
    const idCandidates = state.dataset.variables
      .filter((v) => v.n_unique >= 3 && v.n_unique < state.dataset.n_rows)
      .map((v) => v.name);

    const pushForceCategorical = () => {
      if (intFactorCols.length) {
        htmlParts.push(
          makeCheckPills("categorical_predictors", "Treat Numeric / Coded Columns as Factors (optional)", intFactorCols, new Set())
        );
      }
    };

    const htmlParts = [];

    if (type === "descriptives") {
      const defVars = new Set(numCols.filter((c) => !c.startsWith("scale_")).slice(0, 4));
      htmlParts.push(makeCheckPills("outcomes", "Numeric Variables", numCols, defVars));
      htmlParts.push(makeSelectField("opt_group_var", "Optional Stratify / Group By", catCols, "", true));
    } else if (type === "crosstabs") {
      const nomOrdVars = getNominalOrdinalVars();
      const nomOrdNames = nomOrdVars.map((v) => v.name);
      const nomOrdPills = (pillName, label, checkedSet, extraHeader = "") => {
        const pills = nomOrdVars
          .map((v) => {
            const checked = checkedSet.has(v.name) ? "checked" : "";
            const tag = v.measurement_level === "ordinal" ? "ord" : "nom";
            return `<label class="check-pill" title="${escapeHtml(v.label || v.name)} (${tag}, ${v.n_unique} levels)"><input type="checkbox" name="${pillName}" value="${escapeHtml(v.name)}" ${checked} /><span>${escapeHtml(v.name)} <em style="opacity:.65;font-size:10.5px;">(${tag})</em></span></label>`;
          })
          .join("");
        return `
          <div class="field">
            <div class="label-between">
              <label>${label}</label>
              ${extraHeader}
            </div>
            <div class="check-pills">${pills || '<span class="muted small">No nominal or ordinal columns detected</span>'}</div>
          </div>`;
      };

      const defRows = new Set(["treatment", "site", "group"].filter((c) => nomOrdNames.includes(c)));
      if (!defRows.size && nomOrdNames.length) defRows.add(nomOrdNames[0]);
      const defCols = new Set(["remission", "improvement_ordinal", "binary_success"].filter((c) => nomOrdNames.includes(c) && !defRows.has(c)));
      if (!defCols.size && nomOrdNames.length > 1) {
        const second = nomOrdNames.find((c) => !defRows.has(c));
        if (second) defCols.add(second);
      }

      const rowBtns = `<span class="btn-group" style="gap:6px;"><button type="button" class="link-btn" id="xt-all-pairs-btn">All Nominal &amp; Ordinal</button><button type="button" class="link-btn" id="xt-clear-cols-btn">Clear Cols</button></span>`;
      htmlParts.push(nomOrdPills("row_vars", "Row Variable(s) (Nominal & Ordinal)", defRows, rowBtns));
      htmlParts.push(nomOrdPills("col_vars", "Column Variable(s) (leave empty for all-pairs across Rows)", defCols));
      htmlParts.push(
        makeSelectField(
          "opt_layer_var",
          "Optional Layer / Stratify Variable (3-Way Tables)",
          nomOrdNames,
          "",
          true,
          "— None (2-Way Tables) —"
        )
      );
      const cellOptions = [
        { val: "row_pct", lbl: "Row %" },
        { val: "col_pct", lbl: "Col %" },
        { val: "total_pct", lbl: "Total %" },
        { val: "expected", lbl: "Expected" },
        { val: "std_resid", lbl: "Std. Residuals (z)" },
      ];
      const cellPills = cellOptions
        .map(
          (o) =>
            `<label class="check-pill"><input type="checkbox" name="crosstab_cells" value="${o.val}" ${o.val === "row_pct" ? "checked" : ""} /><span>${o.lbl}</span></label>`
        )
        .join("");
      htmlParts.push(`<div class="field"><label>Cell Display (Observed Counts +)</label><div class="check-pills">${cellPills}</div></div>`);
    } else if (type === "t_independent" || type === "mann_whitney") {
      const defOut = new Set([pickDefault(["post_score", "outcome"], numCols)].filter(Boolean));
      htmlParts.push(makeCheckPills("outcomes", "Outcome Variable(s) (select 1 or more)", numCols, defOut));
      htmlParts.push(
        makeSelectField(
          "opt_group_var",
          "Grouping Variable (optional)",
          catCols,
          pickDefault(["treatment", "group", "site", "remission"], catCols),
          true,
          "— None (Ungrouped Summary) —"
        )
      );
      htmlParts.push(`<div id="define-groups-row" class="subpanel hidden"></div>`);
      if (type === "t_independent") {
        htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_equal_var" /> Assume equal variances (Student's t; unchecked = Welch's t)</label></div>`);
      }
    } else if (type === "t_paired" || type === "wilcoxon") {
      htmlParts.push(makeSelectField("opt_var1", "Variable 1 (e.g., Post)", numCols, pickDefault(["post_score"], numCols)));
      htmlParts.push(makeSelectField("opt_var2", "Variable 2 (e.g., Baseline)", numCols, pickDefault(["baseline_score"], numCols.slice(1))));
    } else if (type === "t_one_sample") {
      const defOut = new Set([pickDefault(["post_score", "outcome"], numCols)].filter(Boolean));
      htmlParts.push(makeCheckPills("outcomes", "Outcome Variable(s) (select 1 or more)", numCols, defOut));
      htmlParts.push(`<div class="field"><label for="opt_mu0">Null Hypothesis Mean (μ₀)</label><input id="opt_mu0" type="number" step="0.5" value="50" /></div>`);
    } else if (type === "kruskal_wallis") {
      const defOut = new Set([pickDefault(["post_score", "improvement_ordinal", "outcome"], numCols)].filter(Boolean));
      htmlParts.push(makeCheckPills("outcomes", "Outcome Variable(s) (select 1 or more)", numCols, defOut));
      htmlParts.push(
        makeSelectField(
          "opt_group_var",
          "Grouping Factor (optional)",
          catCols,
          pickDefault(["treatment", "group", "site"], catCols),
          true,
          "— None (Ungrouped Summary) —"
        )
      );
    } else if (type === "correlation") {
      const defCorr = new Set(
        ["baseline_score", "post_score", "biomarker_b", "time", "outcome"]
          .filter((c) => numCols.includes(c))
          .slice(0, 2)
      );
      if (defCorr.size < 2) numCols.slice(0, 2).forEach((c) => defCorr.add(c));
      htmlParts.push(
        makeCheckPills("outcomes", "Numeric Variables (2 = Bivariate Scatter; 3+ = Correlation Matrix)", numCols, defCorr)
      );
      htmlParts.push(
        makeSelectField("opt_corr_method", "Correlation Method", [
          { value: "pearson", label: "Pearson's r (Parametric)" },
          { value: "spearman", label: "Spearman's ρ_s (Non-Parametric)" },
          { value: "kendall", label: "Kendall's τ_b (Rank)" },
        ])
      );
    } else if (type === "chi_square") {
      htmlParts.push(makeSelectField("opt_var1", "Row Variable", catCols, pickDefault(["treatment", "group"], catCols)));
      htmlParts.push(makeSelectField("opt_var2", "Column Variable", catCols, pickDefault(["remission", "binary_success", "site"], catCols.slice(1))));
    } else if (type === "reliability") {
      const scaleCols = numCols.filter((c) => c.startsWith("scale_"));
      const defItems = new Set(scaleCols.length >= 2 ? scaleCols : numCols.slice(0, 4));
      htmlParts.push(makeCheckPills("items", "Scale Items (≥ 2 numeric columns)", numCols, defItems));
    } else if (type === "anova") {
      htmlParts.push(makeSelectField("opt_outcome", "Dependent Variable", numCols, pickDefault(["post_score", "outcome"], numCols)));
      const defFact = new Set([pickDefault(["treatment", "group"], catCols)].filter(Boolean));
      htmlParts.push(makeCheckPills("categorical_predictors", "Grouping Factors (One-Way or Factorial)", catCols, defFact));
      htmlParts.push(
        makeCheckPills(
          "blocking_factors",
          "Blocking Factor(s) — Additive Nuisance Controls (RCBD / Latin Square)",
          catCols,
          new Set()
        )
      );
      htmlParts.push(makeCheckPills("covariates", "Optional Covariates (ANCOVA)", numCols, new Set()));
      htmlParts.push(`
        <div class="field-row">
          ${makeSelectField("opt_ss_type", "Sums of Squares", [
            { value: "3", label: "Type III (SPSS default)" },
            { value: "2", label: "Type II" },
            { value: "1", label: "Type I (Sequential)" },
          ], "3")}
          ${makeSelectField("opt_posthoc", "Post-Hoc Pairwise", [
            { value: "tukey", label: "Tukey HSD" },
            { value: "games_howell", label: "Games–Howell (Unequal Var)" },
            { value: "holm", label: "Holm–Bonferroni" },
            { value: "none", label: "None" },
          ], "tukey")}
        </div>
        <div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include treatment factor interactions (blocks stay additive)</label></div>`);
    } else if (type === "rm_anova") {
      htmlParts.push(makeSelectField("opt_outcome", "Repeated Outcome Variable (Y)", numCols, pickDefault(["outcome", "post_score"], numCols)));
      htmlParts.push(makeSelectField("opt_cluster_var", "Subject / Participant ID", idCandidates.length ? idCandidates : cols, pickDefault(["subject_id", "clinic_id"], idCandidates)));
      htmlParts.push(makeSelectField("opt_time_var", "Within-Subject Factor (Wave / Condition)", catCols.length ? catCols : cols, pickDefault(["time", "site"], catCols)));
      htmlParts.push(makeSelectField("opt_between_var", "Optional Between-Subjects Factor (Mixed RM)", catCols, pickDefault(["group"], []), true, "— None (Pure Within-Subjects) —"));
    } else if (type === "manova") {
      const defOuts = new Set(["post_score", "biomarker_b"].filter((c) => numCols.includes(c)));
      if (defOuts.size < 2) numCols.slice(0, 2).forEach((c) => defOuts.add(c));
      htmlParts.push(makeCheckPills("outcomes", "Dependent Outcomes (≥ 2)", numCols, defOuts));
      const defPreds = new Set([pickDefault(["treatment", "group"], cols)].filter(Boolean));
      htmlParts.push(makeCheckPills("predictors", "Factors / Covariates", cols.filter((c) => !c.endsWith("_id")), defPreds));
      htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);
    } else if (type === "ols" || type === "robust_lm" || type === "quantile_reg" || type === "wls") {
      const defOutcome = pickDefault(["post_score", "outcome"], numCols);
      htmlParts.push(makeSelectField("opt_outcome", "Outcome Variable (Y)", numCols, defOutcome));
      const nonId = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(
        ["baseline_score", "treatment", "age", "time", "group", "covariate"]
          .filter((c) => nonId.includes(c) && c !== defOutcome)
          .slice(0, 3)
      );
      if (!defPreds.size) {
        const firstValid = nonId.find((c) => c !== defOutcome);
        if (firstValid) defPreds.add(firstValid);
      }
      htmlParts.push(makeCheckPills("predictors", "Predictors (Numeric or Categorical)", nonId, defPreds));
      pushForceCategorical();
      htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);

      if (type === "robust_lm") {
        htmlParts.push(
          makeSelectField("opt_robust_norm", "M-Estimator Norm", [
            { value: "huber", label: "Huber's T (Balanced default)" },
            { value: "tukey", label: "Tukey's Biweight (Redescending)" },
            { value: "hampel", label: "Hampel's 17A" },
            { value: "andrew", label: "Andrew's Wave" },
          ])
        );
      } else if (type === "quantile_reg") {
        htmlParts.push(`<div class="field"><label for="opt_quantiles">Quantiles (τ, comma-separated)</label><input id="opt_quantiles" type="text" value="0.25, 0.50, 0.75" /></div>`);
      } else if (type === "wls") {
        htmlParts.push(makeSelectField("opt_weight_var", "Weight Variable (leave None for automatic FGLS)", numCols, "", true));
      }
    } else if (type === "mixed_lm") {
      htmlParts.push(makeSelectField("opt_outcome", "Outcome Variable (Y)", numCols, pickDefault(["outcome", "post_score"], numCols)));
      htmlParts.push(makeSelectField("opt_cluster_var", "Cluster / Subject ID (Random Intercept)", idCandidates.length ? idCandidates : cols, pickDefault(["subject_id", "clinic_id"], idCandidates)));
      const predPool = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(["time", "group", "covariate", "treatment", "baseline_score"].filter((c) => predPool.includes(c)).slice(0, 3));
      htmlParts.push(makeCheckPills("predictors", "Fixed-Effect Predictors", predPool, defPreds));
      pushForceCategorical();
      htmlParts.push(makeSelectField("opt_random_slope", "Optional Random Slope Variable", numCols, "", true));
      htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include fixed-effect interactions</label></div>`);
    } else if (type === "glm") {
      htmlParts.push(makeSelectField("opt_outcome", "Outcome Variable (Y)", numCols, pickDefault(["remission", "healthcare_cost", "adverse_events", "binary_success"], numCols)));
      const predPool = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(["treatment", "age", "baseline_score", "time", "group"].filter((c) => predPool.includes(c)).slice(0, 3));
      htmlParts.push(makeCheckPills("predictors", "Predictors", predPool, defPreds));
      pushForceCategorical();
      htmlParts.push(makeSelectField("opt_offset_var", "Optional Offset / Exposure Variable", numCols, "", true));
      htmlParts.push(`
        <div class="field-row">
          ${makeSelectField("opt_glm_family", "Distribution Family", [
            { value: "binomial", label: "Binomial (Binary / Logistic)" },
            { value: "poisson", label: "Poisson (Counts)" },
            { value: "negative_binomial", label: "Negative Binomial (Overdispersed)" },
            { value: "gamma", label: "Gamma (Positive Skewed)" },
            { value: "inverse_gaussian", label: "Inverse Gaussian (Heavy Right Skew)" },
            { value: "tweedie", label: "Tweedie (Zero-Mass + Skewed)" },
            { value: "gaussian", label: "Gaussian (Normal)" },
          ], "binomial")}
          ${makeSelectField("opt_glm_link", "Link Function", [
            { value: "auto", label: "Canonical (Auto)" },
            { value: "logit", label: "Logit" },
            { value: "probit", label: "Probit" },
            { value: "cloglog", label: "Complementary Log-Log" },
            { value: "log", label: "Log" },
            { value: "identity", label: "Identity" },
            { value: "inverse", label: "Inverse" },
          ], "auto")}
        </div>
        <div class="field-row">
          <div class="field hidden" id="wrap_tweedie_power"><label for="opt_tweedie_power">Tweedie Power (p ∈ [1, 2])</label><input id="opt_tweedie_power" type="number" step="0.1" min="1.0" max="2.0" value="1.5" /></div>
          <div class="field hidden" id="wrap_nb_alpha"><label for="opt_nb_alpha">NB Dispersion (α)</label><input id="opt_nb_alpha" type="number" step="0.2" min="0.05" max="20" value="1.0" /></div>
        </div>
        <div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);
    } else if (type === "ordinal_reg" || type === "multinomial_logit") {
      htmlParts.push(
        makeSelectField(
          "opt_outcome",
          type === "ordinal_reg" ? "Ordered Outcome (≥ 3 levels, e.g., Likert)" : "Categorical Outcome (≥ 3 classes)",
          multiClassCols,
          pickDefault(type === "ordinal_reg" ? ["improvement_ordinal"] : ["treatment", "improvement_ordinal"], multiClassCols)
        )
      );
      const predPool = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(["treatment", "baseline_score", "age"].filter((c) => predPool.includes(c)).slice(0, 2));
      htmlParts.push(makeCheckPills("predictors", "Predictors", predPool, defPreds));
      pushForceCategorical();
      htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);
      if (type === "ordinal_reg") {
        htmlParts.push(
          makeSelectField("opt_ordinal_link", "Link Function", [
            { value: "logit", label: "Logit (Proportional Odds)" },
            { value: "probit", label: "Probit (Ordered Probit)" },
          ])
        );
      }
    } else if (type === "zero_inflated") {
      htmlParts.push(makeSelectField("opt_outcome", "Zero-Inflated Count Outcome", numCols, pickDefault(["adverse_events"], numCols)));
      const predPool = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(["treatment", "age"].filter((c) => predPool.includes(c)));
      htmlParts.push(makeCheckPills("predictors", "Count-Model Predictors", predPool, defPreds));
      htmlParts.push(makeCheckPills("inflation_predictors", "Zero-Inflation Predictors (leave empty = intercept-only)", predPool, new Set()));
      pushForceCategorical();
      htmlParts.push(makeSelectField("opt_offset_var", "Optional Offset / Exposure Variable", numCols, "", true));
      htmlParts.push(`<div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);
      htmlParts.push(
        makeSelectField("opt_zi_dist", "Count Distribution", [
          { value: "poisson", label: "Zero-Inflated Poisson (ZIP)" },
          { value: "negative_binomial", label: "Zero-Inflated Negative Binomial (ZINB)" },
        ])
      );
    } else if (type === "gee") {
      htmlParts.push(makeSelectField("opt_outcome", "Outcome Variable", numCols, pickDefault(["binary_success", "outcome", "remission"], numCols)));
      htmlParts.push(makeSelectField("opt_cluster_var", "Cluster / Subject ID", idCandidates.length ? idCandidates : cols, pickDefault(["subject_id", "clinic_id"], idCandidates)));
      htmlParts.push(makeSelectField("opt_time_var", "Optional Within-Cluster Time / Order Variable (AR1)", cols, pickDefault(["time"], []), true, "— Preserve Dataset Row Order —"));
      const predPool = cols.filter((c) => !c.endsWith("_id"));
      const defPreds = new Set(["time", "group", "covariate", "treatment", "age"].filter((c) => predPool.includes(c)).slice(0, 3));
      htmlParts.push(makeCheckPills("predictors", "Population-Averaged Predictors", predPool, defPreds));
      pushForceCategorical();
      htmlParts.push(makeSelectField("opt_offset_var", "Optional Offset / Exposure Variable", numCols, "", true));
      htmlParts.push(`
        <div class="field-row">
          ${makeSelectField("opt_glm_family", "Distribution Family", [
            { value: "binomial", label: "Binomial (Logistic)" },
            { value: "gaussian", label: "Gaussian (Continuous)" },
            { value: "poisson", label: "Poisson (Counts)" },
            { value: "gamma", label: "Gamma (Positive Skewed)" },
          ], "binomial")}
          ${makeSelectField("opt_gee_cov", "Working Correlation", [
            { value: "exchangeable", label: "Exchangeable" },
            { value: "ar1", label: "AR(1) Autoregressive" },
            { value: "independence", label: "Independence" },
          ], "exchangeable")}
        </div>
        <div class="field"><label class="checkbox-inline"><input type="checkbox" id="opt_interactions" /> Include interactions</label></div>`);
    }

    dynamicFields.innerHTML = htmlParts.join("");
    renderDefineGroupsPicker();
    syncGlmExtras();
    syncRoleExclusions();
  }

  function syncGlmExtras() {
    const fam = valOf("opt_glm_family");
    const tw = document.getElementById("wrap_tweedie_power");
    const nb = document.getElementById("wrap_nb_alpha");
    if (tw) tw.classList.toggle("hidden", fam !== "tweedie");
    if (nb) nb.classList.toggle("hidden", fam !== "negative_binomial");
  }

  function renderDefineGroupsPicker() {
    const box = document.getElementById("define-groups-row");
    if (!box || !state.dataset) return;
    const grpCol = valOf("opt_group_var");
    if (!grpCol) {
      box.innerHTML = "";
      box.classList.add("hidden");
      return;
    }
    const varInfo = state.dataset.variables.find((v) => v.name === grpCol);
    const levels = varInfo?.levels || [];
    if (levels.length <= 2) {
      box.innerHTML = "";
      box.classList.add("hidden");
      return;
    }
    const prev1 = valOf("opt_group_level_1");
    const prev2 = valOf("opt_group_level_2");
    const sel1 = levels.includes(prev1) ? prev1 : levels[0];
    const sel2 = levels.includes(prev2) && prev2 !== sel1 ? prev2 : (levels[1] || levels[0]);
    const valLabels = varInfo?.value_labels || {};
    const levelOpts = levels.map((lv) => ({
      value: lv,
      label: valLabels[lv] ? `${valLabels[lv]} (${lv})` : lv,
    }));
    box.innerHTML = `
      <div class="field-row">
        ${makeSelectField("opt_group_level_1", `Group 1 (${grpCol})`, levelOpts, sel1)}
        ${makeSelectField("opt_group_level_2", `Group 2 (${grpCol})`, levelOpts, sel2)}
      </div>
      <span class="hint">Showing ${levels.length} levels of <strong>${escapeHtml(grpCol)}</strong> — pick any two groups to compare (SPSS Define Groups).</span>`;
    box.classList.remove("hidden");
  }

  function setCheckPillsExcluded(pillName, excludedMap) {
    dynamicFields.querySelectorAll(`input[name="${pillName}"]`).forEach((inp) => {
      const reason = excludedMap.get(inp.value);
      const pill = inp.closest(".check-pill");
      if (reason) {
        inp.checked = false;
        inp.disabled = true;
        if (pill) {
          pill.classList.add("is-disabled");
          pill.title = reason;
        }
      } else {
        inp.disabled = false;
        if (pill) {
          pill.classList.remove("is-disabled");
          pill.removeAttribute("title");
        }
      }
    });
  }

  function setSelectOptionsExcluded(selectId, excludedSet) {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    Array.from(sel.options).forEach((opt) => {
      if (!opt.value) {
        opt.disabled = false;
        return;
      }
      opt.disabled = excludedSet.has(opt.value);
    });
    if (sel.value && excludedSet.has(sel.value)) {
      const fallback = Array.from(sel.options).find((o) => !o.disabled);
      if (fallback) sel.value = fallback.value;
    }
  }

  function syncRoleExclusions() {
    const outcome = valOf("opt_outcome");
    const groupVar = valOf("opt_group_var");
    const clusterVar = valOf("opt_cluster_var");
    const var1 = valOf("opt_var1");
    const var2 = valOf("opt_var2");

    // 1. Outcome vs Grouping / Cluster / Weight / Offset / Time / Between / Random Slope selects
    if (outcome) {
      setSelectOptionsExcluded("opt_group_var", new Set([outcome]));
      setSelectOptionsExcluded("opt_cluster_var", new Set([outcome]));
      setSelectOptionsExcluded("opt_weight_var", new Set([outcome]));
      setSelectOptionsExcluded("opt_offset_var", new Set([outcome]));
      if (analysisSelect.value === "rm_anova") {
        setSelectOptionsExcluded("opt_time_var", new Set([outcome, clusterVar].filter(Boolean)));
        setSelectOptionsExcluded("opt_between_var", new Set([outcome, clusterVar, valOf("opt_time_var")].filter(Boolean)));
      }
    }
    if (outcome || clusterVar) {
      const slopeExcl = new Set([outcome, clusterVar].filter(Boolean));
      setSelectOptionsExcluded("opt_random_slope", slopeExcl);
    }

    // 2. Pairwise tests (paired t, Wilcoxon, correlation, chi-square): var1 != var2
    if (var1) setSelectOptionsExcluded("opt_var2", new Set([var1]));
    const updatedVar2 = valOf("opt_var2");
    if (updatedVar2) setSelectOptionsExcluded("opt_var1", new Set([updatedVar2]));

    // 2b. Define Groups (Group 1 != Group 2 for multi-level t-test / Mann-Whitney)
    const gl1 = valOf("opt_group_level_1");
    if (gl1) setSelectOptionsExcluded("opt_group_level_2", new Set([gl1]));
    const gl2 = valOf("opt_group_level_2");
    if (gl2) setSelectOptionsExcluded("opt_group_level_1", new Set([gl2]));

    // 3. Checkbox pills: Grouping Factors cannot include Outcome or any checked Blocking Factor
    const factorExcl = new Map();
    if (outcome) factorExcl.set(outcome, "Ineligible: selected as Dependent Variable");
    for (const b of checkedValues("blocking_factors")) {
      factorExcl.set(b, "Ineligible: already selected as an additive Blocking Factor");
    }
    setCheckPillsExcluded("categorical_predictors", factorExcl);

    // 3b. Checkbox pills: Blocking Factors cannot include Outcome or any checked Grouping Factor
    const blockExcl = new Map();
    if (outcome) blockExcl.set(outcome, "Ineligible: selected as Dependent Variable");
    for (const f of checkedValues("categorical_predictors")) {
      blockExcl.set(f, "Ineligible: already selected as a Grouping Factor");
    }
    setCheckPillsExcluded("blocking_factors", blockExcl);

    // 4. Checkbox pills: Covariates cannot include Outcome, Grouping Factor, OR Blocking Factor
    const covExcl = new Map();
    if (outcome) covExcl.set(outcome, "Ineligible: selected as Dependent Variable");
    for (const f of checkedValues("categorical_predictors")) {
      covExcl.set(f, "Ineligible: already selected as a Grouping Factor");
    }
    for (const b of checkedValues("blocking_factors")) {
      covExcl.set(b, "Ineligible: already selected as a Blocking Factor");
    }
    setCheckPillsExcluded("covariates", covExcl);

    // 5. Checkbox pills: Predictors & Zero-Inflation predictors cannot include Outcome, Cluster ID, Offset, or checked MANOVA Outcomes
    const predExcl = new Map();
    if (outcome) predExcl.set(outcome, "Ineligible: selected as Outcome Variable");
    if (clusterVar) predExcl.set(clusterVar, "Ineligible: selected as Cluster / Subject ID");
    const offsetVar = valOf("opt_offset_var");
    if (offsetVar) predExcl.set(offsetVar, "Ineligible: selected as Offset Variable");
    for (const y of checkedValues("outcomes")) {
      predExcl.set(y, "Ineligible: selected as a Dependent Outcome");
    }
    setCheckPillsExcluded("predictors", predExcl);
    setCheckPillsExcluded("inflation_predictors", predExcl);

    // 6. Descriptives & Multi-outcome group tests: Outcomes cannot include the active Grouping variable
    if (["descriptives", "t_independent", "mann_whitney", "kruskal_wallis"].includes(analysisSelect.value)) {
      const grpExcl = new Map();
      if (groupVar) grpExcl.set(groupVar, "Ineligible: selected as Grouping Variable");
      setCheckPillsExcluded("outcomes", grpExcl);
    }

    // 7. Crosstabs: Layer variable cannot also be checked in Row or Column variables
    if (analysisSelect.value === "crosstabs") {
      const layerVar = valOf("opt_layer_var");
      const layerExcl = new Map();
      if (layerVar) layerExcl.set(layerVar, "Ineligible: selected as Layer / Stratify variable");
      setCheckPillsExcluded("row_vars", layerExcl);
      setCheckPillsExcluded("col_vars", layerExcl);
    }
  }

  function checkedValues(name) {
    return Array.from(dynamicFields.querySelectorAll(`input[name="${name}"]:checked`)).map((el) => el.value);
  }

  function valOf(id) {
    const el = document.getElementById(id);
    return el ? el.value : null;
  }

  function buildAnalyzePayload() {
    const type = analysisSelect.value;
    const payload = {
      dataset_id: state.dataset.dataset_id,
      analysis_type: type,
      alpha: parseFloat(document.getElementById("analyze_alpha").value) || 0.05,
    };

    const outcome = valOf("opt_outcome");
    if (outcome) payload.outcome = outcome;
    const groupVar = valOf("opt_group_var");
    if (groupVar) payload.group_var = groupVar;
    const gl1 = valOf("opt_group_level_1");
    const gl2 = valOf("opt_group_level_2");
    if (gl1 && gl2) {
      payload.group_level_1 = gl1;
      payload.group_level_2 = gl2;
    }
    const var1 = valOf("opt_var1");
    if (var1) payload.var1 = var1;
    const var2 = valOf("opt_var2");
    if (var2) payload.var2 = var2;
    const clusterVar = valOf("opt_cluster_var");
    if (clusterVar) payload.cluster_var = clusterVar;
    const timeVar = valOf("opt_time_var");
    if (timeVar) payload.time_var = timeVar;
    const betweenVar = valOf("opt_between_var");
    if (betweenVar) payload.between_var = betweenVar;
    const randSlope = valOf("opt_random_slope");
    if (randSlope) payload.random_slope_var = randSlope;
    const weightVar = valOf("opt_weight_var");
    if (weightVar) payload.weight_var = weightVar;
    const offsetVar = valOf("opt_offset_var");
    if (offsetVar) payload.offset_var = offsetVar;
    const layerVar = valOf("opt_layer_var");
    if (layerVar) payload.layer_var = layerVar;

    const outcomes = checkedValues("outcomes");
    if (outcomes.length) payload.outcomes = outcomes;
    const rowVars = checkedValues("row_vars");
    if (rowVars.length) payload.row_vars = rowVars;
    const colVars = checkedValues("col_vars");
    if (colVars.length) payload.col_vars = colVars;
    const xtCells = checkedValues("crosstab_cells");
    if (type === "crosstabs") payload.crosstab_cells = xtCells;
    const predictors = checkedValues("predictors").filter((p) => p !== outcome);
    if (predictors.length) payload.predictors = predictors;
    const inflPreds = checkedValues("inflation_predictors").filter((p) => p !== outcome);
    if (inflPreds.length) payload.inflation_predictors = inflPreds;
    const catPreds = checkedValues("categorical_predictors").filter((p) => p !== outcome);
    if (catPreds.length) payload.categorical_predictors = catPreds;
    const blockFactors = checkedValues("blocking_factors").filter((b) => b !== outcome);
    if (blockFactors.length) payload.blocking_factors = blockFactors;
    const covs = checkedValues("covariates").filter((p) => p !== outcome);
    if (covs.length) payload.covariates = covs;
    const items = checkedValues("items");
    if (items.length) payload.items = items;

    const eqVar = document.getElementById("opt_equal_var");
    if (eqVar) payload.equal_var = eqVar.checked;
    const inter = document.getElementById("opt_interactions");
    if (inter) payload.include_interactions = inter.checked;
    if (valOf("opt_mu0") !== null) payload.mu0 = parseFloat(valOf("opt_mu0"));
    if (valOf("opt_corr_method")) payload.corr_method = valOf("opt_corr_method");
    if (valOf("opt_ss_type")) payload.ss_type = parseInt(valOf("opt_ss_type"), 10);
    if (valOf("opt_posthoc")) payload.posthoc = valOf("opt_posthoc");
    if (valOf("opt_robust_norm")) payload.robust_norm = valOf("opt_robust_norm");
    if (valOf("opt_quantiles")) {
      const qs = valOf("opt_quantiles")
        .split(",")
        .map((s) => parseFloat(s.trim()))
        .filter((n) => !Number.isNaN(n) && n > 0 && n < 1);
      if (qs.length) payload.quantiles = qs;
    }
    if (valOf("opt_glm_family")) payload.glm_family = valOf("opt_glm_family");
    if (valOf("opt_glm_link")) payload.glm_link = valOf("opt_glm_link");
    if (valOf("opt_tweedie_power")) payload.tweedie_var_power = parseFloat(valOf("opt_tweedie_power"));
    if (valOf("opt_nb_alpha")) payload.nb_alpha = parseFloat(valOf("opt_nb_alpha"));
    if (valOf("opt_ordinal_link")) payload.ordinal_link = valOf("opt_ordinal_link");
    if (valOf("opt_zi_dist")) payload.zero_inflated_dist = valOf("opt_zi_dist");
    if (valOf("opt_gee_cov")) payload.gee_cov_struct = valOf("opt_gee_cov");

    return payload;
  }

  async function renderResults(payload, bundle) {
    const { result, tables } = bundle;
    document.getElementById("analyze-empty-state").classList.add("hidden");
    document.getElementById("analyze-results-wrap").classList.remove("hidden");

    // KPIs
    const kpiGrid = document.getElementById("analyze-kpi-grid");
    kpiGrid.innerHTML = result.kpis
      .map(
        (k, idx) => `
        <div class="card kpi-card ${idx === 0 ? "kpi-primary" : ""}">
          <span class="kpi-label">${escapeHtml(k.label)}</span>
          <span class="kpi-value">${escapeHtml(k.value)}</span>
          <span class="kpi-sub">${escapeHtml(k.sub)}</span>
        </div>`
      )
      .join("");

    // Design Bridge bar
    const bridgeBar = document.getElementById("design-bridge-bar");
    if (result.design_bridge) {
      bridgeBar.classList.remove("hidden");
      document.getElementById("bridge-desc").textContent = ` ${result.design_bridge.effect_label} at N = ${result.design_bridge.total_n.toLocaleString()}`;
    } else {
      bridgeBar.classList.add("hidden");
    }

    // Notes
    const notesEl = document.getElementById("analyze-notes");
    notesEl.innerHTML = "";
    if (result.notes && result.notes.length) {
      notesEl.classList.remove("hidden");
      for (const n of result.notes) {
        const div = document.createElement("div");
        div.className = "note-item";
        div.textContent = n;
        notesEl.appendChild(div);
      }
    } else {
      notesEl.classList.add("hidden");
    }

    // Assumptions
    const assumpCard = document.getElementById("analyze-assumptions-card");
    const assumpList = document.getElementById("analyze-assumptions-list");
    if (result.assumptions && result.assumptions.length) {
      assumpCard.classList.remove("hidden");
      assumpList.innerHTML = result.assumptions
        .map(
          (a) => `
          <div class="assumption-item status-${escapeHtml(a.status)}">
            <div class="assumption-head">
              <span>${escapeHtml(a.name)}</span>
              <span>${escapeHtml(a.statistic)}${a.p_value != null ? ` (p = ${a.p_value < 0.001 ? "<.001" : a.p_value.toFixed(3)})` : ""}</span>
            </div>
            <div class="muted small">${escapeHtml(a.detail)}</div>
          </div>`
        )
        .join("");
    } else {
      assumpCard.classList.add("hidden");
    }

    // Plot preview
    const plotCard = document.getElementById("analyze-plot-card");
    const plotBox = document.getElementById("analyze-plot-box");
    if (result.plot_data) {
      plotCard.classList.remove("hidden");
      plotBox.innerHTML = '<p class="muted">Rendering publication figure…</p>';
      try {
        plotBox.innerHTML = await fetchAnalysisPlotSvgText(payload);
      } catch (err) {
        plotBox.innerHTML = `<p class="alert alert-error">${escapeHtml(err.message)}</p>`;
      }
    } else {
      plotCard.classList.add("hidden");
    }

    // Narrative & Tables
    document.getElementById("analyze-narrative-text").textContent = result.narrative;
    document.getElementById("analyze-table-html").innerHTML = tables.html;
    document.getElementById("analyze-table-markdown").textContent = tables.markdown;
    document.getElementById("analyze-table-latex").textContent = tables.latex;
  }

  async function executeCurrent() {
    analyzeErr.classList.add("hidden");
    if (!state.dataset) return;
    const btn = document.getElementById("run-analyze-btn");
    btn.disabled = true;
    btn.textContent = "Computing…";
    try {
      const payload = buildAnalyzePayload();
      const bundle = await runAnalyzeModel(payload);
      state.lastPayload = payload;
      state.lastBundle = bundle;
      await renderResults(payload, bundle);
      if (onResultUpdated) onResultUpdated(payload, bundle);
    } catch (err) {
      analyzeErr.textContent = err.message;
      analyzeErr.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Analysis";
    }
  }

  // Event listeners
  analysisSelect.addEventListener("change", renderDynamicFields);
  dynamicFields.addEventListener("change", (e) => {
    if (e.target.matches("#opt_group_var")) {
      renderDefineGroupsPicker();
      syncRoleExclusions();
    } else if (e.target.matches("#opt_glm_family")) {
      syncGlmExtras();
    } else if (
      e.target.matches(
        "#opt_outcome, #opt_cluster_var, #opt_time_var, #opt_between_var, #opt_offset_var, #opt_layer_var, #opt_var1, #opt_var2, #opt_group_level_1, #opt_group_level_2, input[name='categorical_predictors'], input[name='blocking_factors'], input[name='outcomes']"
      )
    ) {
      syncRoleExclusions();
    }
  });

  dynamicFields.addEventListener("click", (e) => {
    if (e.target.matches("#xt-all-pairs-btn")) {
      dynamicFields.querySelectorAll('input[name="row_vars"]:not(:disabled)').forEach((inp) => {
        inp.checked = true;
      });
      dynamicFields.querySelectorAll('input[name="col_vars"]').forEach((inp) => {
        inp.checked = false;
      });
    } else if (e.target.matches("#xt-clear-cols-btn")) {
      dynamicFields.querySelectorAll('input[name="col_vars"]').forEach((inp) => {
        inp.checked = false;
      });
    }
  });

  document.getElementById("analyze-form").addEventListener("submit", (e) => {
    e.preventDefault();
    executeCurrent();
  });

  document.getElementById("toggle-inspector-btn").addEventListener("click", () => {
    inspector.classList.toggle("hidden");
  });

  document.getElementById("dataset-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    dsUploadErr.classList.add("hidden");
    try {
      const summary = await uploadDatasetFile(file);
      await refreshDatasetDropdown(summary.dataset_id);
      renderDatasetBar(summary);
    } catch (err) {
      dsUploadErr.textContent = err.message;
      dsUploadErr.classList.remove("hidden");
    } finally {
      e.target.value = "";
    }
  });

  document.getElementById("load-sample-clinical").addEventListener("click", async () => {
    const summary = await loadSampleDataset("clinical_trial");
    await refreshDatasetDropdown(summary.dataset_id);
    renderDatasetBar(summary);
  });

  document.getElementById("load-sample-longitudinal").addEventListener("click", async () => {
    const summary = await loadSampleDataset("longitudinal_growth");
    await refreshDatasetDropdown(summary.dataset_id);
    renderDatasetBar(summary);
  });

  dsSelect.addEventListener("change", async () => {
    const summary = await fetchDatasetSummary(dsSelect.value);
    renderDatasetBar(summary);
  });

  const deleteDsBtn = document.getElementById("delete-dataset-btn");
  if (deleteDsBtn) {
    deleteDsBtn.addEventListener("click", async () => {
      if (!state.dataset) return;
      dsUploadErr.classList.add("hidden");
      try {
        await deleteDataset(state.dataset.dataset_id);
        const info = await fetchDatasets();
        if (info.loaded.length) {
          const next = await fetchDatasetSummary(info.loaded[0].dataset_id);
          await refreshDatasetDropdown(next.dataset_id);
          renderDatasetBar(next);
        } else {
          const fallback = await loadSampleDataset("clinical_trial");
          await refreshDatasetDropdown(fallback.dataset_id);
          renderDatasetBar(fallback);
        }
      } catch (err) {
        dsUploadErr.textContent = err.message;
        dsUploadErr.classList.remove("hidden");
      }
    });
  }

  const pinAnalyzeBtn = document.getElementById("pin-analyze-review-btn");
  if (pinAnalyzeBtn) {
    pinAnalyzeBtn.addEventListener("click", (e) => {
      if (!state.lastBundle || !onPinToReview) return;
      onPinToReview({
        source: "analyze",
        title: state.lastBundle.result.analysis_label,
        subtitle: `${state.lastBundle.result.dataset_name} (N = ${state.lastBundle.result.n_used.toLocaleString()})`,
        narrative: state.lastBundle.result.narrative,
        tables: state.lastBundle.tables,
        rawTables: state.lastBundle.result.tables,
        payload: state.lastPayload,
        hasPlot: Boolean(state.lastBundle.result.plot_data),
      });
      flash(e.currentTarget, "Pinned!");
    });
  }

  const copyCodeBtn = document.getElementById("copy-analyze-code-btn");
  if (copyCodeBtn) {
    copyCodeBtn.addEventListener("click", async (e) => {
      if (!state.lastPayload) return;
      try {
        const res = await fetchAnalyzeCode(state.lastPayload);
        await navigator.clipboard.writeText(res.code);
        flash(e.currentTarget, "Code Copied!");
      } catch (err) {
        analyzeErr.textContent = err.message;
        analyzeErr.classList.remove("hidden");
      }
    });
  }

  // Table tabs
  const copyTblBtn = document.getElementById("copy-analyze-table-btn");
  document.querySelectorAll("[data-analyze-tab]").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("[data-analyze-tab]").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.activeTableTab = pill.dataset.analyzeTab;
      document.getElementById("analyze-table-html").classList.toggle("hidden", state.activeTableTab !== "html");
      document.getElementById("analyze-table-markdown").classList.toggle("hidden", state.activeTableTab !== "markdown");
      document.getElementById("analyze-table-latex").classList.toggle("hidden", state.activeTableTab !== "latex");
      const labels = { html: "Copy APA Table (Word / Docs)", markdown: "Copy Markdown Table", latex: "Copy LaTeX Code" };
      copyTblBtn.textContent = labels[state.activeTableTab];
    });
  });

  function flash(btn, msg = "Copied!") {
    const orig = btn.textContent;
    btn.textContent = msg;
    setTimeout(() => {
      btn.textContent = orig;
    }, 1400);
  }

  document.getElementById("copy-analyze-narrative-btn").addEventListener("click", async (e) => {
    if (!state.lastBundle) return;
    await navigator.clipboard.writeText(state.lastBundle.result.narrative);
    flash(e.currentTarget);
  });

  copyTblBtn.addEventListener("click", async (e) => {
    if (!state.lastBundle) return;
    const { tables } = state.lastBundle;
    if (state.activeTableTab === "html" && window.ClipboardItem) {
      try {
        await navigator.clipboard.write([
          new ClipboardItem({
            "text/html": new Blob([tables.html], { type: "text/html" }),
            "text/plain": new Blob([tables.markdown], { type: "text/plain" }),
          }),
        ]);
      } catch {
        await navigator.clipboard.writeText(tables.html);
      }
    } else if (state.activeTableTab === "markdown") {
      await navigator.clipboard.writeText(tables.markdown);
    } else {
      await navigator.clipboard.writeText(tables.latex);
    }
    flash(e.currentTarget);
  });

  // Export & Design bridge buttons
  document.getElementById("analyze-dl-svg").addEventListener("click", () => {
    if (state.lastPayload) downloadAnalysisPlot(state.lastPayload, "svg");
  });
  document.getElementById("analyze-dl-png").addEventListener("click", () => {
    if (state.lastPayload) downloadAnalysisPlot(state.lastPayload, "png", 300);
  });
  document.getElementById("analyze-dl-html").addEventListener("click", () => {
    if (state.lastPayload) downloadAnalysisReport(state.lastPayload, "html");
  });
  document.getElementById("analyze-dl-tex").addEventListener("click", () => {
    if (state.lastPayload) downloadAnalysisReport(state.lastPayload, "tex");
  });
  const dlDocxBtn = document.getElementById("analyze-dl-docx");
  if (dlDocxBtn) {
    dlDocxBtn.addEventListener("click", () => {
      if (state.lastPayload) downloadAnalysisReport(state.lastPayload, "docx");
    });
  }

  document.getElementById("bridge-sensitivity-btn").addEventListener("click", () => {
    if (state.lastBundle?.result.design_bridge && onSendToDesign) {
      onSendToDesign(state.lastBundle.result.design_bridge, "sensitivity");
    }
  });
  document.getElementById("bridge-posthoc-btn").addEventListener("click", () => {
    if (state.lastBundle?.result.design_bridge && onSendToDesign) {
      onSendToDesign(state.lastBundle.result.design_bridge, "post_hoc");
    }
  });

  // Seed default clinical trial sample so the workbench is immediately ready
  const initialSummary = await loadSampleDataset("clinical_trial");
  await refreshDatasetDropdown(initialSummary.dataset_id);
  renderDatasetBar(initialSummary);
}
