/** Power & Sample Size interactive workbench controller. */

import {
  computePower,
  convertEffectSize,
  downloadApaReport,
  downloadPowerCurve,
  fetchDesignCode,
  fetchFamilies,
} from "../api.js";
import { renderInteractivePowerChart } from "../chart.js";

const DEFAULT_CONVERSION_FOR_FAMILY = {
  t_independent: "means_independent",
  t_paired: "means_paired",
  t_one_sample: "means_one_sample",
  anova_one_way: "eta_sq_to_f",
  anova_rcbd: "eta_sq_to_f",
  anova_factorial: "eta_sq_to_f",
  anova_rm_within: "eta_sq_to_f",
  regression_linear: "r_sq_to_f_sq",
  proportions_two: "proportions_to_h",
  chi_square: "cramers_v_to_w",
  correlation_pearson: "means_independent",
  correlation_spearman: "means_independent",
};

const CONVERTER_SCHEMAS = {
  means_independent: [
    { name: "mean1", label: "Group 1 Mean (M₁)", value: 10.0, step: 0.1 },
    { name: "mean2", label: "Group 2 Mean (M₂)", value: 8.5, step: 0.1 },
    { name: "sd1", label: "Group 1 SD (SD₁)", value: 3.0, step: 0.1, min: 0.001 },
    { name: "sd2", label: "Group 2 SD (SD₂)", value: 3.0, step: 0.1, min: 0.001 },
  ],
  means_paired: [
    { name: "mean1", label: "Pre / Cond 1 Mean", value: 10.0, step: 0.1 },
    { name: "mean2", label: "Post / Cond 2 Mean", value: 11.5, step: 0.1 },
    { name: "sd1", label: "Cond 1 SD", value: 3.0, step: 0.1, min: 0.001 },
    { name: "sd2", label: "Cond 2 SD", value: 3.0, step: 0.1, min: 0.001 },
    { name: "corr", label: "Pre–Post Correlation (r)", value: 0.5, step: 0.05, min: -0.99, max: 0.99 },
  ],
  means_one_sample: [
    { name: "mean1", label: "Expected Mean (M)", value: 55.0, step: 0.1 },
    { name: "mean2", label: "Null Mean (μ₀)", value: 50.0, step: 0.1 },
    { name: "sd1", label: "Standard Deviation (SD)", value: 10.0, step: 0.1, min: 0.001 },
  ],
  eta_sq_to_f: [
    { name: "eta_sq", label: "Partial η² (0 to 1)", value: 0.06, step: 0.01, min: 0.001, max: 0.99 },
  ],
  r_sq_to_f_sq: [
    { name: "r_sq", label: "Overall R² (0 to 1)", value: 0.13, step: 0.01, min: 0.001, max: 0.99 },
  ],
  delta_r_sq_to_f_sq: [
    { name: "delta_r_sq", label: "Incremental ΔR²", value: 0.05, step: 0.01, min: 0.001, max: 0.99 },
    { name: "r_sq_full", label: "Full Model R²", value: 0.25, step: 0.01, min: 0.001, max: 0.99 },
  ],
  proportions_to_h: [
    { name: "p1", label: "Group 1 Proportion (p₁)", value: 0.5, step: 0.01, min: 0.001, max: 0.999 },
    { name: "p2", label: "Group 2 Proportion (p₂)", value: 0.3, step: 0.01, min: 0.001, max: 0.999 },
  ],
  cramers_v_to_w: [
    { name: "cramers_v", label: "Cramér's V", value: 0.3, step: 0.01, min: 0.001, max: 1.0 },
    { name: "rows", label: "Table Rows (r)", value: 2, step: 1, min: 2 },
    { name: "cols", label: "Table Columns (c)", value: 3, step: 1, min: 2 },
  ],
};

export async function initPowerWorkbench(onResultUpdated, onPinToReview = null) {
  const familiesList = await fetchFamilies();
  const familiesById = Object.fromEntries(familiesList.map((f) => [f.id, f]));

  const state = {
    mode: "a_priori",
    activeTableTab: "html",
    lastPayload: null,
    lastBundle: null,
    lastConversion: null,
  };

  // DOM references
  const form = document.getElementById("power-form");
  const familySelect = document.getElementById("test_family");
  const alphaInput = document.getElementById("alpha");
  const tailsSelect = document.getElementById("tails");
  const esInput = document.getElementById("effect_size");
  const targetPowerInput = document.getElementById("target_power");
  const totalNInput = document.getElementById("total_n");
  const attritionInput = document.getElementById("attrition_pct");
  const attritionLabel = document.getElementById("attrition-label");
  const formError = document.getElementById("form-error");

  const fieldTails = document.getElementById("field-tails");
  const fieldEffectSize = document.getElementById("field-effect-size");
  const fieldTargetPower = document.getElementById("field-target-power");
  const fieldTotalN = document.getElementById("field-total-n");
  const fieldAttrition = document.getElementById("field-attrition");

  const esMetricLabel = document.getElementById("es-metric-label");
  const esBenchmarks = document.getElementById("es-benchmarks");

  const subpanels = {
    allocation: document.getElementById("params-allocation"),
    anovaOneWay: document.getElementById("params-anova-one-way"),
    anovaRcbd: document.getElementById("params-anova-rcbd"),
    anovaFactorial: document.getElementById("params-anova-factorial"),
    anovaRm: document.getElementById("params-anova-rm"),
    regression: document.getElementById("params-regression"),
    chiSquare: document.getElementById("params-chi-square"),
    logistic: document.getElementById("params-logistic"),
    clusterRct: document.getElementById("params-cluster-rct"),
    survival: document.getElementById("params-survival"),
  };

  let debounceTimer = null;
  function scheduleCompute() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(runCalculation, 140);
  }

  function updateVisibleFields(resetEffectSize = false) {
    const famId = familySelect.value;
    const meta = familiesById[famId];
    if (!meta) return;

    fieldTails.classList.toggle("hidden", !meta.supports_tails);
    fieldEffectSize.classList.toggle("hidden", state.mode === "sensitivity");
    fieldTargetPower.classList.toggle("hidden", state.mode === "post_hoc");
    fieldTotalN.classList.toggle("hidden", state.mode === "a_priori");
    fieldAttrition.classList.toggle("hidden", state.mode !== "a_priori");

    esMetricLabel.textContent = `${meta.metric_name} (${meta.symbol})`;
    esBenchmarks.innerHTML = "";
    for (const [label, val] of Object.entries(meta.benchmarks)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = `${label} (${val})`;
      btn.addEventListener("click", () => {
        esInput.value = val;
        scheduleCompute();
      });
      esBenchmarks.appendChild(btn);
    }

    if (resetEffectSize) {
      esInput.value = meta.benchmarks.Medium;
    }

    Object.values(subpanels).forEach((p) => p?.classList.add("hidden"));
    if (["t_independent", "proportions_two", "mann_whitney", "tost_equivalence"].includes(famId)) {
      subpanels.allocation.classList.remove("hidden");
    } else if (famId === "anova_one_way") {
      subpanels.anovaOneWay.classList.remove("hidden");
    } else if (famId === "anova_rcbd") {
      subpanels.anovaRcbd.classList.remove("hidden");
    } else if (famId === "anova_factorial") {
      subpanels.anovaFactorial.classList.remove("hidden");
    } else if (famId === "anova_rm_within") {
      subpanels.anovaRm.classList.remove("hidden");
    } else if (famId === "regression_linear") {
      subpanels.regression.classList.remove("hidden");
    } else if (famId === "chi_square") {
      subpanels.chiSquare.classList.remove("hidden");
    } else if (famId === "logistic_regression") {
      subpanels.logistic?.classList.remove("hidden");
    } else if (famId === "cluster_rct") {
      subpanels.allocation.classList.remove("hidden");
      subpanels.clusterRct?.classList.remove("hidden");
    } else if (famId === "survival_logrank") {
      subpanels.allocation.classList.remove("hidden");
      subpanels.survival?.classList.remove("hidden");
    }
  }

  function buildPayload() {
    const famId = familySelect.value;
    const payload = {
      test_family: famId,
      mode: state.mode,
      alpha: parseFloat(alphaInput.value),
      tails: tailsSelect.value,
      attrition_rate: state.mode === "a_priori" ? parseFloat(attritionInput.value) / 100 : 0.0,
      include_curve: true,
      include_sensitivity_table: true,
    };

    if (state.mode !== "sensitivity") {
      payload.effect_size = parseFloat(esInput.value);
    }
    if (state.mode !== "post_hoc") {
      payload.target_power = parseFloat(targetPowerInput.value);
    }
    if (state.mode !== "a_priori") {
      payload.total_n = parseInt(totalNInput.value, 10);
    }

    if (["t_independent", "proportions_two", "mann_whitney", "tost_equivalence"].includes(famId)) {
      payload.allocation_ratio = parseFloat(document.getElementById("allocation_ratio").value);
    } else if (famId === "anova_one_way") {
      payload.num_groups = parseInt(document.getElementById("anova_groups").value, 10);
    } else if (famId === "anova_rcbd") {
      payload.num_groups = parseInt(document.getElementById("rcbd_groups").value, 10);
      payload.corr_among_measures = parseFloat(document.getElementById("rcbd_rho").value);
    } else if (famId === "anova_factorial") {
      payload.numerator_df = parseInt(document.getElementById("fact_df1").value, 10);
      payload.num_groups = parseInt(document.getElementById("fact_cells").value, 10);
    } else if (famId === "anova_rm_within") {
      payload.num_groups = parseInt(document.getElementById("rm_groups").value, 10);
      payload.num_measurements = parseInt(document.getElementById("rm_measurements").value, 10);
      payload.corr_among_measures = parseFloat(document.getElementById("corr_among_measures").value);
      payload.nonsphericity_eps = parseFloat(document.getElementById("nonsphericity_eps").value);
    } else if (famId === "regression_linear") {
      payload.num_predictors = parseInt(document.getElementById("num_predictors").value, 10);
      payload.tested_predictors = parseInt(document.getElementById("tested_predictors").value, 10);
    } else if (famId === "chi_square") {
      payload.numerator_df = parseInt(document.getElementById("chi_df").value, 10);
    } else if (famId === "logistic_regression") {
      payload.base_prob = parseFloat(document.getElementById("log_base_prob").value);
      payload.r_sq_other = parseFloat(document.getElementById("log_r2_other").value);
    } else if (famId === "cluster_rct") {
      payload.allocation_ratio = parseFloat(document.getElementById("allocation_ratio").value);
      payload.cluster_size = parseInt(document.getElementById("cl_size").value, 10);
      payload.icc = parseFloat(document.getElementById("cl_icc").value);
    } else if (famId === "survival_logrank") {
      payload.allocation_ratio = parseFloat(document.getElementById("allocation_ratio").value);
      payload.event_prob = parseFloat(document.getElementById("surv_event_prob").value);
    }
    return payload;
  }

  function renderBundle(bundle) {
    const { result, narrative, tables } = bundle;
    const mainLabel = document.getElementById("kpi-main-label");
    const mainValue = document.getElementById("kpi-main-value");
    const mainSub = document.getElementById("kpi-main-sub");

    if (result.mode === "a_priori") {
      mainLabel.textContent = "Required Total N";
      mainValue.textContent = result.total_n.toLocaleString();
      const parts = [];
      if (result.group_sizes) {
        const unique = new Set(result.group_sizes);
        if (unique.size === 1) {
          parts.push(`n = ${result.group_sizes[0].toLocaleString()} per group`);
        } else {
          parts.push(result.group_sizes.map((g, i) => `n${i + 1}=${g}`).join(", "));
        }
      }
      if (result.recruitment_total_n) {
        parts.push(`Recruit N = ${result.recruitment_total_n.toLocaleString()}`);
      }
      mainSub.textContent = parts.join(" · ") || result.test_label;
    } else if (result.mode === "sensitivity") {
      mainLabel.textContent = `Min Detectable ${result.effect_size_symbol}`;
      mainValue.textContent = result.effect_size.toFixed(3);
      mainSub.textContent = `${result.effect_magnitude_label} at N = ${result.total_n.toLocaleString()}`;
    } else {
      mainLabel.textContent = "Achieved Power";
      mainValue.textContent = `${(result.achieved_power * 100).toFixed(1)}%`;
      mainSub.textContent = `1 − β = ${result.achieved_power.toFixed(4)} at N = ${result.total_n.toLocaleString()}`;
    }

    document.getElementById("kpi-power-value").textContent = result.achieved_power.toFixed(4);
    document.getElementById("kpi-power-sub").textContent =
      result.target_power != null ? `Target ≥ ${result.target_power.toFixed(2)}` : `α = ${result.alpha}`;

    document.getElementById("kpi-es-value").textContent = `${result.effect_size_symbol} = ${result.effect_size.toFixed(3)}`;
    document.getElementById("kpi-es-sub").textContent = result.effect_magnitude_label;

    document.getElementById("kpi-crit-value").textContent = `${result.critical_value_symbol} = ${result.critical_value.toFixed(3)}`;
    document.getElementById("kpi-crit-sub").textContent = `${result.df_label} · NCP = ${result.noncentrality_param.toFixed(2)}`;

    // Notes
    const notesEl = document.getElementById("result-notes");
    notesEl.innerHTML = "";
    if (result.notes && result.notes.length) {
      notesEl.classList.remove("hidden");
      for (const note of result.notes) {
        const div = document.createElement("div");
        div.className = "note-item";
        div.textContent = note;
        notesEl.appendChild(div);
      }
    } else {
      notesEl.classList.add("hidden");
    }

    // Interactive chart
    renderInteractivePowerChart(document.getElementById("power-chart-container"), result);

    // Narrative & Tables
    document.getElementById("narrative-text").textContent = narrative;
    document.getElementById("table-view-html").innerHTML = tables.html;
    document.getElementById("table-view-markdown").textContent = tables.markdown;
    document.getElementById("table-view-latex").textContent = tables.latex;
  }

  async function runCalculation() {
    formError.classList.add("hidden");
    const payload = buildPayload();
    try {
      const bundle = await computePower(payload);
      state.lastPayload = payload;
      state.lastBundle = bundle;
      renderBundle(bundle);
      if (onResultUpdated) {
        onResultUpdated(payload, bundle);
      }
    } catch (err) {
      formError.textContent = err.message;
      formError.classList.remove("hidden");
    }
  }

  // Mode toggle
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.mode = btn.dataset.mode;
      if (state.lastBundle && state.mode !== "a_priori") {
        totalNInput.value = state.lastBundle.result.total_n;
      }
      updateVisibleFields(false);
      scheduleCompute();
    });
  });

  // Quick-pick chips for alpha & target_power
  document.querySelectorAll(".chip-row[data-target]").forEach((row) => {
    const input = document.getElementById(row.dataset.target);
    row.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        input.value = chip.dataset.val;
        scheduleCompute();
      });
    });
  });

  familySelect.addEventListener("change", () => {
    updateVisibleFields(true);
    scheduleCompute();
  });

  // Sync tested_predictors <= num_predictors cleanly
  const numPredInput = document.getElementById("num_predictors");
  const testedPredInput = document.getElementById("tested_predictors");
  numPredInput.addEventListener("input", () => {
    const p = parseInt(numPredInput.value, 10);
    if (!Number.isNaN(p) && parseInt(testedPredInput.value, 10) > p) {
      testedPredInput.value = p;
    }
  });

  attritionInput.addEventListener("input", () => {
    attritionLabel.textContent = `${attritionInput.value}%`;
  });

  form.addEventListener("input", (evt) => {
    if (evt.target !== familySelect) scheduleCompute();
  });
  form.addEventListener("submit", (evt) => {
    evt.preventDefault();
    runCalculation();
  });

  // Table preview tabs
  const copyTableBtn = document.getElementById("copy-table-btn");
  document.querySelectorAll("[data-table-tab]").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("[data-table-tab]").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.activeTableTab = pill.dataset.tableTab;

      document.getElementById("table-view-html").classList.toggle("hidden", state.activeTableTab !== "html");
      document.getElementById("table-view-markdown").classList.toggle("hidden", state.activeTableTab !== "markdown");
      document.getElementById("table-view-latex").classList.toggle("hidden", state.activeTableTab !== "latex");

      const labelMap = {
        html: "Copy APA Table (Word / Docs)",
        markdown: "Copy Markdown Table",
        latex: "Copy LaTeX Code",
      };
      copyTableBtn.textContent = labelMap[state.activeTableTab];
    });
  });

  // Copy helpers
  async function flashButton(btn, msg = "Copied!") {
    const orig = btn.textContent;
    btn.textContent = msg;
    setTimeout(() => {
      btn.textContent = orig;
    }, 1500);
  }

  document.getElementById("copy-narrative-btn").addEventListener("click", async (e) => {
    if (!state.lastBundle) return;
    await navigator.clipboard.writeText(state.lastBundle.narrative);
    flashButton(e.currentTarget);
  });

  copyTableBtn.addEventListener("click", async (e) => {
    if (!state.lastBundle) return;
    const { tables } = state.lastBundle;
    if (state.activeTableTab === "html" && window.ClipboardItem) {
      try {
        const item = new ClipboardItem({
          "text/html": new Blob([tables.html], { type: "text/html" }),
          "text/plain": new Blob([tables.markdown], { type: "text/plain" }),
        });
        await navigator.clipboard.write([item]);
      } catch {
        await navigator.clipboard.writeText(tables.html);
      }
    } else if (state.activeTableTab === "markdown") {
      await navigator.clipboard.writeText(tables.markdown);
    } else {
      await navigator.clipboard.writeText(tables.latex);
    }
    flashButton(e.currentTarget);
  });

  // Export buttons
  document.getElementById("download-svg-btn").addEventListener("click", () => {
    if (state.lastPayload) downloadPowerCurve(state.lastPayload, "svg");
  });
  document.getElementById("download-png-btn").addEventListener("click", () => {
    if (state.lastPayload) downloadPowerCurve(state.lastPayload, "png", 300);
  });
  document.getElementById("download-html-report-btn").addEventListener("click", () => {
    if (state.lastPayload) downloadApaReport(state.lastPayload, "html");
  });
  document.getElementById("download-tex-report-btn").addEventListener("click", () => {
    if (state.lastPayload) downloadApaReport(state.lastPayload, "tex");
  });
  const dlDocxBtn = document.getElementById("download-docx-report-btn");
  if (dlDocxBtn) {
    dlDocxBtn.addEventListener("click", () => {
      if (state.lastPayload) downloadApaReport(state.lastPayload, "docx");
    });
  }
  const pinDesignBtn = document.getElementById("pin-design-review-btn");
  if (pinDesignBtn) {
    pinDesignBtn.addEventListener("click", (e) => {
      if (!state.lastBundle || !onPinToReview) return;
      const r = state.lastBundle.result;
      const rawTables = [
        {
          title: `Power Analysis Summary for ${r.test_label}`,
          columns: ["Parameter", "Value"],
          rows: [
            ["Statistical Test", r.test_label],
            ["Mode", r.mode],
            ["Significance (α)", String(r.alpha)],
            ["Effect Size", `${r.effect_size_symbol} = ${r.effect_size.toFixed(3)} (${r.effect_magnitude_label})`],
            ["Total Sample Size (N)", r.total_n.toLocaleString()],
            ["Achieved Power (1 − β)", r.achieved_power.toFixed(4)],
            ["Degrees of Freedom", r.df_label],
            [`Critical ${r.critical_value_symbol}`, r.critical_value.toFixed(4)],
          ],
          align: ["left", "right"],
          note: "Exact noncentral distribution calculations generated by Design–Analyze–Review (DAR).",
        },
      ];
      onPinToReview({
        source: "design",
        title: `Power Analysis: ${r.test_label}`,
        subtitle: `Mode: ${r.mode}, N = ${r.total_n.toLocaleString()}, Power = ${r.achieved_power.toFixed(3)}`,
        narrative: state.lastBundle.narrative,
        tables: state.lastBundle.tables,
        rawTables,
        payload: state.lastPayload,
        hasPlot: true,
      });
      flashButton(e.currentTarget, "Pinned!");
    });
  }
  const copyDesignCodeBtn = document.getElementById("copy-design-code-btn");
  if (copyDesignCodeBtn) {
    copyDesignCodeBtn.addEventListener("click", async (e) => {
      if (!state.lastPayload) return;
      try {
        const res = await fetchDesignCode(state.lastPayload);
        await navigator.clipboard.writeText(res.code);
        flashButton(e.currentTarget, "Code Copied!");
      } catch (err) {
        formError.textContent = err.message;
        formError.classList.remove("hidden");
      }
    });
  }

  // ==================== Effect Size Converter Modal ====================
  const dialog = document.getElementById("converter-dialog");
  const convType = document.getElementById("conv-type");
  const convInputs = document.getElementById("conv-inputs");
  const convError = document.getElementById("conv-error");
  const convOutput = document.getElementById("conv-output");
  const convApplyBtn = document.getElementById("conv-apply-btn");

  function renderConverterInputs() {
    const schema = CONVERTER_SCHEMAS[convType.value] || [];
    convInputs.innerHTML = "";
    convOutput.classList.add("hidden");
    convError.classList.add("hidden");
    convApplyBtn.disabled = true;
    state.lastConversion = null;

    for (const f of schema) {
      const wrap = document.createElement("div");
      wrap.className = "field";
      const lbl = document.createElement("label");
      lbl.htmlFor = `conv_${f.name}`;
      lbl.textContent = f.label;
      const inp = document.createElement("input");
      inp.id = `conv_${f.name}`;
      inp.name = f.name;
      inp.type = "number";
      inp.step = f.step;
      if (f.min !== undefined) inp.min = f.min;
      if (f.max !== undefined) inp.max = f.max;
      inp.value = f.value;
      wrap.appendChild(lbl);
      wrap.appendChild(inp);
      convInputs.appendChild(wrap);
    }
  }

  document.getElementById("open-converter-btn").addEventListener("click", () => {
    convType.value = DEFAULT_CONVERSION_FOR_FAMILY[familySelect.value] || "means_independent";
    renderConverterInputs();
    dialog.showModal();
  });
  document.getElementById("close-converter-btn").addEventListener("click", () => dialog.close());
  convType.addEventListener("change", renderConverterInputs);

  document.getElementById("conv-calc-btn").addEventListener("click", async () => {
    convError.classList.add("hidden");
    const payload = { conversion: convType.value };
    convInputs.querySelectorAll("input").forEach((inp) => {
      payload[inp.name] = parseFloat(inp.value);
    });
    try {
      const res = await convertEffectSize(payload);
      state.lastConversion = res;
      document.getElementById("conv-out-label").textContent = `${res.metric} (${res.symbol})`;
      document.getElementById("conv-out-value").textContent = res.value.toFixed(4);
      let note = res.formula_note;
      if (res.extra && res.extra.df !== undefined) {
        note += `  |  Computed df = ${res.extra.df}`;
      }
      document.getElementById("conv-out-formula").textContent = note;
      convOutput.classList.remove("hidden");
      convApplyBtn.disabled = false;
    } catch (err) {
      convError.textContent = err.message;
      convError.classList.remove("hidden");
    }
  });

  convApplyBtn.addEventListener("click", () => {
    if (!state.lastConversion) return;
    esInput.value = state.lastConversion.value;
    if (
      familySelect.value === "chi_square" &&
      state.lastConversion.extra &&
      state.lastConversion.extra.df !== undefined
    ) {
      document.getElementById("chi_df").value = state.lastConversion.extra.df;
    }
    dialog.close();
    runCalculation();
  });

  // Initial load
  updateVisibleFields(false);
  await runCalculation();

  return {
    applyBridgeSpec(spec, mode = "sensitivity") {
      familySelect.value = spec.test_family;
      state.mode = mode;
      document.querySelectorAll(".mode-btn").forEach((b) => {
        const active = b.dataset.mode === mode;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      updateVisibleFields(false);
      totalNInput.value = spec.total_n;
      esInput.value = spec.effect_size;
      const ex = spec.extra_params || {};
      if (ex.allocation_ratio !== undefined) document.getElementById("allocation_ratio").value = ex.allocation_ratio;
      if (ex.num_groups !== undefined) {
        if (spec.test_family === "anova_one_way") document.getElementById("anova_groups").value = ex.num_groups;
        if (spec.test_family === "anova_rcbd") document.getElementById("rcbd_groups").value = ex.num_groups;
        if (spec.test_family === "anova_factorial") document.getElementById("fact_cells").value = ex.num_groups;
        if (spec.test_family === "anova_rm_within") document.getElementById("rm_groups").value = ex.num_groups;
      }
      if (ex.num_measurements !== undefined && spec.test_family === "anova_rm_within") {
        document.getElementById("rm_measurements").value = ex.num_measurements;
      }
      if (ex.corr_among_measures !== undefined) {
        if (spec.test_family === "anova_rm_within") document.getElementById("corr_among_measures").value = ex.corr_among_measures;
        if (spec.test_family === "anova_rcbd") document.getElementById("rcbd_rho").value = ex.corr_among_measures;
      }
      if (ex.nonsphericity_eps !== undefined && spec.test_family === "anova_rm_within") {
        document.getElementById("nonsphericity_eps").value = ex.nonsphericity_eps;
      }
      if (ex.numerator_df !== undefined) {
        if (spec.test_family === "anova_factorial") document.getElementById("fact_df1").value = ex.numerator_df;
        if (spec.test_family === "chi_square") document.getElementById("chi_df").value = ex.numerator_df;
      }
      if (ex.num_predictors !== undefined) document.getElementById("num_predictors").value = ex.num_predictors;
      if (ex.tested_predictors !== undefined) document.getElementById("tested_predictors").value = ex.tested_predictors;
      if (ex.base_prob !== undefined) document.getElementById("log_base_prob").value = ex.base_prob;
      if (ex.r_sq_other !== undefined) document.getElementById("log_r2_other").value = ex.r_sq_other;
      if (ex.cluster_size !== undefined) document.getElementById("cl_size").value = ex.cluster_size;
      if (ex.icc !== undefined) document.getElementById("cl_icc").value = ex.icc;
      if (ex.event_prob !== undefined) document.getElementById("surv_event_prob").value = ex.event_prob;
      runCalculation();
    },
  };
}
