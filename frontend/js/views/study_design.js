/** Study Design, Pre-Data Skeleton ANOVA (df) & Restricted Randomization controller. */

import { downloadStudyDesign, generateStudyDesign } from "../api.js";

function escapeHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function csvCell(val) {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

function buildSkeletonApaHtml(result) {
  const rowsHtml = result.skeleton_anova
    .map((r) => {
      const isTotal = r.role === "total";
      const rowCls = isTotal ? ' style="font-weight:700; border-top:1px solid #0f172a;"' : "";
      return `
        <tr${rowCls}>
          <td>${escapeHtml(r.source)}</td>
          <td><span class="role-pill role-${escapeHtml(r.role)}">${escapeHtml(r.role)}</span></td>
          <td><code>${escapeHtml(r.df_formula)}</code></td>
          <td style="text-align:right; font-variant-numeric:tabular-nums;">${r.df}</td>
        </tr>`;
    })
    .join("");
  return `
    <div class="apa-table-block">
      <div class="apa-table-num">Table 1</div>
      <div class="apa-table-title">Pre-Data Skeleton ANOVA Table for ${escapeHtml(result.design_label)} (N = ${result.total_units})</div>
      <table class="apa-table">
        <thead>
          <tr>
            <th>Source of Variation</th>
            <th>Model Role</th>
            <th>df Formula</th>
            <th style="text-align:right;">df</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
      <div class="apa-table-note"><em>Note.</em> Pre-data structural degrees of freedom table generated prior to data collection (seed = ${result.seed}). Residual error <em>df</em> = ${result.residual_df}.</div>
    </div>`;
}

function buildSkeletonMarkdown(result) {
  const lines = [
    `| Source of Variation | Model Role | df Formula | df |`,
    `| :--- | :--- | :--- | ---: |`,
  ];
  for (const r of result.skeleton_anova) {
    lines.push(`| ${r.source} | ${r.role} | \`${r.df_formula}\` | ${r.df} |`);
  }
  return lines.join("\n");
}

function buildSkeletonLatex(result) {
  const rows = result.skeleton_anova
    .map((r) => `${r.source.replaceAll("_", "\\_")} & ${r.role} & ${r.df_formula.replaceAll("_", "\\_")} & ${r.df} \\\\`)
    .join("\n");
  return [
    "\\begin{table}[htbp]",
    "\\centering",
    `\\caption{Pre-Data Skeleton ANOVA Table (${result.design_label}, N = ${result.total_units})}`,
    "\\begin{tabular}{lllr}",
    "\\toprule",
    "Source & Role & df Formula & df \\\\",
    "\\midrule",
    rows,
    "\\bottomrule",
    "\\end{tabular}",
    "\\end{table}",
  ].join("\n");
}

export async function initStudyDesignWorkbench(onPinToReview = null) {
  const form = document.getElementById("study-design-form");
  if (!form) return;

  const designSelect = document.getElementById("sd_design_type");
  const treatmentsInput = document.getElementById("sd_treatments");
  const seedInput = document.getElementById("sd_seed");
  const rhoInput = document.getElementById("sd_rho");
  const wrapRho = document.getElementById("sd-wrap-rho");
  const autoBibdCheck = document.getElementById("sd_auto_bibd");
  const bibdBlocksInput = document.getElementById("sd_bibd_blocks");
  const errBox = document.getElementById("sd-error");

  const panels = {
    crd: document.getElementById("sd-params-crd"),
    rcbd: document.getElementById("sd-params-rcbd"),
    latin: document.getElementById("sd-params-latin"),
    bibd: document.getElementById("sd-params-bibd"),
    thirdLabel: document.getElementById("sd-wrap-third-label"),
  };

  const state = {
    lastPayload: null,
    lastResult: null,
  };

  function updateContextualFields() {
    const dt = designSelect.value;
    panels.crd.classList.toggle("hidden", dt !== "crd");
    panels.rcbd.classList.toggle("hidden", dt !== "rcbd");
    panels.latin.classList.toggle("hidden", dt !== "latin_square" && dt !== "graeco_latin");
    panels.thirdLabel.classList.toggle("hidden", dt !== "graeco_latin");
    panels.bibd.classList.toggle("hidden", dt !== "bibd");
    wrapRho.classList.toggle("hidden", dt === "crd");
    if (bibdBlocksInput) {
      bibdBlocksInput.disabled = dt === "bibd" && autoBibdCheck.checked;
    }
  }

  function parseTreatments() {
    return treatmentsInput.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function buildPayload() {
    const dt = designSelect.value;
    const blockLabel =
      dt === "bibd"
        ? document.getElementById("sd_bibd_block_label").value.trim() || "Cohort"
        : document.getElementById("sd_block_label").value.trim() || "Block";

    return {
      design_type: dt,
      treatments: parseTreatments(),
      seed: parseInt(seedInput.value, 10) || 0,
      replicates_per_treatment: parseInt(document.getElementById("sd_replicates").value, 10) || 6,
      num_blocks:
        dt === "bibd"
          ? parseInt(bibdBlocksInput.value, 10) || 6
          : parseInt(document.getElementById("sd_num_blocks").value, 10) || 6,
      cell_replicates: parseInt(document.getElementById("sd_cell_reps").value, 10) || 1,
      block_label: blockLabel,
      num_squares: parseInt(document.getElementById("sd_num_squares").value, 10) || 1,
      row_block_label: document.getElementById("sd_row_label").value.trim() || "RowBlock",
      col_block_label: document.getElementById("sd_col_label").value.trim() || "ColBlock",
      third_block_label: document.getElementById("sd_third_label").value.trim() || "Factor3",
      block_size: parseInt(document.getElementById("sd_block_size").value, 10) || 2,
      auto_bibd_blocks: autoBibdCheck.checked,
      expected_block_rho: parseFloat(rhoInput.value) || 0.0,
    };
  }

  function renderResult(result) {
    // KPIs
    const kpiGrid = document.getElementById("sd-kpi-grid");
    kpiGrid.innerHTML = result.kpis
      .map(
        (k, idx) => `
      <div class="card kpi-card ${idx === 0 ? "kpi-primary" : ""}">
        <span class="kpi-label">${escapeHtml(k.label)}</span>
        <span class="kpi-value">${escapeHtml(k.value)}</span>
        <span class="kpi-sub">${escapeHtml(k.sub || "")}</span>
      </div>`
      )
      .join("");

    // Badge
    const badge = document.getElementById("sd-design-badge");
    if (badge) badge.textContent = result.design_type.toUpperCase().replaceAll("_", " ");

    // Notes (including Mead's df check and Relative Efficiency)
    const notesEl = document.getElementById("sd-notes");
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

    // Pre-data Skeleton ANOVA table
    document.getElementById("sd-skeleton-table").innerHTML = buildSkeletonApaHtml(result);

    // Optional Square Layout Matrices (Latin / Graeco-Latin)
    const matCard = document.getElementById("sd-matrices-card");
    const matWrap = document.getElementById("sd-matrices-wrap");
    if (result.matrices && result.matrices.length) {
      matCard.classList.remove("hidden");
      matWrap.innerHTML = result.matrices
        .map((m) => {
          const head = `<th>${escapeHtml(m.row_header)}</th>${m.col_headers.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}`;
          const body = m.rows
            .map((r) => `<tr>${r.map((cell, i) => (i === 0 ? `<td><strong>${escapeHtml(cell)}</strong></td>` : `<td>${escapeHtml(cell)}</td>`)).join("")}</tr>`)
            .join("");
          return `
            <div class="matrix-box">
              <h4>${escapeHtml(m.title)}</h4>
              <table class="mini-table">
                <thead><tr>${head}</tr></thead>
                <tbody>${body}</tbody>
              </table>
            </div>`;
        })
        .join("");
    } else {
      matCard.classList.add("hidden");
      matWrap.innerHTML = "";
    }

    // Allocation Run-Sheet table
    const allocSub = document.getElementById("sd-alloc-subtitle");
    if (allocSub) {
      allocSub.innerHTML = `Showing all <strong>${result.allocation_rows.length}</strong> experimental units (seed = <code>${result.seed}</code>) with blank <code>Outcome</code> column ready for bench recording.`;
    }
    const allocHead = result.allocation_columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const allocBody = result.allocation_rows
      .map(
        (r) =>
          `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`
      )
      .join("");
    document.getElementById("sd-allocation-table").innerHTML = `
      <table class="mini-table">
        <thead><tr>${allocHead}</tr></thead>
        <tbody>${allocBody}</tbody>
      </table>`;

    // Draft Methods narrative
    document.getElementById("sd-narrative-text").textContent = result.narrative;
  }

  async function runDesignGeneration() {
    errBox.classList.add("hidden");
    const payload = buildPayload();
    try {
      const result = await generateStudyDesign(payload);
      state.lastPayload = payload;
      state.lastResult = result;
      renderResult(result);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  }

  let debounceTimer = null;
  function scheduleGenerate() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(runDesignGeneration, 160);
  }

  function flashBtn(btn, msg = "Copied!") {
    const orig = btn.textContent;
    btn.textContent = msg;
    setTimeout(() => {
      btn.textContent = orig;
    }, 1500);
  }

  designSelect.addEventListener("change", () => {
    // Helpful treatment count defaults for 4x4 Latin/Graeco-Latin vs 3-arm RCBD
    const currentTrts = parseTreatments();
    if (designSelect.value === "graeco_latin" && currentTrts.length === 6) {
      treatmentsInput.value = "Control, Dose_1, Dose_2, Dose_3, Dose_4";
    } else if ((designSelect.value === "latin_square" || designSelect.value === "graeco_latin" || designSelect.value === "bibd") && currentTrts.length < 3) {
      treatmentsInput.value = "Control, Drug_Low, Drug_High";
    }
    updateContextualFields();
    runDesignGeneration();
  });

  autoBibdCheck.addEventListener("change", () => {
    updateContextualFields();
    scheduleGenerate();
  });

  form.addEventListener("input", (e) => {
    if (e.target !== designSelect) scheduleGenerate();
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runDesignGeneration();
  });

  document.getElementById("sd-reseed-btn").addEventListener("click", () => {
    seedInput.value = String(Math.floor(1000 + Math.random() * 900000));
    runDesignGeneration();
  });

  document.getElementById("sd-dl-csv-btn").addEventListener("click", async () => {
    errBox.classList.add("hidden");
    try {
      await downloadStudyDesign(state.lastPayload || buildPayload(), "csv");
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });

  document.getElementById("sd-dl-xlsx-btn").addEventListener("click", async () => {
    errBox.classList.add("hidden");
    try {
      await downloadStudyDesign(state.lastPayload || buildPayload(), "xlsx");
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });

  document.getElementById("sd-copy-csv-btn").addEventListener("click", async (e) => {
    if (!state.lastResult) return;
    const lines = [
      state.lastResult.allocation_columns.map(csvCell).join(","),
      ...state.lastResult.allocation_rows.map((r) => r.map(csvCell).join(",")),
    ];
    await navigator.clipboard.writeText(lines.join("\n"));
    flashBtn(e.currentTarget, "CSV Copied!");
  });

  document.getElementById("sd-copy-narrative-btn").addEventListener("click", async (e) => {
    if (!state.lastResult) return;
    await navigator.clipboard.writeText(state.lastResult.narrative);
    flashBtn(e.currentTarget);
  });

  document.getElementById("sd-pin-review-btn").addEventListener("click", (e) => {
    if (!state.lastResult || !onPinToReview) return;
    const r = state.lastResult;
    const rawTables = [
      {
        title: `Pre-Data Skeleton ANOVA Table (${r.design_label}, N = ${r.total_units})`,
        columns: ["Source of Variation", "Model Role", "df Formula", "df"],
        rows: r.skeleton_anova.map((row) => [row.source, row.role, row.df_formula, row.df]),
        align: ["left", "left", "left", "right"],
        note: `Seed = ${r.seed}. Residual error df = ${r.residual_df}.`,
      },
    ];
    onPinToReview({
      source: "design",
      title: `Study Design: ${r.design_label}`,
      subtitle: `N = ${r.total_units} units, Error df = ${r.residual_df}, Seed = ${r.seed}`,
      narrative: r.narrative,
      tables: {
        html: buildSkeletonApaHtml(r),
        markdown: buildSkeletonMarkdown(r),
        latex: buildSkeletonLatex(r),
      },
      rawTables,
      payload: state.lastPayload,
      hasPlot: false,
    });
    flashBtn(e.currentTarget, "Pinned!");
  });

  updateContextualFields();
  await runDesignGeneration();
}
