/** Top-level pillar navigation, Design–Analyze bridge, Review Studio & Pinned Manuscript Bundle. */

import {
  downloadAnalysisPlot,
  downloadAnalysisReport,
  downloadApaReport,
  downloadManuscriptBundle,
  downloadPowerCurve,
  fetchAnalysisPlotSvgText,
  fetchHealth,
  fetchPowerCurveSvgText,
} from "./api.js";
import { initAnalyzeWorkbench } from "./views/analyze.js";
import { initPowerWorkbench } from "./views/power.js";
import { initStudyDesignWorkbench } from "./views/study_design.js";

const STORAGE_KEY = "dar_pinned_bundle_v1";

let reviewSource = "design";
let latestDesign = { payload: null, bundle: null };
let latestAnalyze = { payload: null, bundle: null };
let pinnedItems = [];
let switchPillarFn = null;

function setSvgError(svgBox, message) {
  svgBox.innerHTML = "";
  const p = document.createElement("p");
  p.className = "alert alert-error";
  p.textContent = message;
  svgBox.appendChild(p);
}

function setPlotButtonsEnabled(enabled) {
  const svgBtn = document.getElementById("review-dl-svg");
  const pngBtn = document.getElementById("review-dl-png");
  if (svgBtn) svgBtn.disabled = !enabled;
  if (pngBtn) pngBtn.disabled = !enabled;
}

function getFigureStyleOptions() {
  const opts = {};
  const title = document.getElementById("fig-custom-title")?.value.trim();
  const xLabel = document.getElementById("fig-custom-xlabel")?.value.trim();
  const yLabel = document.getElementById("fig-custom-ylabel")?.value.trim();
  const palette = document.getElementById("fig-palette")?.value || "academic";
  const dpi = parseInt(document.getElementById("fig-dpi")?.value || "300", 10);
  const sizeVal = document.getElementById("fig-size")?.value || "";

  if (title) opts.title = title;
  if (xLabel) opts.x_label = xLabel;
  if (yLabel) opts.y_label = yLabel;
  if (palette) opts.palette = palette;
  if (!Number.isNaN(dpi)) opts.dpi = dpi;
  if (sizeVal.includes("x")) {
    const [w, h] = sizeVal.split("x").map(Number);
    if (w > 0 && h > 0) {
      opts.width = w;
      opts.height = h;
    }
  }
  return opts;
}

function loadPinnedFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) pinnedItems = parsed;
    }
  } catch {
    pinnedItems = [];
  }
}

function savePinnedToStorage() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(pinnedItems));
  } catch {
    // ignore quota errors
  }
}

function renderPinnedBundleList() {
  const container = document.getElementById("pinned-bundle-list");
  const badge = document.getElementById("review-pin-badge");
  const count = pinnedItems.length;

  if (badge) {
    badge.textContent = String(count);
    badge.classList.toggle("hidden", count === 0);
  }

  for (const id of ["bundle-dl-docx", "bundle-dl-html", "bundle-dl-tex", "bundle-dl-md", "bundle-clear-btn"]) {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = count === 0;
  }

  if (!container) return;
  container.innerHTML = "";
  if (!count) {
    container.innerHTML =
      '<p class="muted small">No items pinned yet. Click <strong>Pin to Review</strong> on any Design or Analyze result.</p>';
    return;
  }

  pinnedItems.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "pinned-item";

    const info = document.createElement("div");
    const tag = document.createElement("span");
    tag.className = `type-badge pinned-tag-${item.source}`;
    tag.textContent = item.source === "design" ? "METHODS" : "RESULTS";

    const titleEl = document.createElement("strong");
    titleEl.textContent = ` ${idx + 1}. ${item.title}`;

    const subEl = document.createElement("div");
    subEl.className = "muted small";
    subEl.textContent = item.subtitle || item.narrative.slice(0, 120);

    info.appendChild(tag);
    info.appendChild(titleEl);
    info.appendChild(subEl);

    const actions = document.createElement("div");
    actions.className = "btn-group";

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "btn btn-ghost btn-sm";
    upBtn.textContent = "↑";
    upBtn.disabled = idx === 0;
    upBtn.title = "Move up";
    upBtn.addEventListener("click", () => {
      [pinnedItems[idx - 1], pinnedItems[idx]] = [pinnedItems[idx], pinnedItems[idx - 1]];
      savePinnedToStorage();
      renderPinnedBundleList();
    });

    const dnBtn = document.createElement("button");
    dnBtn.type = "button";
    dnBtn.className = "btn btn-ghost btn-sm";
    dnBtn.textContent = "↓";
    dnBtn.disabled = idx === count - 1;
    dnBtn.title = "Move down";
    dnBtn.addEventListener("click", () => {
      [pinnedItems[idx], pinnedItems[idx + 1]] = [pinnedItems[idx + 1], pinnedItems[idx]];
      savePinnedToStorage();
      renderPinnedBundleList();
    });

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn btn-ghost btn-sm";
    rmBtn.textContent = "Remove";
    rmBtn.addEventListener("click", () => {
      pinnedItems.splice(idx, 1);
      savePinnedToStorage();
      renderPinnedBundleList();
    });

    actions.appendChild(upBtn);
    actions.appendChild(dnBtn);
    actions.appendChild(rmBtn);
    row.appendChild(info);
    row.appendChild(actions);
    container.appendChild(row);
  });
}

function addPinnedItem(entry) {
  pinnedItems.push({
    source: entry.source,
    title: entry.title,
    subtitle: entry.subtitle || "",
    narrative: entry.narrative || "",
    tables_html: entry.tables?.html || "",
    tables_markdown: entry.tables?.markdown || "",
    tables_latex: entry.tables?.latex || "",
    raw_tables: entry.rawTables || [],
    pinned_at: new Date().toISOString(),
  });
  savePinnedToStorage();
  renderPinnedBundleList();
}

function buildManuscriptPayload() {
  return {
    title: document.getElementById("bundle-title-input")?.value.trim() || "Academic Research Manuscript Bundle",
    subtitle: document.getElementById("bundle-subtitle-input")?.value.trim() || "Generated by Design–Analyze–Review (DAR)",
    items: pinnedItems.map((it) => ({
      source: it.source,
      title: it.title,
      subtitle: it.subtitle,
      narrative: it.narrative,
      tables_html: it.tables_html,
      tables_markdown: it.tables_markdown,
      tables_latex: it.tables_latex,
      raw_tables: it.raw_tables || [],
    })),
  };
}

async function refreshReviewPreview() {
  const svgBox = document.getElementById("review-svg-preview");
  const narrBox = document.getElementById("review-narrative-preview");
  const narrHeading = document.getElementById("review-narrative-heading");
  const tblBox = document.getElementById("review-table-preview");
  const styleOpts = getFigureStyleOptions();

  if (reviewSource === "design") {
    if (narrHeading) narrHeading.textContent = "Draft Methods Paragraph";
    if (!latestDesign.payload || !latestDesign.bundle) {
      svgBox.innerHTML = '<p class="muted">Run a calculation in Design first.</p>';
      setPlotButtonsEnabled(false);
      return;
    }
    setPlotButtonsEnabled(true);
    svgBox.innerHTML = '<p class="muted">Rendering publication SVG…</p>';
    try {
      svgBox.innerHTML = await fetchPowerCurveSvgText(latestDesign.payload, styleOpts);
    } catch (err) {
      setSvgError(svgBox, err.message);
    }
    narrBox.textContent = latestDesign.bundle.narrative;
    tblBox.innerHTML = latestDesign.bundle.tables.html;
  } else {
    if (narrHeading) narrHeading.textContent = "Draft Results Paragraph";
    if (!latestAnalyze.payload || !latestAnalyze.bundle) {
      svgBox.innerHTML = '<p class="muted">Run a statistical model in Analyze to preview it in Review.</p>';
      narrBox.textContent = "No Analyze result run yet.";
      tblBox.innerHTML = "";
      setPlotButtonsEnabled(false);
      return;
    }
    const hasPlot = Boolean(latestAnalyze.bundle.result.plot_data);
    setPlotButtonsEnabled(hasPlot);
    if (hasPlot) {
      svgBox.innerHTML = '<p class="muted">Rendering publication SVG…</p>';
      try {
        svgBox.innerHTML = await fetchAnalysisPlotSvgText(latestAnalyze.payload, styleOpts);
      } catch (err) {
        setSvgError(svgBox, err.message);
      }
    } else {
      svgBox.innerHTML = '<p class="muted">This statistical test produces tables and narrative (no plot).</p>';
    }
    narrBox.textContent = latestAnalyze.bundle.result.narrative;
    tblBox.innerHTML = latestAnalyze.bundle.tables.html;
  }
}

function setupPillarTabs() {
  const tabs = document.querySelectorAll(".pillar-tab");
  const views = {
    design: document.getElementById("pillar-design"),
    analyze: document.getElementById("pillar-analyze"),
    review: document.getElementById("pillar-review"),
  };

  function activate(target) {
    tabs.forEach((t) => t.classList.toggle("active", t.dataset.pillar === target));
    Object.entries(views).forEach(([key, el]) => {
      el.classList.toggle("active", key === target);
    });
    if (target === "review") {
      refreshReviewPreview();
    }
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activate(tab.dataset.pillar));
  });

  switchPillarFn = activate;
}

function setupDesignSubtabs() {
  const btns = document.querySelectorAll(".design-subtab");
  const powerView = document.getElementById("design-sub-power");
  const blockingView = document.getElementById("design-sub-blocking");
  if (!btns.length || !powerView || !blockingView) return () => {};

  function activateSub(sub) {
    btns.forEach((b) => {
      const active = b.dataset.designSub === sub;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    powerView.classList.toggle("hidden", sub !== "power");
    blockingView.classList.toggle("hidden", sub !== "blocking");
  }

  btns.forEach((btn) => {
    btn.addEventListener("click", () => activateSub(btn.dataset.designSub));
  });
  return activateSub;
}

async function safeRun(action, errorBoxId = "review-bundle-error") {
  const box = document.getElementById(errorBoxId);
  if (box) box.classList.add("hidden");
  try {
    await action();
  } catch (err) {
    if (box) {
      box.textContent = err.message;
      box.classList.remove("hidden");
    }
  }
}

async function bootstrap() {
  setupPillarTabs();
  const switchDesignSubFn = setupDesignSubtabs();
  loadPinnedFromStorage();
  renderPinnedBundleList();

  try {
    const health = await fetchHealth();
    const status = document.getElementById("server-status");
    status.innerHTML = `<span class="status-dot"></span><span>Local Engine v${health.version}</span>`;
  } catch {
    const status = document.getElementById("server-status");
    status.innerHTML = `<span class="status-dot" style="background:#dc2626"></span><span>Offline</span>`;
  }

  // Review source switcher (Design vs Analyze)
  document.querySelectorAll("[data-review-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-review-source]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      reviewSource = btn.dataset.reviewSource;
      refreshReviewPreview();
    });
  });

  // Figure customization buttons
  document.getElementById("fig-apply-style")?.addEventListener("click", refreshReviewPreview);
  document.getElementById("fig-reset-style")?.addEventListener("click", () => {
    document.getElementById("fig-custom-title").value = "";
    document.getElementById("fig-custom-xlabel").value = "";
    document.getElementById("fig-custom-ylabel").value = "";
    document.getElementById("fig-palette").value = "academic";
    document.getElementById("fig-dpi").value = "300";
    document.getElementById("fig-size").value = "";
    refreshReviewPreview();
  });

  // Wire Review single-item export studio buttons
  document.getElementById("review-refresh-svg").addEventListener("click", refreshReviewPreview);
  document.getElementById("review-dl-svg").addEventListener("click", () => {
    const opts = getFigureStyleOptions();
    safeRun(async () => {
      if (reviewSource === "design" && latestDesign.payload) await downloadPowerCurve(latestDesign.payload, "svg", opts);
      else if (reviewSource === "analyze" && latestAnalyze.payload && latestAnalyze.bundle?.result.plot_data) {
        await downloadAnalysisPlot(latestAnalyze.payload, "svg", opts);
      }
    });
  });
  document.getElementById("review-dl-png").addEventListener("click", () => {
    const opts = getFigureStyleOptions();
    safeRun(async () => {
      if (reviewSource === "design" && latestDesign.payload) await downloadPowerCurve(latestDesign.payload, "png", opts);
      else if (reviewSource === "analyze" && latestAnalyze.payload && latestAnalyze.bundle?.result.plot_data) {
        await downloadAnalysisPlot(latestAnalyze.payload, "png", opts);
      }
    });
  });
  for (const [btnId, fmt] of [
    ["review-dl-docx", "docx"],
    ["review-dl-html", "html"],
    ["review-dl-tex", "tex"],
    ["review-dl-md", "md"],
  ]) {
    document.getElementById(btnId)?.addEventListener("click", () => {
      safeRun(async () => {
        if (reviewSource === "design" && latestDesign.payload) await downloadApaReport(latestDesign.payload, fmt);
        else if (reviewSource === "analyze" && latestAnalyze.payload) await downloadAnalysisReport(latestAnalyze.payload, fmt);
      });
    });
  }

  // Combined Pinned Manuscript Bundle exports
  for (const [btnId, fmt] of [
    ["bundle-dl-docx", "docx"],
    ["bundle-dl-html", "html"],
    ["bundle-dl-tex", "tex"],
    ["bundle-dl-md", "md"],
  ]) {
    document.getElementById(btnId)?.addEventListener("click", () => {
      safeRun(() => downloadManuscriptBundle(buildManuscriptPayload(), fmt));
    });
  }
  document.getElementById("bundle-clear-btn")?.addEventListener("click", () => {
    pinnedItems = [];
    savePinnedToStorage();
    renderPinnedBundleList();
  });

  // Workspace Save / Load (.dar.json)
  document.getElementById("workspace-save-btn")?.addEventListener("click", () => {
    const snapshot = {
      schema: "dar-workspace-v1",
      saved_at: new Date().toISOString(),
      manuscript_title: document.getElementById("bundle-title-input")?.value || "",
      manuscript_subtitle: document.getElementById("bundle-subtitle-input")?.value || "",
      figure_style: getFigureStyleOptions(),
      design_payload: latestDesign.payload,
      analyze_payload: latestAnalyze.payload,
      pinned_items: pinnedItems,
    };
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "project.dar.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  document.getElementById("workspace-load-input")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await safeRun(async () => {
      const text = await file.text();
      const data = JSON.parse(text);
      if (data.schema !== "dar-workspace-v1") {
        throw new Error("Unrecognized workspace file format (expected dar-workspace-v1).");
      }
      if (data.manuscript_title) document.getElementById("bundle-title-input").value = data.manuscript_title;
      if (data.manuscript_subtitle) document.getElementById("bundle-subtitle-input").value = data.manuscript_subtitle;
      if (Array.isArray(data.pinned_items)) {
        pinnedItems = data.pinned_items;
        savePinnedToStorage();
        renderPinnedBundleList();
      }
      if (data.figure_style) {
        const fs = data.figure_style;
        document.getElementById("fig-custom-title").value = fs.title || "";
        document.getElementById("fig-custom-xlabel").value = fs.x_label || "";
        document.getElementById("fig-custom-ylabel").value = fs.y_label || "";
        if (fs.palette) document.getElementById("fig-palette").value = fs.palette;
        if (fs.dpi) document.getElementById("fig-dpi").value = String(fs.dpi);
      }
      await refreshReviewPreview();
    });
    e.target.value = "";
  });

  const powerApi = await initPowerWorkbench(
    (payload, bundle) => {
      latestDesign = { payload, bundle };
    },
    (pinnedEntry) => {
      addPinnedItem(pinnedEntry);
    }
  );

  await initStudyDesignWorkbench((pinnedEntry) => {
    addPinnedItem(pinnedEntry);
  });

  await initAnalyzeWorkbench({
    onResultUpdated(payload, bundle) {
      latestAnalyze = { payload, bundle };
    },
    onSendToDesign(bridgeSpec, mode) {
      powerApi.applyBridgeSpec(bridgeSpec, mode);
      switchDesignSubFn("power");
      if (switchPillarFn) switchPillarFn("design");
    },
    onPinToReview(pinnedEntry) {
      addPinnedItem(pinnedEntry);
    },
  });
}

bootstrap();
