/** Top-level pillar navigation, Design–Analyze bridge & Review studio synchronization. */

import {
  downloadAnalysisPlot,
  downloadAnalysisReport,
  downloadApaReport,
  downloadPowerCurve,
  fetchAnalysisPlotSvgText,
  fetchHealth,
  fetchPowerCurveSvgText,
} from "./api.js";
import { initAnalyzeWorkbench } from "./views/analyze.js";
import { initPowerWorkbench } from "./views/power.js";

let reviewSource = "design";
let latestDesign = { payload: null, bundle: null };
let latestAnalyze = { payload: null, bundle: null };
let switchPillarFn = null;

async function refreshReviewPreview() {
  const svgBox = document.getElementById("review-svg-preview");
  const narrBox = document.getElementById("review-narrative-preview");
  const tblBox = document.getElementById("review-table-preview");

  if (reviewSource === "design") {
    if (!latestDesign.payload || !latestDesign.bundle) {
      svgBox.innerHTML = '<p class="muted">Run a calculation in Design first.</p>';
      return;
    }
    svgBox.innerHTML = '<p class="muted">Rendering publication SVG…</p>';
    try {
      svgBox.innerHTML = await fetchPowerCurveSvgText(latestDesign.payload);
    } catch (err) {
      svgBox.innerHTML = `<p class="alert alert-error">${err.message}</p>`;
    }
    narrBox.textContent = latestDesign.bundle.narrative;
    tblBox.innerHTML = latestDesign.bundle.tables.html;
  } else {
    if (!latestAnalyze.payload || !latestAnalyze.bundle) {
      svgBox.innerHTML = '<p class="muted">Run a statistical model in Analyze to preview it in Review.</p>';
      narrBox.textContent = "No Analyze result run yet.";
      tblBox.innerHTML = "";
      return;
    }
    if (latestAnalyze.bundle.result.plot_data) {
      svgBox.innerHTML = '<p class="muted">Rendering publication SVG…</p>';
      try {
        svgBox.innerHTML = await fetchAnalysisPlotSvgText(latestAnalyze.payload);
      } catch (err) {
        svgBox.innerHTML = `<p class="alert alert-error">${err.message}</p>`;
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

async function bootstrap() {
  setupPillarTabs();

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

  // Wire Review export studio buttons
  document.getElementById("review-refresh-svg").addEventListener("click", refreshReviewPreview);
  document.getElementById("review-dl-svg").addEventListener("click", () => {
    if (reviewSource === "design" && latestDesign.payload) downloadPowerCurve(latestDesign.payload, "svg");
    else if (reviewSource === "analyze" && latestAnalyze.payload) downloadAnalysisPlot(latestAnalyze.payload, "svg");
  });
  document.getElementById("review-dl-png").addEventListener("click", () => {
    if (reviewSource === "design" && latestDesign.payload) downloadPowerCurve(latestDesign.payload, "png", 300);
    else if (reviewSource === "analyze" && latestAnalyze.payload) downloadAnalysisPlot(latestAnalyze.payload, "png", 300);
  });
  document.getElementById("review-dl-html").addEventListener("click", () => {
    if (reviewSource === "design" && latestDesign.payload) downloadApaReport(latestDesign.payload, "html");
    else if (reviewSource === "analyze" && latestAnalyze.payload) downloadAnalysisReport(latestAnalyze.payload, "html");
  });
  document.getElementById("review-dl-tex").addEventListener("click", () => {
    if (reviewSource === "design" && latestDesign.payload) downloadApaReport(latestDesign.payload, "tex");
    else if (reviewSource === "analyze" && latestAnalyze.payload) downloadAnalysisReport(latestAnalyze.payload, "tex");
  });
  document.getElementById("review-dl-md").addEventListener("click", () => {
    if (reviewSource === "design" && latestDesign.payload) downloadApaReport(latestDesign.payload, "md");
    else if (reviewSource === "analyze" && latestAnalyze.payload) downloadAnalysisReport(latestAnalyze.payload, "md");
  });

  const powerApi = await initPowerWorkbench((payload, bundle) => {
    latestDesign = { payload, bundle };
  });

  await initAnalyzeWorkbench({
    onResultUpdated(payload, bundle) {
      latestAnalyze = { payload, bundle };
    },
    onSendToDesign(bridgeSpec, mode) {
      powerApi.applyBridgeSpec(bridgeSpec, mode);
      if (switchPillarFn) switchPillarFn("design");
    },
  });
}

bootstrap();
