/** Top-level pillar navigation & Reframe studio synchronization. */

import {
  downloadApaReport,
  downloadPowerCurve,
  fetchAnalyzeStatus,
  fetchHealth,
  fetchPowerCurveSvgText,
} from "./api.js";
import { initPowerWorkbench } from "./views/power.js";

let latestPayload = null;
let latestBundle = null;

async function refreshReframePreview() {
  if (!latestPayload || !latestBundle) return;
  const svgBox = document.getElementById("reframe-svg-preview");
  svgBox.innerHTML = '<p class="muted">Rendering publication SVG…</p>';
  try {
    const svgMarkup = await fetchPowerCurveSvgText(latestPayload);
    svgBox.innerHTML = svgMarkup;
  } catch (err) {
    svgBox.innerHTML = `<p class="alert alert-error">${err.message}</p>`;
  }
  document.getElementById("reframe-narrative-preview").textContent = latestBundle.narrative;
  document.getElementById("reframe-table-preview").innerHTML = latestBundle.tables.html;
}

function setupPillarTabs() {
  const tabs = document.querySelectorAll(".pillar-tab");
  const views = {
    design: document.getElementById("pillar-design"),
    analyze: document.getElementById("pillar-analyze"),
    reframe: document.getElementById("pillar-reframe"),
  };

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.pillar;
      Object.entries(views).forEach(([key, el]) => {
        el.classList.toggle("active", key === target);
      });
      if (target === "reframe") {
        refreshReframePreview();
      }
    });
  });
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

  // Load Phase 2 Analyze roadmap
  try {
    const analyzeInfo = await fetchAnalyzeStatus();
    const list = document.getElementById("analyze-roadmap-list");
    list.innerHTML = "";
    for (const item of analyzeInfo.planned_modules || []) {
      const li = document.createElement("li");
      li.textContent = item;
      list.appendChild(li);
    }
  } catch {
    // Non-blocking
  }

  // Wire Reframe export studio buttons
  document.getElementById("reframe-refresh-svg").addEventListener("click", refreshReframePreview);
  document.getElementById("reframe-dl-svg").addEventListener("click", () => {
    if (latestPayload) downloadPowerCurve(latestPayload, "svg");
  });
  document.getElementById("reframe-dl-png").addEventListener("click", () => {
    if (latestPayload) downloadPowerCurve(latestPayload, "png", 300);
  });
  document.getElementById("reframe-dl-html").addEventListener("click", () => {
    if (latestPayload) downloadApaReport(latestPayload, "html");
  });
  document.getElementById("reframe-dl-tex").addEventListener("click", () => {
    if (latestPayload) downloadApaReport(latestPayload, "tex");
  });
  document.getElementById("reframe-dl-md").addEventListener("click", () => {
    if (latestPayload) downloadApaReport(latestPayload, "md");
  });

  await initPowerWorkbench((payload, bundle) => {
    latestPayload = payload;
    latestBundle = bundle;
  });
}

bootstrap();
