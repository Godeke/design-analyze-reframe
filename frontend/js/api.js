/** Thin Fetch API client for Design–Analyze–Review backend. */

async function handleJson(resp) {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
      : data.detail || `Request failed (${resp.status})`;
    throw new Error(detail);
  }
  return data;
}

export async function fetchHealth() {
  const resp = await fetch("/api/health");
  return handleJson(resp);
}

export async function fetchFamilies() {
  const resp = await fetch("/api/design/families");
  return handleJson(resp);
}

export async function computePower(payload) {
  const resp = await fetch("/api/design/power", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function convertEffectSize(payload) {
  const resp = await fetch("/api/design/convert-effect-size", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function fetchAnalyzeStatus() {
  const resp = await fetch("/api/analyze/status");
  return handleJson(resp);
}

export async function fetchAnalyzeCatalog() {
  const resp = await fetch("/api/analyze/catalog");
  return handleJson(resp);
}

export async function fetchDatasets() {
  const resp = await fetch("/api/analyze/datasets");
  return handleJson(resp);
}

export async function fetchDatasetSummary(datasetId) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}`);
  return handleJson(resp);
}

export async function loadSampleDataset(sampleId) {
  const resp = await fetch(`/api/analyze/datasets/sample/${encodeURIComponent(sampleId)}`, {
    method: "POST",
  });
  return handleJson(resp);
}

export async function uploadDatasetFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const resp = await fetch("/api/analyze/datasets/upload", {
    method: "POST",
    body: formData,
  });
  return handleJson(resp);
}

export async function runAnalyzeModel(payload) {
  const resp = await fetch("/api/analyze/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function fetchAnalysisPlotSvgText(payload) {
  const resp = await fetch("/api/review/analysis-plot?format=svg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Failed to render figure (${resp.status})`);
  }
  return resp.text();
}

export async function downloadAnalysisPlot(payload, fmt = "svg", dpi = 300) {
  const resp = await fetch(`/api/review/analysis-plot?format=${fmt}&dpi=${dpi}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Figure export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_analysis_${payload.analysis_type}.${fmt}`);
}

export async function downloadAnalysisReport(payload, fmt = "html") {
  const resp = await fetch(`/api/review/analysis-report?format=${fmt}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Report export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_analysis_${payload.analysis_type}.${fmt}`);
}

export async function fetchPowerCurveSvgText(payload) {
  const resp = await fetch("/api/review/power-curve?format=svg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Failed to render SVG (${resp.status})`);
  }
  return resp.text();
}

export async function downloadPowerCurve(payload, fmt = "svg", dpi = 300) {
  const resp = await fetch(`/api/review/power-curve?format=${fmt}&dpi=${dpi}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_power_curve_${payload.test_family}.${fmt}`);
}

export async function downloadApaReport(payload, fmt = "html") {
  const resp = await fetch(`/api/review/apa-report?format=${fmt}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Report export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_power_report_${payload.test_family}.${fmt}`);
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
