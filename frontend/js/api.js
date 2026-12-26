/** Thin Fetch API client for Design–Analyze–Review backend. */

function getSessionId() {
  try {
    let sid = sessionStorage.getItem("dar_session_id");
    if (!sid) {
      sid = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).slice(0, 24);
      sessionStorage.setItem("dar_session_id", sid);
    }
    return sid;
  } catch {
    return "local";
  }
}

function sessionHeaders(extra = {}) {
  return { "X-DAR-Session": getSessionId(), ...extra };
}

function buildPlotQuery(fmt, opts = {}) {
  const params = new URLSearchParams({ format: fmt });
  if (opts.dpi) params.set("dpi", String(opts.dpi));
  if (opts.plot_kind) params.set("plot_kind", opts.plot_kind);
  if (opts.title) params.set("title", opts.title);
  if (opts.x_label) params.set("x_label", opts.x_label);
  if (opts.y_label) params.set("y_label", opts.y_label);
  if (opts.palette) params.set("palette", opts.palette);
  if (opts.width) params.set("width", String(opts.width));
  if (opts.height) params.set("height", String(opts.height));
  return params.toString();
}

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
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function convertEffectSize(payload) {
  const resp = await fetch("/api/design/convert-effect-size", {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function generateStudyDesign(payload) {
  const resp = await fetch("/api/design/study-design", {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function downloadStudyDesign(payload, fmt = "csv") {
  const resp = await fetch(`/api/design/study-design/export?format=${encodeURIComponent(fmt)}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Allocation export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_allocation_${payload.design_type || "design"}_seed${payload.seed ?? 0}.${fmt}`);
}

export async function fetchAnalyzeStatus() {
  const resp = await fetch("/api/analyze/status", { headers: sessionHeaders() });
  return handleJson(resp);
}

export async function fetchAnalyzeCatalog() {
  const resp = await fetch("/api/analyze/catalog", { headers: sessionHeaders() });
  return handleJson(resp);
}

export async function fetchDatasets() {
  const resp = await fetch("/api/analyze/datasets", { headers: sessionHeaders() });
  return handleJson(resp);
}

export async function fetchDatasetSummary(datasetId) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}`, {
    headers: sessionHeaders(),
  });
  return handleJson(resp);
}

export async function deleteDataset(datasetId) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}`, {
    method: "DELETE",
    headers: sessionHeaders(),
  });
  return handleJson(resp);
}

export async function addDatasetTransform(datasetId, step) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}/transforms`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(step),
  });
  return handleJson(resp);
}

export async function removeDatasetTransform(datasetId, stepIndex) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}/transforms/${stepIndex}`, {
    method: "DELETE",
    headers: sessionHeaders(),
  });
  return handleJson(resp);
}

export async function resetDatasetTransforms(datasetId) {
  const resp = await fetch(`/api/analyze/datasets/${encodeURIComponent(datasetId)}/transforms`, {
    method: "DELETE",
    headers: sessionHeaders(),
  });
  return handleJson(resp);
}

export async function loadSampleDataset(sampleId) {
  const resp = await fetch(`/api/analyze/datasets/sample/${encodeURIComponent(sampleId)}`, {
    method: "POST",
    headers: sessionHeaders(),
  });
  return handleJson(resp);
}

export async function uploadDatasetFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const resp = await fetch("/api/analyze/datasets/upload", {
    method: "POST",
    headers: sessionHeaders(),
    body: formData,
  });
  return handleJson(resp);
}

export async function runAnalyzeModel(payload) {
  const resp = await fetch("/api/analyze/run", {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function fetchAnalysisPlotSvgText(payload, styleOpts = {}) {
  const qs = buildPlotQuery("svg", styleOpts);
  const resp = await fetch(`/api/review/analysis-plot?${qs}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Failed to render figure (${resp.status})`);
  }
  return resp.text();
}

export async function downloadAnalysisPlot(payload, fmt = "svg", styleOpts = {}) {
  const opts = typeof styleOpts === "number" ? { dpi: styleOpts } : styleOpts;
  const qs = buildPlotQuery(fmt, opts);
  const resp = await fetch(`/api/review/analysis-plot?${qs}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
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
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Report export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_analysis_${payload.analysis_type}.${fmt}`);
}

export async function fetchPowerCurveSvgText(payload, styleOpts = {}) {
  const qs = buildPlotQuery("svg", styleOpts);
  const resp = await fetch(`/api/review/power-curve?${qs}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Failed to render SVG (${resp.status})`);
  }
  return resp.text();
}

export async function downloadPowerCurve(payload, fmt = "svg", styleOpts = {}) {
  const opts = typeof styleOpts === "number" ? { dpi: styleOpts } : styleOpts;
  const qs = buildPlotQuery(fmt, opts);
  const resp = await fetch(`/api/review/power-curve?${qs}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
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
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Report export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_power_report_${payload.test_family}.${fmt}`);
}

export async function downloadManuscriptBundle(bundlePayload, fmt = "html") {
  const resp = await fetch(`/api/review/manuscript-bundle?format=${fmt}`, {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(bundlePayload),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Bundle export failed (${resp.status})`);
  }
  const blob = await resp.blob();
  triggerDownload(blob, `dar_manuscript_bundle.${fmt}`);
}

export async function fetchDesignCode(payload) {
  const resp = await fetch("/api/review/code/design", {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
}

export async function fetchAnalyzeCode(payload) {
  const resp = await fetch("/api/review/code/analyze", {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(resp);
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
