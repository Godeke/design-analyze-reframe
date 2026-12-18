/** Lightweight, zero-dependency interactive SVG power curve renderer. */

const SVG_NS = "http://www.w3.org/2000/svg";
const PRIMARY_COLOR = "#1B4F72";
const BENCH_COLORS = ["#64748B", "#0E7490", "#B45309", "#6D28D9"];
const BENCH_DASH = ["6 4", "8 3 2 3", "3 3"];

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

export function renderInteractivePowerChart(container, result) {
  container.innerHTML = "";
  const curves = result.curves || [];
  if (!curves.length) {
    container.innerHTML = '<p class="muted">No curve data available.</p>';
    return;
  }

  const allPts = curves.flatMap((c) => c.points);
  const minN = Math.min(...allPts.map((p) => p.n));
  const maxN = Math.max(...allPts.map((p) => p.n), minN + 1);

  const W = 720;
  const H = 310;
  const pad = { top: 20, right: 24, bottom: 44, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xScale = (n) => pad.left + ((n - minN) / (maxN - minN)) * plotW;
  const yScale = (p) => pad.top + (1 - p) * plotH;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    style: "width: 100%; height: auto; display: block;",
    role: "img",
    "aria-label": `Power curve for ${result.test_label}`,
  });

  // Grid & Y ticks
  for (let i = 0; i <= 5; i++) {
    const pVal = i * 0.2;
    const y = yScale(pVal);
    svg.appendChild(
      el("line", {
        x1: pad.left,
        x2: W - pad.right,
        y1: y,
        y2: y,
        stroke: "#E2E8F0",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x: pad.left - 10,
          y: y + 4,
          "text-anchor": "end",
          fill: "#475569",
          "font-size": 11,
        },
        pVal.toFixed(1)
      )
    );
  }

  // Reference thresholds 0.80 and 0.90
  for (const thresh of [0.8, 0.9]) {
    const y = yScale(thresh);
    svg.appendChild(
      el("line", {
        x1: pad.left,
        x2: W - pad.right,
        y1: y,
        y2: y,
        stroke: "#94A3B8",
        "stroke-width": 1.1,
        "stroke-dasharray": "3 3",
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x: pad.left + 6,
          y: y - 4,
          "text-anchor": "start",
          fill: "#64748B",
          "font-size": 10.5,
        },
        `Power = ${thresh.toFixed(2)}`
      )
    );
  }

  // X ticks
  const tickCount = 6;
  for (let i = 0; i <= tickCount; i++) {
    const nVal = Math.round(minN + ((maxN - minN) * i) / tickCount);
    const x = xScale(nVal);
    svg.appendChild(
      el("line", {
        x1: x,
        x2: x,
        y1: H - pad.bottom,
        y2: H - pad.bottom + 5,
        stroke: "#334155",
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x,
          y: H - pad.bottom + 18,
          "text-anchor": "middle",
          fill: "#475569",
          "font-size": 11,
        },
        nVal.toLocaleString()
      )
    );
  }

  // Axes
  svg.appendChild(
    el("line", {
      x1: pad.left,
      x2: pad.left,
      y1: pad.top,
      y2: H - pad.bottom,
      stroke: "#334155",
      "stroke-width": 1.2,
    })
  );
  svg.appendChild(
    el("line", {
      x1: pad.left,
      x2: W - pad.right,
      y1: H - pad.bottom,
      y2: H - pad.bottom,
      stroke: "#334155",
      "stroke-width": 1.2,
    })
  );

  // Axis labels
  svg.appendChild(
    el(
      "text",
      {
        x: pad.left + plotW / 2,
        y: H - 6,
        "text-anchor": "middle",
        fill: "#0F172A",
        "font-size": 12,
        "font-weight": 600,
      },
      "Total Sample Size (N)"
    )
  );
  svg.appendChild(
    el(
      "text",
      {
        x: 15,
        y: pad.top + plotH / 2,
        "text-anchor": "middle",
        fill: "#0F172A",
        "font-size": 12,
        "font-weight": 600,
        transform: `rotate(-90 15 ${pad.top + plotH / 2})`,
      },
      "Statistical Power (1 − β)"
    )
  );

  // Plot lines
  const styledSeries = [];
  let benchIdx = 0;
  for (const s of curves) {
    const color = s.is_primary ? PRIMARY_COLOR : BENCH_COLORS[benchIdx % BENCH_COLORS.length];
    const dash = s.is_primary ? null : BENCH_DASH[benchIdx % BENCH_DASH.length];
    if (!s.is_primary) benchIdx++;
    styledSeries.push({ ...s, color, dash });

    const dAttr = s.points
      .map((pt, idx) => `${idx === 0 ? "M" : "L"}${xScale(pt.n).toFixed(1)},${yScale(pt.power).toFixed(1)}`)
      .join(" ");

    const pathAttrs = {
      d: dAttr,
      fill: "none",
      stroke: color,
      "stroke-width": s.is_primary ? 2.6 : 1.6,
      opacity: s.is_primary ? 1 : 0.85,
    };
    if (dash) pathAttrs["stroke-dasharray"] = dash;
    svg.appendChild(el("path", pathAttrs));
  }

  // Operating point marker
  const opX = xScale(result.total_n);
  const opY = yScale(result.achieved_power);
  svg.appendChild(
    el("line", {
      x1: opX,
      x2: opX,
      y1: opY,
      y2: H - pad.bottom,
      stroke: "#B91C1C",
      "stroke-width": 1.1,
      "stroke-dasharray": "4 3",
      opacity: 0.65,
    })
  );
  svg.appendChild(
    el("circle", {
      cx: opX,
      cy: opY,
      r: 5.5,
      fill: "#B91C1C",
      stroke: "#FFFFFF",
      "stroke-width": 1.8,
    })
  );

  // Hover crosshair + interactive overlay
  const hoverLine = el("line", {
    x1: pad.left,
    x2: pad.left,
    y1: pad.top,
    y2: H - pad.bottom,
    stroke: "#0F172A",
    "stroke-width": 1,
    "stroke-dasharray": "2 2",
    opacity: 0,
  });
  svg.appendChild(hoverLine);

  const tooltip = document.createElement("div");
  tooltip.className = "chart-tooltip hidden";

  const overlay = el("rect", {
    x: pad.left,
    y: pad.top,
    width: plotW,
    height: plotH,
    fill: "transparent",
    style: "cursor: crosshair;",
  });

  const primarySeries = styledSeries.find((s) => s.is_primary) || styledSeries[0];
  overlay.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * W;
    const clampedX = Math.max(pad.left, Math.min(W - pad.right, relX));
    const hoveredN = minN + ((clampedX - pad.left) / plotW) * (maxN - minN);

    // Snap to nearest point on primary curve
    let nearest = primarySeries.points[0];
    let bestDist = Infinity;
    for (const pt of primarySeries.points) {
      const dist = Math.abs(pt.n - hoveredN);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = pt;
      }
    }

    const snapX = xScale(nearest.n);
    hoverLine.setAttribute("x1", snapX);
    hoverLine.setAttribute("x2", snapX);
    hoverLine.setAttribute("opacity", "0.55");

    const lines = [`<strong>N = ${nearest.n.toLocaleString()}</strong>`];
    for (const s of styledSeries) {
      let pt = s.points[0];
      let d = Infinity;
      for (const p of s.points) {
        if (Math.abs(p.n - nearest.n) < d) {
          d = Math.abs(p.n - nearest.n);
          pt = p;
        }
      }
      if (pt) {
        lines.push(
          `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${s.color};margin-right:6px;"></span>${s.label}: <strong>${pt.power.toFixed(3)}</strong>`
        );
      }
    }

    tooltip.innerHTML = lines.join("<br />");
    tooltip.classList.remove("hidden");

    const wrapperRect = container.getBoundingClientRect();
    const leftPx = evt.clientX - wrapperRect.left;
    const topPx = evt.clientY - wrapperRect.top;
    const flipLeft = leftPx > wrapperRect.width * 0.62;
    tooltip.style.left = flipLeft ? `${Math.max(8, leftPx - 190)}px` : `${leftPx + 14}px`;
    tooltip.style.top = `${Math.max(8, topPx - 20)}px`;
  });

  overlay.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("opacity", "0");
    tooltip.classList.add("hidden");
  });

  svg.appendChild(overlay);
  container.appendChild(svg);
  container.appendChild(tooltip);

  // Clean legend below chart
  const legend = document.createElement("div");
  legend.className = "chart-legend";
  for (const s of styledSeries) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const swatch = document.createElement("span");
    swatch.className = "legend-swatch";
    swatch.style.background = s.color;
    if (s.dash) {
      swatch.style.background = "transparent";
      swatch.style.borderTop = `2px dashed ${s.color}`;
    }
    item.appendChild(swatch);
    item.appendChild(document.createTextNode(s.label));
    legend.appendChild(item);
  }
  container.appendChild(legend);
}
