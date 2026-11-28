"""Self-contained interactive HTML/SVG line charts of analysis tables (no CDN, no dependencies).

    html = build_chart_page(cycles, filter_by="case", color_by="estimator", dash_by="refiner",
                            y_options={"l2_rel": "Relative L2 error", "effectivity_energy": "Effectivity"})
    write_chart_page("chart.html", html)

Colors come from the host theme's CSS variables (`--chart-1` .. `--chart-6`, `--card`,
`--foreground`, `--border`, `--muted-foreground`, `--popover`, ...) with a validated standalone
fallback palette for light and dark mode. Every series keeps the color of its `color_by`
value (fixed order, never re-assigned when filtering). The page has a filter row, legend
toggles, a nearest-point tooltip, optional reference slopes, and a table view of the
filtered data.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .tables import Table

__all__ = ["build_chart_page", "write_chart_page"]

MAX_COLORS = 6

_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --c-surface: var(--card, #ffffff);
    --c-page: var(--background, #f9f9f9);
    --c-ink: var(--foreground, #191919);
    --c-ink-2: var(--muted-foreground, #666666);
    --c-grid: var(--border, #e7e7e7);
    --c-axis: var(--border, #c2c2c2);
    --c-pop: var(--popover, #ffffff);
    --c-pop-ink: var(--popover-foreground, #191919);
    --c-control: var(--secondary, #f2f2f2);
    --s1: var(--chart-1, #257de0); --s2: var(--chart-2, #f47230); --s3: var(--chart-3, #00b894);
    --s4: var(--chart-4, #f2a600); --s5: var(--chart-5, #ee7fac); --s6: var(--chart-6, #008a17);
    --radius: 8px;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --c-surface: var(--card, #191919); --c-page: var(--background, #0b0b0b);
      --c-ink: var(--foreground, #efefef); --c-ink-2: var(--muted-foreground, #9c9c9c);
      --c-grid: var(--border, #303030); --c-axis: var(--border, #474747);
      --c-pop: var(--popover, #222222); --c-pop-ink: var(--popover-foreground, #efefef);
      --c-control: var(--secondary, #262626);
      --s1: var(--chart-1, #338ced); --s2: var(--chart-2, #e76624); --s3: var(--chart-3, #00a888);
      --s4: var(--chart-4, #d28e05); --s5: var(--chart-5, #e24d8b); --s6: var(--chart-6, #0aac23);
    }
  }
  :root[data-theme="dark"] {
    --c-surface: var(--card, #191919); --c-page: var(--background, #0b0b0b);
    --c-ink: var(--foreground, #efefef); --c-ink-2: var(--muted-foreground, #9c9c9c);
    --c-grid: var(--border, #303030); --c-axis: var(--border, #474747);
    --c-pop: var(--popover, #222222); --c-pop-ink: var(--popover-foreground, #efefef);
    --c-control: var(--secondary, #262626);
    --s1: var(--chart-1, #338ced); --s2: var(--chart-2, #e76624); --s3: var(--chart-3, #00a888);
    --s4: var(--chart-4, #d28e05); --s5: var(--chart-5, #e24d8b); --s6: var(--chart-6, #0aac23);
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 12px 16px; background: var(--c-page); color: var(--c-ink);
         font-family: var(--font-sans, system-ui, -apple-system, sans-serif); font-size: 13px; }
  h1 { font-size: 15px; font-weight: 600; margin: 0 0 8px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-bottom: 10px; }
  .group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .group-label { font-size: 11px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: var(--c-ink-2); }
  select, button.pill { font: inherit; font-size: 12px; color: var(--c-ink); background: var(--c-control);
         border: 1px solid var(--c-grid); border-radius: 6px; padding: 3px 8px; cursor: pointer; }
  button.pill { border-radius: 999px; display: inline-flex; align-items: center; gap: 6px; }
  button.pill[aria-pressed="false"] { opacity: .4; text-decoration: line-through; }
  .key { width: 16px; height: 0; border-top: 2px solid var(--c-ink); display: inline-block; }
  .key.dash1 { border-top-style: dashed; } .key.dash2 { border-top-style: dotted; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 10px; }
  .card { position: relative; background: var(--c-surface); border: 1px solid var(--c-grid); border-radius: var(--radius); padding: 10px 12px 6px; }
  .card-title { font-size: 13px; font-weight: 600; } .card-sub { font-size: 11px; color: var(--c-ink-2); }
  svg { width: 100%; height: 300px; display: block; overflow: visible; }
  .gridline { stroke: var(--c-grid); stroke-width: 1; } .axis { stroke: var(--c-axis); stroke-width: 1; }
  .tick { fill: var(--c-ink-2); font-size: 10px; font-family: var(--font-mono, ui-monospace, monospace); }
  .axis-title { fill: var(--c-ink-2); font-size: 11px; }
  .ref { stroke: var(--c-ink-2); stroke-width: 1; stroke-dasharray: 2 4; opacity: .6; }
  .ref-label { fill: var(--c-ink-2); font-size: 10px; }
  .tooltip { position: absolute; pointer-events: none; display: none; background: var(--c-pop); color: var(--c-pop-ink);
             border: 1px solid var(--c-grid); border-radius: 6px; padding: 6px 8px; font-size: 11px; line-height: 1.45;
             box-shadow: 0 4px 14px rgba(0,0,0,.18); z-index: 5; white-space: nowrap; }
  .tooltip strong { font-family: var(--font-mono, ui-monospace, monospace); font-size: 12px; }
  .note { font-size: 11px; color: var(--c-ink-2); margin-top: 8px; }
  details { margin-top: 10px; } summary { cursor: pointer; color: var(--c-ink-2); font-size: 12px; }
  table { border-collapse: collapse; font-size: 11px; margin-top: 6px; }
  th, td { border-bottom: 1px solid var(--c-grid); padding: 3px 8px; text-align: right; font-family: var(--font-mono, ui-monospace, monospace); }
  th { color: var(--c-ink-2); font-weight: 600; } td.text, th.text { text-align: left; font-family: inherit; }
  .scroll { overflow-x: auto; max-height: 360px; overflow-y: auto; }
</style>
</head>
<body>
<h1 id="title"></h1>
<div class="toolbar" id="toolbar"></div>
<div class="grid" id="panels"></div>
<div class="note" id="note"></div>
<details><summary>Table view</summary><div class="scroll" id="table"></div></details>
<script>
const SPEC = __SPEC__;
const ROWS = SPEC.rows;
const Y_LABELS = new Map(SPEC.y_options);   // ordered [key, label] pairs
const NS = "http://www.w3.org/2000/svg";
const state = {
  filter: SPEC.filter_by ? SPEC.filter_values[0] : null,
  colors: new Set(SPEC.color_values),
  dashes: new Set(SPEC.dash_values),
  metric: SPEC.y_options[0][0],
  scale: SPEC.default_scale,
};
document.getElementById("title").textContent = SPEC.title;
document.getElementById("note").textContent = SPEC.note || "";
const colorOf = (v) => `var(--s${(SPEC.color_values.indexOf(v) % 6) + 1})`;
const dashOf = (v) => SPEC.dash_values.indexOf(v);
const DASH_ARRAYS = ["", "6 3", "2 3"];

function el(tag, attrs, text) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = text;
  return n;
}
function html(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
// ---- pure helpers (no DOM; tests/test_analysis.py runs this block in node)
function fmt(v) {
  if (v === null || v === undefined || typeof v !== "number" || !Number.isFinite(v)) return v === null || v === undefined ? "-" : String(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  const a = Math.abs(v);
  return a >= 1e-2 && a < 1e4 ? v.toPrecision(3) : v.toExponential(2);
}
function usable(v, log) { return typeof v === "number" && Number.isFinite(v) && (!log || v > 0); }
function scale(lo, hi, log, a, b) {
  if (log) { const l0 = Math.log10(lo), l1 = Math.log10(hi), s = (l1 - l0) || 1; return v => a + (Math.log10(v) - l0) / s * (b - a); }
  const s = (hi - lo) || 1; return v => a + (v - lo) / s * (b - a);
}
const MAX_TICKS = 50;   // hard cap: a tick loop can never run away (huge ranges, steps below one ulp)
function ticks(lo, hi, log) {
  if (log) {
    // Decades within the positive doubles (10^-323 is the smallest power of ten above 0).
    let p0 = Math.max(-323, Math.floor(Math.log10(lo))), p1 = Math.min(308, Math.ceil(Math.log10(hi)));
    if (p0 >= p1) { p0 = Math.max(-323, p1 - 1); p1 = Math.min(308, p0 + 2); }
    const step = Math.max(1, Math.ceil((p1 - p0) / 6)); const out = [];
    for (let p = p0; p <= p1 && out.length < MAX_TICKS; p += step) out.push(Math.pow(10, p));
    return { lo: Math.pow(10, p0), hi: Math.pow(10, p1), values: out };
  }
  if (lo === hi) { const d = Math.abs(lo) * 1e-6 || 1; lo -= d; hi += d; }
  const raw = (hi - lo) / 5;
  if (!Number.isFinite(raw) || !(raw > 0)) return { lo, hi, values: [lo, hi] };
  const mag = Math.pow(10, Math.floor(Math.log10(raw))), step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw) || raw;
  const t0 = Math.floor(lo / step) * step, t1 = Math.ceil(hi / step) * step, out = [];
  if (!Number.isFinite(t0) || !Number.isFinite(t1)) return { lo, hi, values: [lo, hi] };
  for (let i = 0, t = t0; t <= t1 + step / 2 && out.length < MAX_TICKS; t = t0 + (++i) * step) {
    out.push(+t.toPrecision(12));
    if (t0 + (i + 1) * step <= t) break;   // no progress: the step is below one ulp of t
  }
  return { lo: t0, hi: t1, values: out };
}
function tickLabel(v, log) { return log ? (v >= 1e-2 && v < 1e4 ? String(+v.toPrecision(3)) : "1e" + Math.round(Math.log10(v))) : fmt(v); }
// SVG path through the rows in order; a row that is not ok(r) (missing, NaN, <= 0 on a log
// axis) ends the current segment, so the line never bridges a gap. "" if no segment has two points.
function seriesPath(rows, ok, px, py) {
  const parts = [];
  let run = 0;
  for (const r of rows) {
    if (!ok(r)) { run = 0; continue; }
    parts.push(`${run ? "L" : "M"}${px(r).toFixed(1)},${py(r).toFixed(1)}`);
    run += 1;
  }
  return parts.some(s => s[0] === "L") ? parts.join(" ") : "";
}
// ---- end of pure helpers

// ---- toolbar: one row of filters above the charts
const toolbar = document.getElementById("toolbar");
function addSelect(label, options, value, onChange) {
  const g = html("div", "group"); g.appendChild(html("span", "group-label", label));
  const s = document.createElement("select");
  for (const [v, text] of options) { const o = document.createElement("option"); o.value = v; o.textContent = text; s.appendChild(o); }
  s.value = value; s.addEventListener("change", () => onChange(s.value)); g.appendChild(s); toolbar.appendChild(g); return s;
}
function addToggles(label, values, set, keyFor) {
  if (values.length < 2) return;
  const g = html("div", "group"); g.appendChild(html("span", "group-label", label));
  for (const v of values) {
    const b = html("button", "pill"); b.type = "button"; b.setAttribute("aria-pressed", "true");
    b.appendChild(keyFor(v)); b.appendChild(document.createTextNode(String(v)));
    b.addEventListener("click", () => {
      if (set.has(v)) set.delete(v); else set.add(v);
      b.setAttribute("aria-pressed", set.has(v) ? "true" : "false"); render();
    });
    g.appendChild(b);
  }
  toolbar.appendChild(g);
}
if (SPEC.filter_by) addSelect(SPEC.filter_by, SPEC.filter_values.map(v => [v, v]), state.filter, v => { state.filter = v; render(); });
addSelect("metric", SPEC.y_options, state.metric, v => { state.metric = v; render(); });
const scaleSelect = addSelect("scale", [["log", "log"], ["linear", "linear"]], state.scale, v => { state.scale = v; render(); });
addToggles(SPEC.color_by || "series", SPEC.color_values, state.colors, v => { const k = html("span", "key"); k.style.borderTopColor = colorOf(v); return k; });
addToggles(SPEC.dash_by || "", SPEC.dash_values, state.dashes, v => html("span", "key dash" + dashOf(v)));

// ---- panels: one per x option
const panels = document.getElementById("panels");
const PANELS = SPEC.x_options.map(x => {
  const card = html("div", "card");
  const head = html("div"); head.appendChild(html("span", "card-title", x.label + "  ")); const sub = html("span", "card-sub"); head.appendChild(sub);
  card.appendChild(head);
  const svg = el("svg", { viewBox: "0 0 360 300", preserveAspectRatio: "none", role: "img" });
  card.appendChild(svg);
  const tip = html("div", "tooltip"); card.appendChild(tip);
  panels.appendChild(card);
  return { x, svg, tip, sub };
});

function visibleRows() {
  return ROWS.filter(r => (!SPEC.filter_by || String(r[SPEC.filter_by]) === state.filter)
    && (!SPEC.color_by || state.colors.has(String(r[SPEC.color_by])))
    && (!SPEC.dash_by || state.dashes.has(String(r[SPEC.dash_by]))));
}
function renderPanel(p, rows) {
  const svg = p.svg; svg.textContent = "";
  const W = 360, H = 300, L = 56, R = 12, T = 10, B = 40;
  const ylog = state.scale === "log", xlog = !!p.x.log, metric = state.metric;
  const pts = rows.filter(r => usable(r[metric], ylog) && usable(r[p.x.key], xlog));
  if (!pts.length) { svg.appendChild(el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "axis-title" }, "No data for this selection")); p.sub.textContent = ""; return; }
  const xs = pts.map(r => r[p.x.key]), ys = pts.map(r => r[metric]);
  const xt = ticks(Math.min(...xs), Math.max(...xs), xlog), yt = ticks(Math.min(...ys), Math.max(...ys), ylog);
  const X = scale(xt.lo, xt.hi, xlog, L, W - R), Y = scale(yt.lo, yt.hi, ylog, H - B, T);
  for (const v of yt.values) {
    svg.appendChild(el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" }));
    svg.appendChild(el("text", { x: L - 6, y: Y(v) + 3.5, "text-anchor": "end", class: "tick" }, tickLabel(v, ylog)));
  }
  const xv = xt.values.length > 7 ? xt.values.filter((_, i) => i % 2 === 0) : xt.values;
  for (const v of xv) svg.appendChild(el("text", { x: X(v), y: H - B + 14, "text-anchor": "middle", class: "tick" }, tickLabel(v, xlog)));
  svg.appendChild(el("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
  svg.appendChild(el("text", { x: L + (W - L - R) / 2, y: H - 6, "text-anchor": "middle", class: "axis-title" }, p.x.label));
  svg.appendChild(el("text", { x: 12, y: T + (H - T - B) / 2, "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 12 ${T + (H - T - B) / 2})` }, Y_LABELS.get(metric)));

  // Reference slopes (log-log only), anchored at the first point of the selection.
  for (const ref of SPEC.references) {
    if (ref.x !== p.x.key || !xlog || !ylog || (ref.metrics && !ref.metrics.includes(metric))) continue;
    const start = pts.reduce((a, b) => (b[p.x.key] < a[p.x.key] ? b : a));
    const x0 = start[p.x.key], y0 = start[metric], x1 = Math.max(...xs), y1 = y0 * Math.pow(x1 / x0, ref.slope);
    if (x1 <= x0 * 1.2) continue;
    svg.appendChild(el("line", { x1: X(x0), y1: Y(y0), x2: X(x1), y2: Math.max(T, Math.min(H - B, Y(y1))), class: "ref" }));
    svg.appendChild(el("text", { x: X(x1) - 2, y: Math.max(T + 10, Math.min(H - B - 4, Y(y1) - 4)), "text-anchor": "end", class: "ref-label" }, ref.label));
  }

  // Series: one per (color, dash) pair, in fixed order. Every row of a series is kept, in
  // cycle order, so a missing or unusable value (NaN, or <= 0 on a log axis) breaks the line
  // into separate segments instead of drawing straight through the gap.
  const series = new Map();
  for (const r of rows) {
    const key = JSON.stringify([SPEC.series_by.map(k => String(r[k]))]);
    if (!series.has(key)) series.set(key, []);
    series.get(key).push(r);
  }
  const marks = [];
  let shown = 0;
  for (const [, all] of [...series.entries()].sort()) {
    const ok = (r) => usable(r[metric], ylog) && usable(r[p.x.key], xlog);
    if (!all.some(ok)) continue;
    const byCycle = all.every(r => typeof r.cycle === "number");
    all.sort((a, b) => byCycle ? a.cycle - b.cycle : (ok(a) && ok(b) ? a[p.x.key] - b[p.x.key] : 0));
    shown += 1;
    const first = all.find(ok);
    const c = SPEC.color_by ? colorOf(String(first[SPEC.color_by])) : "var(--s1)";
    const dash = SPEC.dash_by ? DASH_ARRAYS[dashOf(String(first[SPEC.dash_by])) % 3] : "";
    const d = seriesPath(all, ok, r => X(r[p.x.key]), r => Y(r[metric]));
    if (d) {
      const attrs = { d, fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round" };
      if (dash) attrs["stroke-dasharray"] = dash;
      svg.appendChild(el("path", attrs));
    }
    for (const r of all.filter(ok)) {
      const cx = X(r[p.x.key]), cy = Y(r[metric]);
      svg.appendChild(el("circle", { cx, cy, r: 3.5, fill: c, stroke: "var(--c-surface)", "stroke-width": 1.5 }));
      marks.push({ cx, cy, r });
    }
  }
  p.sub.textContent = `${shown} series, ${pts.length} points`;

  // Nearest-point tooltip: the pointer only has to be closest, not on the mark.
  const ring = el("circle", { r: 6, fill: "none", stroke: "var(--c-ink)", "stroke-width": 1.5, visibility: "hidden" });
  svg.appendChild(ring);
  const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  svg.appendChild(hit);
  const hide = () => { p.tip.style.display = "none"; ring.setAttribute("visibility", "hidden"); };
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("pointermove", (evt) => {
    const box = svg.getBoundingClientRect(), sx = W / box.width, sy = H / box.height;
    const mx = (evt.clientX - box.left) * sx, my = (evt.clientY - box.top) * sy;
    let best = null, bd = Infinity;
    for (const m of marks) { const d = (m.cx - mx) ** 2 + (m.cy - my) ** 2; if (d < bd) { bd = d; best = m; } }
    if (!best) return hide();
    ring.setAttribute("cx", best.cx); ring.setAttribute("cy", best.cy); ring.setAttribute("visibility", "visible");
    p.tip.textContent = "";
    const value = html("strong", "", fmt(best.r[metric])); p.tip.appendChild(value);
    p.tip.appendChild(document.createTextNode(`  ${Y_LABELS.get(metric)}`));
    for (const k of SPEC.tooltip) { p.tip.appendChild(document.createElement("br")); p.tip.appendChild(document.createTextNode(`${k}: ${fmt(best.r[k])}`)); }
    p.tip.style.display = "block";
    const card = p.svg.parentElement.getBoundingClientRect();
    const left = Math.min(card.width - p.tip.offsetWidth - 6, Math.max(6, evt.clientX - card.left + 12));
    p.tip.style.left = left + "px"; p.tip.style.top = Math.max(6, evt.clientY - card.top - p.tip.offsetHeight - 10) + "px";
  });
}

function renderTable(rows) {
  const host = document.getElementById("table"); host.textContent = "";
  const t = document.createElement("table"), head = document.createElement("tr");
  for (const c of SPEC.table_columns) { const th = html("th", typeof rows[0]?.[c] === "number" ? "" : "text", c); head.appendChild(th); }
  t.appendChild(head);
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const c of SPEC.table_columns) tr.appendChild(html("td", typeof r[c] === "number" ? "" : "text", fmt(r[c])));
    t.appendChild(tr);
  }
  host.appendChild(t);
}

function render() {
  const rows = visibleRows();
  for (const p of PANELS) renderPanel(p, rows);
  renderTable(rows);
}
render();
</script>
</body>
</html>
"""


def _jsonable(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else None
    return str(v)


def build_chart_page(
    table: Table | Iterable[Mapping[str, Any]],
    *,
    y_options: Mapping[str, str],
    x_options: Sequence[Mapping[str, Any]] = ({"key": "cycle", "label": "AMR cycle"}, {"key": "n_nodes", "label": "Nodes (log)", "log": True}),
    filter_by: str | None = None,
    color_by: str | None = None,
    dash_by: str | None = None,
    series_by: Sequence[str] | None = None,
    tooltip: Sequence[str] = ("cycle", "n_nodes"),
    table_columns: Sequence[str] | None = None,
    references: Sequence[Mapping[str, Any]] = (),
    title: str = "Convergence",
    note: str = "",
    default_scale: str = "log",
) -> str:
    """An interactive page of line charts, one panel per `x_options` entry.

    - `y_options`: metric column -> label, chosen with a select (the first is shown first).
    - `x_options`: `{"key", "label", "log"}` per panel (default: cycle and log nodes).
    - `filter_by`: a column shown one value at a time (e.g. the case).
    - `color_by` / `dash_by`: columns mapped to series color (at most six values) and line dash
      (at most three); both get legend toggles. `series_by` (default: every choice key, or
      `[color_by, dash_by]`) splits rows into lines.
    - `references`: reference slopes on log-log panels, `{"x": "n_nodes", "slope": -2/3,
      "label": "N^-2/3", "metrics": [...]}` (drawn from the leftmost visible point).
    - `tooltip`, `table_columns`: columns listed in the tooltip and the table view.

    Non-finite numbers become `null`; a missing or unusable point (NaN, or <= 0 on a log axis)
    splits its line into separate segments. Text is inserted with `textContent` only, and the
    embedded JSON escapes `<`, `>`, `&`, U+2028 and U+2029.
    """
    rows_in = list(table.rows if isinstance(table, Table) else table)
    keys = list(table.keys) if isinstance(table, Table) else []

    def distinct(col: str | None) -> list[str]:
        if col is None:
            return []
        out: dict[str, None] = {}
        for r in rows_in:
            out.setdefault(str(r.get(col)), None)
        return list(out)

    color_values, dash_values = distinct(color_by), distinct(dash_by)
    if not y_options:
        raise ValueError("y_options must name at least one column")
    if len(color_values) > MAX_COLORS:
        raise ValueError(f"color_by={color_by!r} has {len(color_values)} values; at most {MAX_COLORS} colors (facet with filter_by instead)")
    if len(dash_values) > 3:
        raise ValueError(f"dash_by={dash_by!r} has {len(dash_values)} values; at most 3 dash styles")
    split = list(series_by) if series_by is not None else (keys or [c for c in (color_by, dash_by) if c])
    columns = set(y_options) | {x["key"] for x in x_options} | set(tooltip) | set(split)
    columns |= {c for c in (filter_by, color_by, dash_by) if c}
    shown = list(table_columns) if table_columns is not None else [
        *[c for c in (filter_by, color_by, dash_by) if c], *[k for k in keys if k not in (filter_by, color_by, dash_by)],
        *[x["key"] for x in x_options if x["key"] not in keys], *y_options,
    ]
    shown = list(dict.fromkeys(shown))
    columns |= set(shown)
    rows = []
    for r in rows_in:
        row = {c: _jsonable(r.get(c)) for c in columns}
        for c in (filter_by, color_by, dash_by):
            if c:
                row[c] = str(r.get(c))
        rows.append(row)
    spec = {
        "title": title,
        "note": note,
        "rows": rows,
        "y_options": [[k, v] for k, v in y_options.items()],
        "x_options": [dict(x) for x in x_options],
        "filter_by": filter_by,
        "filter_values": distinct(filter_by),
        "color_by": color_by,
        "color_values": color_values,
        "dash_by": dash_by,
        "dash_values": dash_values,
        "series_by": split,
        "tooltip": [c for c in dict.fromkeys([*split, *tooltip]) if c not in y_options],
        "table_columns": shown,
        "references": [dict(r) for r in references],
        "default_scale": default_scale if default_scale in ("log", "linear") else "log",
    }
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    values = {"TITLE": safe_title, "SPEC": _script_json(spec)}
    # One pass, so a title or label containing "__SPEC__" is never substituted again.
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], _TEMPLATE)


_PLACEHOLDER = re.compile(r"__(TITLE|SPEC)__")
_SCRIPT_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def _script_json(value: Any) -> str:
    """JSON that is safe inside a <script> element: `<`, `>`, `&`, U+2028 and U+2029 are \\u escapes."""
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return re.sub("[<>&\u2028\u2029]", lambda m: _SCRIPT_ESCAPES[m.group(0)], text)


def write_chart_page(path: str | os.PathLike[str], html: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
