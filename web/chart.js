/*
 * DOM and SVG building blocks, the order chart and the drawing strip.
 * Styling lives in forecast-widget.css.
 */

import { formatCount, formatDate, formatMonth, niceTicks } from "./format.js";

/** @typedef {Record<string, string | number | boolean>} Attrs */

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * An HTML element; the attribute `text` sets its text content.
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {Attrs} [attrs]
 * @param {(Node | string)[]} [children]
 * @returns {HTMLElementTagNameMap[K]}
 */
export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = String(v);
    else node.setAttribute(k, String(v));
  }
  node.append(...children);
  return node;
}

/**
 * An SVG element.
 * @param {string} tag
 * @param {Attrs} [attrs]
 * @param {string | null} [text]
 * @returns {SVGElement}
 */
export function svg(tag, attrs = {}, text = null) {
  const node = /** @type {SVGElement} */ (document.createElementNS(SVG_NS, tag));
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text != null) node.textContent = text;
  return node;
}

/** @param {SVGElement} node @param {string} name @param {number} v */
const set = (node, name, v) => node.setAttribute(name, v.toFixed(2));

/** @param {number} v @param {number} lo @param {number} hi */
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

let clipCount = 0;
/** A clip path whose rectangle the caller widens from the left. @param {number} height */
function growingClip(height) {
  const id = `fc-clip-${++clipCount}`;
  const rect = svg("rect", { x: 0, y: 0, width: 0, height });
  const path = svg("clipPath", { id });
  const defs = svg("defs");
  path.append(rect);
  defs.append(path);
  return { defs, rect, url: `url(#${id})` };
}

/** Calm in and out, no overshoot. @param {number} t 0..1 */
const ease = (t) => (1 - Math.cos(Math.PI * clamp(t, 0, 1))) / 2;

/**
 * Run `frame(progress)` from 0 to 1 over `ms`, eased; `frame(1)` at once when `ms` is 0.
 * @param {number} ms
 * @param {(progress: number) => void} frame
 * @returns {() => void} stops it where it is
 */
export function animate(ms, frame) {
  if (!(ms > 0) || typeof requestAnimationFrame === "undefined") {
    frame(1);
    return () => {};
  }
  let start = 0;
  let id = 0;
  /** @param {number} now */
  const tick = (now) => {
    start ||= now;
    const t = (now - start) / ms;
    frame(ease(t));
    if (t < 1) id = requestAnimationFrame(tick);
  };
  id = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(id);
}

/**
 * @typedef {object} OrderChartData
 * @property {Date[]} weeks the past weeks, Mondays
 * @property {number[]} sold units sold in each
 * @property {number[]} orders each week's order at the chosen stock level
 * @property {{ week: Date, order: number }} next the week after the data
 * @property {number} width
 * @property {string} label the accessible name
 */

/**
 * The past weeks as bars of units sold under the line of what was ordered; the part of a bar
 * above the line is a week that ran out. Next week's order stands at the right.
 * `show(pos)` reveals the first `pos` past weeks, for the draw-in.
 * @param {OrderChartData} data
 * @returns {{ node: SVGElement, show: (pos: number) => void }}
 */
export function orderChart({ weeks, sold, orders, next, width, label }) {
  const narrow = width < 560;
  const height = narrow ? 230 : 270;
  const m = { top: 26, right: 8, bottom: 28, left: narrow ? 38 : 48 };
  const n = weeks.length;
  const plotW = width - m.left - m.right;
  const plotH = height - m.top - m.bottom;
  const bottom = m.top + plotH;
  const slot = plotW / (n + 1.5); // the past weeks, a half-week gap, next week
  const cx = (/** @type {number} */ i) => m.left + (i + 0.5) * slot;
  const nx = m.left + (n + 1) * slot;
  const ticks = niceTicks(Math.max(1, ...sold, ...orders, next.order));
  const top = ticks[ticks.length - 1];
  const yy = (/** @type {number} */ v) => m.top + plotH - (v / top) * plotH;
  const half = Math.max(1.5, slot * 0.36);

  const chart = svg("svg", { class: "fc-chart", width, height, viewBox: `0 0 ${width} ${height}`, role: "img" });
  chart.setAttribute("aria-label", label);
  for (const v of ticks) {
    chart.append(svg("line", { x1: m.left, x2: width - m.right, y1: yy(v), y2: yy(v), class: "fc-grid" }));
    chart.append(svg("text", { x: m.left - 6, y: yy(v) + 4, class: "fc-tick", "text-anchor": "end" }, formatCount(v)));
  }
  const nextLabel = narrow ? "next" : "next week";
  const labelStart = width - m.right - nextLabel.length * 7;
  weeks.forEach((w, i) => {
    if (i > 0 && w.getUTCMonth() === weeks[i - 1].getUTCMonth()) return;
    if (cx(i) + 24 > labelStart) return;
    chart.append(svg("text", { x: cx(i) - half, y: bottom + 18, class: "fc-tick" }, formatMonth(w)));
  });
  chart.append(svg("text", { x: width - m.right, y: bottom + 18, class: "fc-tick", "text-anchor": "end" }, nextLabel));

  // the past weeks: what sold, and above the order the part that was not there to sell
  const groups = weeks.map((w, i) => {
    const out = sold[i] > orders[i];
    const g = svg("g");
    const covered = Math.min(sold[i], orders[i]);
    g.append(
      svg("rect", {
        x: cx(i) - half,
        y: yy(covered),
        width: 2 * half,
        height: Math.max(0, bottom - yy(covered)),
        class: "fc-bar",
      }),
    );
    if (out)
      g.append(
        svg("rect", {
          x: cx(i) - half,
          y: yy(sold[i]),
          width: 2 * half,
          height: Math.max(1, yy(orders[i]) - yy(sold[i])),
          class: "fc-over",
        }),
      );
    const hit = svg("rect", { x: cx(i) - slot / 2, y: m.top, width: slot, height: plotH, class: "fc-hit" });
    hit.append(
      svg(
        "title",
        {},
        `Week of ${formatDate(w)}: sold ${formatCount(sold[i])}, ordered ${formatCount(orders[i])}${out ? ", ran out" : ""}`,
      ),
    );
    chart.append(g);
    return { g, hit };
  });
  chart.append(svg("line", { x1: m.left, x2: width - m.right, y1: bottom, y2: bottom, class: "fc-axis" }));

  // the order, a step line over the weeks
  const clip = growingClip(height);
  chart.append(clip.defs);
  const steps = orders
    .map(
      (v, i) => `${i ? "L" : "M"}${(cx(i) - slot / 2).toFixed(1)},${yy(v).toFixed(1)}H${(cx(i) + slot / 2).toFixed(1)}`,
    )
    .join("");
  chart.append(svg("path", { d: steps, class: "fc-order", "clip-path": clip.url }));

  // next week
  const nextHalf = Math.max(half, 6);
  const labelY = Math.max(12, yy(next.order) - 8);
  chart.append(
    svg("rect", {
      x: nx - nextHalf,
      y: yy(next.order),
      width: 2 * nextHalf,
      height: Math.max(1, bottom - yy(next.order)),
      class: "fc-next",
    }),
    svg(
      "text",
      { x: width - m.right, y: labelY, class: "fc-tick fc-next-label", "text-anchor": "end" },
      `order ${formatCount(next.order)}`,
    ),
  );
  for (const { hit } of groups) chart.append(hit);

  /** @param {number} pos weeks revealed, 0..n */
  const show = (pos) => {
    groups.forEach(({ g }, k) => set(g, "opacity", clamp(pos - k, 0, 1)));
    set(clip.rect, "width", pos >= n ? width : Math.max(0, m.left + pos * slot));
  };
  show(n);
  return { node: chart, show };
}

/**
 * The strip the visitor draws weekly sales on.
 * @param {object} strip
 * @param {number[]} strip.values units per week, 0..max, edited in place
 * @param {number} strip.max
 * @param {() => void} strip.onDone runs when a stroke ends
 * @returns {SVGElement}
 */
export function drawStrip({ values, max, onDone }) {
  const n = values.length;
  const width = 520;
  const height = 120;
  const pad = 8;
  const plotW = width - 2 * pad;
  const plotH = height - 2 * pad;
  const strip = svg("svg", {
    class: "fc-drawchart",
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `Drawing area: ${n} weeks of sales, up to ${formatCount(max)} a week`,
  });
  const x = (/** @type {number} */ i) => pad + (i / (n - 1)) * plotW;
  const yy = (/** @type {number} */ v) => pad + plotH - (v / max) * plotH;
  const d = () => values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${yy(v).toFixed(1)}`).join("");
  for (let w = 13; w < n; w += 13)
    strip.append(svg("line", { x1: x(w), x2: x(w), y1: pad, y2: pad + plotH, class: "fc-grid" }));
  strip.append(svg("line", { x1: pad, x2: width - pad, y1: pad + plotH, y2: pad + plotH, class: "fc-axis" }));
  const line = svg("path", { class: "fc-drawline", d: d() });
  strip.append(line);
  /** @type {{ i: number, v: number } | null} */
  let last = null;
  /** @param {PointerEvent} e */
  const paint = (e) => {
    const rect = strip.getBoundingClientRect();
    const fx = ((e.clientX - rect.left) / rect.width) * width;
    const fy = ((e.clientY - rect.top) / rect.height) * height;
    const i = Math.round(clamp((fx - pad) / plotW, 0, 1) * (n - 1));
    const v = clamp(((pad + plotH - fy) / plotH) * max, 0, max);
    if (last && last.i !== i) {
      const dir = i > last.i ? 1 : -1;
      for (let j = last.i; j !== i; j += dir) values[j] = last.v + ((v - last.v) * (j - last.i)) / (i - last.i);
    }
    values[i] = v;
    last = { i, v };
    line.setAttribute("d", d());
  };
  strip.addEventListener("pointerdown", (e) => {
    strip.setPointerCapture(e.pointerId);
    last = null;
    paint(e);
  });
  strip.addEventListener("pointermove", (e) => {
    if (e.buttons) paint(e);
  });
  const done = () => {
    if (last) onDone();
    last = null;
  };
  strip.addEventListener("pointerup", done);
  strip.addEventListener("pointercancel", done);
  return strip;
}
