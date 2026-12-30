/*
 * How much should a shop order for next week? Widget v3.1.1.
 * Vanilla ES modules, no build step, no dependencies. The model (gradient-boosted trees read
 * from a JSON file) runs on the visitor's device.
 *
 *   import { createForecastWidget } from "./forecast-widget.js";
 *   createForecastWidget(document.querySelector("#demo"));
 *
 * Pick a product and read next week's order as one number; choose how much stock to keep
 * (Lean, Balanced, Safe); the chart and two lines below it show how those orders would have
 * done over the last six months against ordering what sold the week before; try your own
 * numbers.
 *
 *   config.js     options and the switches in the page URL
 *   series.js     weeks and series statistics
 *   model.js      features and the tree walk (mirror features.py, XGBoost and train.py)
 *   orders.js     orders from forecasts and the order simulation (mirror evaluate.py)
 *   input.js      the visitor's own numbers
 *   format.js     dates, counts and the sentences
 *   chart.js      DOM helpers and the charts
 */

import { animate, drawStrip, el, orderChart, svg } from "./chart.js";
import { DEFAULTS, readUrlOptions } from "./config.js";
import { formatCount, formatDate, formatWeek, orderSentence, tradeOff, weeksText } from "./format.js";
import { parseWeekly } from "./input.js";
import { forecastWeek, SCALE_WEEKS } from "./model.js";
import { levelQuantile, orderUnits, rolling, simulate, STOCK } from "./orders.js";
import { addDays, addWeeks, mondayOf, parseDate } from "./series.js";

/** @typedef {import("./model.js").Model} Model */
/** @typedef {import("./orders.js").Tally} Tally */
/**
 * A showcase product in showcase.json.
 * @typedef {object} Product
 * @property {string} code
 * @property {string} name
 * @property {number[]} units every week from first_week
 */
/**
 * showcase.json as export.py writes it.
 * @typedef {object} Showcase
 * @property {string} first_week
 * @property {Product[]} products
 */
/**
 * What the widget forecasts: a showcase product or the visitor's numbers.
 * @typedef {object} Source
 * @property {string} name
 * @property {number[]} units one per week, oldest first
 * @property {Date} firstWeek the Monday of units[0]
 * @property {Product | null} product
 */
/**
 * Everything computed for a source that does not depend on the level.
 * @typedef {object} View
 * @property {Source} source
 * @property {number[]} quantiles
 * @property {Date[]} weeks the past weeks replayed, Mondays
 * @property {number[]} sold units sold in each
 * @property {number[]} habit what sold the week before each
 * @property {number[][]} forecasts the model's quantiles for each past week
 * @property {Date} nextWeek the week after the data
 * @property {number[]} next its quantiles
 */
/**
 * The numbers for one level.
 * @typedef {object} LevelStats
 * @property {number} level run out one week in `level`
 * @property {number[]} orders the model's order for each past week
 * @property {Tally} habit ordering what sold the week before
 * @property {Tally} model
 */

const BACKTEST_WEEKS = 26;
/** The shortest series: the weeks the scale needs and one past week to look back on. */
export const MIN_WEEKS = SCALE_WEEKS + 1;

/**
 * The past weeks, the model's forecasts for them and next week's forecast.
 * @param {Model} model
 * @param {Source} source
 * @returns {View}
 */
export function computeView(model, source) {
  const y = source.units;
  if (y.length < MIN_WEEKS)
    throw new RangeError(`The model needs at least ${MIN_WEEKS} weeks of sales, got ${y.length}.`);
  const from = y.length - Math.min(BACKTEST_WEEKS, y.length - SCALE_WEEKS);
  const weekOf = (/** @type {number} */ t) => addWeeks(source.firstWeek, t);
  const forecast = (/** @type {number[]} */ h, /** @type {number} */ t) =>
    /** @type {number[]} */ (forecastWeek(model, h, weekOf(t)));
  return {
    source,
    quantiles: model.quantiles,
    weeks: y.slice(from).map((_, i) => weekOf(from + i)),
    sold: y.slice(from),
    habit: y.slice(from - 1, -1),
    forecasts: rolling(y, from, forecast),
    nextWeek: weekOf(y.length),
    next: forecast(y, y.length),
  };
}

/**
 * The model's orders at one level, and how they and the habit would have done.
 * @param {View} view
 * @param {number} level run out one week in `level`
 * @returns {LevelStats}
 */
export function levelStats(view, level) {
  const j = view.quantiles.indexOf(levelQuantile(level));
  const orders = view.forecasts.map((q) => orderUnits(q[j]));
  return { level, orders, habit: simulate(view.sold, view.habit), model: simulate(view.sold, orders) };
}

/** "the last six months" or "the last 12 weeks". @param {View} view */
const period = (view) =>
  view.weeks.length === BACKTEST_WEEKS ? "the last six months" : `the last ${weeksText(view.weeks.length)}`;

/** A legend entry: a small mark and its words. @param {string} kind @param {string} text */
function legendItem(kind, text) {
  const mark = svg("svg", { width: 18, height: 12, viewBox: "0 0 18 12", "aria-hidden": "true" });
  if (kind === "order") mark.append(svg("line", { x1: 1, x2: 17, y1: 6, y2: 6, class: "fc-order" }));
  else mark.append(svg("rect", { x: 5, y: 1, width: 8, height: 10, class: kind === "over" ? "fc-over" : "fc-bar" }));
  return el("span", { class: "fc-legend-item" }, [mark, text]);
}

/**
 * @typedef {object} Widget
 * @property {HTMLElement} element the root
 * @property {object} state the loaded data and the current view, read-only
 * @property {(code: string) => void} setProduct
 * @property {(level: number) => void} setLevel a level of STOCK
 * @property {(units: number[]) => void} useNumbers forecast the visitor's own weekly sales; throws a
 *   RangeError for fewer than MIN_WEEKS weeks
 */

/**
 * Render the widget into `root` and load its data.
 * @param {HTMLElement} root
 * @param {Partial<import("./config.js").ForecastOptions>} [options]
 * @returns {Widget}
 */
export function createForecastWidget(root, options = {}) {
  const urlOpts = options.urlOptions === false ? {} : readUrlOptions(globalThis.location?.search ?? "");
  const opts = { ...DEFAULTS, ...options, ...urlOpts };
  const id = `fc-${Math.random().toString(36).slice(2, 8)}`;
  const minWeeks = Math.max(opts.minWeeks, MIN_WEEKS);
  const reduceMotion = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

  // the product
  const products = el("div", { class: "fc-products", role: "group", "aria-label": "Products" });

  // the answer
  const eyebrow = el("p", { class: "fc-eyebrow", text: "" });
  const headline = el("p", { class: "fc-headline", text: "" });
  const sentence = el("p", { class: "fc-sub", text: "" });
  const answer = el("div", { class: "fc-answer", "aria-live": "polite" }, [eyebrow, headline, sentence]);

  // the stock level
  const choices = el(
    "div",
    { class: "fc-choices", role: "group", "aria-label": "How much stock to keep" },
    STOCK.map(({ level, name }) => {
      const button = el("button", { type: "button", class: "fc-choice", "data-level": level, text: name });
      button.addEventListener("click", () => setLevel(level));
      return button;
    }),
  );

  // the last six months
  const pastLabel = el("span", { class: "fc-step-label", text: "" });
  const chartWrap = el("div", { class: "fc-chartwrap" });
  const legend = el("div", { class: "fc-legend" }, [
    legendItem("bar", "sold"),
    legendItem("order", "ordered"),
    legendItem("over", "ran out"),
  ]);
  const modelName = el("th", { scope: "row", text: "" });
  const cells = [el("td"), el("td"), el("td"), el("td")];
  const tally = el("table", { class: "fc-tally" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("td"),
        el("th", { scope: "col", text: "Weeks it ran out" }),
        el("th", { scope: "col", text: "Units left over" }),
      ]),
    ]),
    el("tbody", {}, [
      el("tr", {}, [el("th", { scope: "row", text: "Ordering what sold the week before" }), cells[0], cells[1]]),
      el("tr", { class: "fc-ours" }, [modelName, cells[2], cells[3]]),
    ]),
  ]);
  const verdict = el("p", { class: "fc-verdict", "aria-live": "polite", text: "" });

  // your own numbers
  const ownText = el("textarea", {
    id: `${id}-own`,
    class: "fc-own",
    rows: "6",
    spellcheck: "false",
    placeholder: "One number per line, oldest first\n120\n135\n98\n…",
  });
  const ownButton = el("button", { type: "button", class: "fc-go", text: "Forecast my numbers" });
  const shopButton = el("button", { type: "button", class: "fc-back", text: "Back to the shop", hidden: "" });
  const ownError = el("p", { class: "fc-error", "aria-live": "assertive", text: "" });
  const drawn = new Array(opts.drawWeeks).fill(opts.drawMax / 2);
  const ownNote = el("p", { class: "fc-caption", text: "" });
  const ownDetails = el("details", { class: "fc-details" }, [
    el("summary", { class: "fc-step-label", text: "Try your own sales" }),
    el("div", { class: "fc-draw" }, [
      el("label", {
        class: "fc-eyebrow",
        for: `${id}-own`,
        text: `Paste weekly sales, at least ${minWeeks} weeks, oldest first`,
      }),
      ownText,
      el("div", { class: "fc-step-row" }, [ownButton, shopButton]),
      ownError,
      el("span", { class: "fc-eyebrow", text: `or draw ${opts.drawWeeks} weeks` }),
      drawStrip({ values: drawn, max: opts.drawMax, onDone: () => useDrawn() }),
      ownNote,
    ]),
  ]);

  const notice = el("p", {
    class: "fc-notice",
    "aria-live": "polite",
    text: "Loading the model and the shop's sales…",
  });
  root.replaceChildren(
    el("div", { class: "fc-step" }, [el("span", { class: "fc-step-label", text: "Pick a product" }), products]),
    el("div", { class: "fc-step fc-order-step" }, [
      answer,
      el("div", { class: "fc-stock" }, [el("span", { class: "fc-step-label", text: "How much stock?" }), choices]),
    ]),
    el("div", { class: "fc-step" }, [pastLabel, chartWrap, legend, tally, verdict]),
    ownDetails,
    notice,
  );

  const state = {
    /** @type {Model | null} */ model: null,
    /** @type {Showcase | null} */ showcase: null,
    /** @type {View | null} */ view: null,
    /** @type {LevelStats | null} */ stats: null,
    level: STOCK.some((s) => s.level === opts.level) ? opts.level : DEFAULTS.level,
    /** @type {string | null} the last showcase product shown */ code: null,
    /** @type {Map<string, View>} */ views: new Map(),
    width: 0,
  };
  let stopReveal = () => {};

  const today = () => mondayOf(opts.today ? parseDate(opts.today) : new Date());
  const width = () => Math.max(280, chartWrap.clientWidth || root.clientWidth || 640);
  const view = () => /** @type {View} */ (state.view);
  const stats = () => /** @type {LevelStats} */ (state.stats);
  const stockName = () => STOCK.find((s) => s.level === state.level)?.name ?? "";

  /** @param {boolean} [reveal] draw the chart in from the left */
  function render(reveal = false) {
    stopReveal();
    const v = view();
    const n = v.weeks.length;
    state.stats = levelStats(v, state.level);
    const j = v.quantiles.indexOf(levelQuantile(state.level));
    const order = orderUnits(v.next[j]);
    const own = !v.source.product;
    for (const button of products.children)
      button.setAttribute("aria-pressed", String(!own && button.getAttribute("data-code") === state.code));
    for (const button of choices.children)
      button.setAttribute("aria-pressed", String(Number(button.getAttribute("data-level")) === state.level));
    shopButton.hidden = !own;
    eyebrow.textContent = `${v.source.name} · next week, ${formatWeek(v.nextWeek)}`;
    headline.textContent = `Order ${formatCount(order)}`;
    sentence.textContent = orderSentence({ order, median: v.next[0], level: state.level });

    const end = addDays(v.weeks[n - 1], 6);
    pastLabel.textContent = `How it would have gone over ${period(v)}`;
    const w = width();
    const chart = orderChart({
      weeks: v.weeks,
      sold: v.sold,
      orders: stats().orders,
      next: { week: v.nextWeek, order },
      width: w,
      label: `${v.source.name}: units sold each week from ${formatDate(v.weeks[0])} to ${formatDate(end)} and the model's order for each week on ${stockName()}; next week's order ${formatCount(order)}.`,
    });
    chartWrap.replaceChildren(chart.node);
    state.width = w;
    if (reveal && !reduceMotion()) stopReveal = animate(opts.revealMs, (p) => chart.show(p * n));

    modelName.textContent = `Ordering what the model says (${stockName()})`;
    [stats().habit, stats().model]
      .flatMap((t) => [String(t.stockouts), formatCount(t.leftover)])
      .forEach((text, i) => (cells[i].textContent = text));
    verdict.textContent = tradeOff(stats().model, stats().habit);
  }

  /** @param {Source} source */
  function show(source) {
    const key = source.product?.code;
    let v = key ? state.views.get(key) : undefined;
    if (!v) {
      v = computeView(/** @type {Model} */ (state.model), source);
      if (key) state.views.set(key, v);
    }
    state.view = v;
    render(true);
  }

  /** @param {string} code */
  function setProduct(code) {
    const showcase = /** @type {Showcase} */ (state.showcase);
    const product = showcase.products.find((p) => p.code === code) ?? showcase.products[0];
    state.code = product.code;
    show({ name: product.name, units: product.units, firstWeek: parseDate(showcase.first_week), product });
  }

  /** @param {number} level */
  function setLevel(level) {
    if (!STOCK.some((s) => s.level === level)) return;
    state.level = level;
    if (state.view) render();
  }

  /** @param {number[]} units */
  function useNumbers(units) {
    const firstWeek = addWeeks(today(), -(units.length - 1)); // the last number is this week
    show({ name: "Your numbers", units, firstWeek, product: null });
    answer.scrollIntoView?.({ block: "start", behavior: reduceMotion() ? "auto" : "smooth" });
  }

  function useText() {
    const parsed = parseWeekly(ownText.value, { minWeeks, maxWeeks: opts.maxWeeks });
    ownError.textContent = parsed.error ?? "";
    if (parsed.values) useNumbers(parsed.values);
  }

  function useDrawn() {
    ownText.value = drawn.map((v) => Math.round(v)).join("\n");
    useText();
  }

  async function load() {
    const [showcase, model] = await Promise.all(
      [opts.showcaseUrl, opts.modelUrl].map((url) =>
        fetch(new URL(url, import.meta.url)).then((r) => {
          if (!r.ok) throw new Error(`${url}: ${r.status}`);
          return r.json();
        }),
      ),
    );
    Object.assign(state, { showcase, model });
    products.replaceChildren(
      ...showcase.products.map((/** @type {Product} */ p) => {
        const button = el("button", { type: "button", class: "fc-product", "data-code": p.code, text: p.name });
        button.addEventListener("click", () => setProduct(p.code));
        return button;
      }),
    );
    notice.textContent = `Real sales of a UK gift shop to ${formatDate(addDays(parseDate(model.data_end), 6))}. Everything is computed on your device.`;
    ownNote.textContent = `Your last number is taken as this week, so next week starts on ${formatDate(addWeeks(today(), 1))}. Nothing you paste leaves this page.`;
    setProduct(opts.product ?? showcase.products[0].code);
  }

  ownButton.addEventListener("click", useText);
  shopButton.addEventListener("click", () => setProduct(state.code ?? ""));
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (state.view && Math.abs(width() - state.width) > 8) render();
    }).observe(root);
  }
  load().catch((err) => {
    console.error("[forecast-widget]", err);
    notice.textContent = "The model could not be loaded. Check your connection and try again.";
  });

  return {
    element: root,
    get state() {
      return state;
    },
    setProduct,
    setLevel,
    useNumbers,
  };
}
