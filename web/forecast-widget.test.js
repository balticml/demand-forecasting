import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { readUrlOptions } from "./config.js";
import { computeView, levelStats, MIN_WEEKS } from "./forecast-widget.js";
import { formatWeek, orderSentence, tradeOff } from "./format.js";
import { parseNumber, parseWeekly } from "./input.js";
import {
  evalTree,
  FEATURE_NAMES,
  featuresFor,
  forecastWeek,
  PRE_CHRISTMAS,
  preChristmas,
  predictScaled,
  quantileKey,
  SCALE_WEEKS,
  scaleOf,
} from "./model.js";
import { levelQuantile, orderUnits, simulate, STOCK } from "./orders.js";
import { addWeeks, isoDate, isoWeek, mondayOf, parseDate } from "./series.js";

// committed with the shipped model, so the parity tests always run on the real export
const readJson = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const MODEL = readJson("../artifacts/retail/model.json");
const SHOWCASE = readJson("../artifacts/retail/showcase.json");
// cases: random product-weeks; backtest: the run's forecasts and the evaluator's order simulation
const { cases: CASES, backtest: BACKTEST } = readJson("../artifacts/retail/fixtures.json");
const LIMITS = { minWeeks: 20, maxWeeks: 260 };

const productSource = (p) => ({ name: p.name, units: p.units, firstWeek: parseDate(SHOWCASE.first_week), product: p });
const VIEWS = SHOWCASE.products.map((p) => computeView(MODEL, productSource(p)));

test("feature names and settings match the exported model", () => {
  assert.deepEqual(FEATURE_NAMES, MODEL.features);
  assert.deepEqual(PRE_CHRISTMAS, MODEL.pre_christmas);
  assert.equal(SCALE_WEEKS, MODEL.scale_weeks);
});

test("weeks follow Python: Monday start, ISO week numbers, the pre-Christmas range", () => {
  assert.equal(isoWeek(parseDate("2011-12-05")), 49);
  assert.equal(isoWeek(parseDate("2010-01-04")), 1);
  assert.equal(isoWeek(parseDate("2009-12-28")), 53);
  assert.equal(isoWeek(parseDate("2026-12-28")), 53);
  assert.equal(isoDate(mondayOf(parseDate("2026-11-08"))), "2026-11-02");
  assert.ok(preChristmas(parseDate("2011-09-05")));
  assert.ok(preChristmas(parseDate("2011-12-12")));
  assert.ok(!preChristmas(parseDate("2011-12-19")));
  assert.ok(!preChristmas(parseDate("2011-08-29")));
});

test("features reproduce features.py on every fixture", () => {
  for (const c of CASES) {
    assert.equal(scaleOf(c.y), c.scale);
    const x = featuresFor(c.y, parseDate(c.week));
    x.forEach((v, i) => {
      const want = c.features[i];
      if (want === null) assert.ok(Number.isNaN(v), `${c.week} ${FEATURE_NAMES[i]}: ${v} vs missing`);
      else assert.equal(Math.fround(v), want, `${c.week} ${FEATURE_NAMES[i]}`);
    });
  }
});

test("the tree walk reproduces every booster's output on every fixture", () => {
  for (const c of CASES) {
    const p = predictScaled(MODEL, featuresFor(c.y, parseDate(c.week)));
    MODEL.quantiles.forEach((q, j) => {
      const want = c[quantileKey(q)];
      assert.ok(Math.abs(p[j] - want) <= 1e-6 * Math.max(1, Math.abs(want)), `${c.week} ${q}: ${p[j]} vs ${want}`);
    });
  }
});

test("the tree walk follows yes, no and missing", () => {
  const tree = { split: [0, -1, -1], thr: [0.5, 0, 0], yes: [1, -1, -1], no: [2, -1, -1], missing: [2, -1, -1] };
  tree.leaf = [0, -1, 1];
  assert.equal(evalTree(tree, [0.2]), -1);
  assert.equal(evalTree(tree, [0.5]), 1);
  assert.equal(evalTree(tree, [NaN]), 1);
  assert.equal(evalTree(tree, [null]), 1);
});

test("the backtest forecasts reproduce the run's, product by product and week by week", () => {
  for (const view of VIEWS) {
    const { code } = view.source.product;
    const want = BACKTEST.products[code].forecasts;
    assert.deepEqual(view.weeks.map(isoDate), BACKTEST.weeks, code);
    view.forecasts.forEach((q, i) =>
      MODEL.quantiles.forEach((level, j) => {
        const w = want[quantileKey(level)][i];
        assert.ok(Math.abs(q[j] - w) <= 1e-6 * Math.max(1, w), `${code} week ${i} q${level}: ${q[j]} vs ${w}`);
      }),
    );
  }
});

test("the order simulation reproduces evaluate.py for every product and level", () => {
  for (const view of VIEWS) {
    const { code } = view.source.product;
    const { levels, last_week: habit } = BACKTEST.products[code].orders;
    assert.deepEqual(Object.keys(levels).map(levelQuantile), MODEL.quantiles);
    for (const [level, want] of Object.entries(levels)) {
      const s = levelStats(view, Number(level));
      assert.deepEqual(s.model, { stockouts: want.stockout_weeks, leftover: want.leftover }, `${code} 1 in ${level}`);
      assert.deepEqual(s.habit, { stockouts: habit.stockout_weeks, leftover: habit.leftover }, code);
    }
  }
});

test("next week is the week after the data, forecast from every week", () => {
  for (const view of VIEWS) {
    assert.equal(isoDate(view.nextWeek), "2011-12-05");
    assert.equal(view.next.length, 4);
    assert.ok(view.next.every((v, i) => Number.isFinite(v) && v >= 0 && (i === 0 || v >= view.next[i - 1])));
    assert.deepEqual(view.next, forecastWeek(MODEL, view.source.product.units, parseDate("2011-12-05")));
  }
});

test("levels map to quantiles and orders round up to whole units", () => {
  assert.deepEqual([2, 4, 10, 20].map(levelQuantile), [0.5, 0.75, 0.9, 0.95]);
  assert.equal(orderUnits(12.3), 13);
  assert.equal(orderUnits(12), 12);
  assert.equal(orderUnits(12 + 1e-12), 12);
  assert.equal(orderUnits(-3), 0);
});

test("the tally counts weeks out of stock and units left over", () => {
  assert.deepEqual(simulate([10, 5, 8, 0], [8, 7, 8, 2]), { stockouts: 1, leftover: 4 });
});

test("the trade-off is told as a trade-off, both ways", () => {
  const holder = VIEWS[0]; // White Hanging Heart T-Light Holder
  const at10 = levelStats(holder, 10);
  assert.ok(at10.model.stockouts < at10.habit.stockouts && at10.model.leftover > at10.habit.leftover);
  assert.equal(
    tradeOff(at10.model, at10.habit),
    "Ran out in 3 weeks instead of 14, with 11,561 more units left over: running out less takes more stock.",
  );
  const popcorn = VIEWS.find((v) => v.source.product.code === "22197");
  const at2 = levelStats(popcorn, 2);
  assert.match(tradeOff(at2.model, at2.habit), /^Ran out in 20 weeks instead of 15, with 5,678 fewer units/);
  const t = (stockouts, leftover) => ({ stockouts, leftover });
  assert.equal(
    tradeOff(t(13, 100), t(14, 200)),
    "Ran out about as often (13 weeks against 14), with 100 fewer units left over.",
  );
  assert.equal(tradeOff(t(0, 900), t(15, 200)).split(",")[0], "Never ran out");
  assert.match(tradeOff(t(14, 300), t(14, 200)), /^Ran out as often \(14 weeks\), with 100 more units left over: here/);
});

test("the order sentence names the buffer, and says so when there is none", () => {
  assert.equal(
    orderSentence({ order: 1309, median: 931.1, level: 4 }),
    "The model expects about 931 to sell. The other 378 are a buffer: enough stock about 3 weeks in 4.",
  );
  assert.match(
    orderSentence({ order: 1888, median: 931.1, level: 10 }),
    /957 are a buffer: enough stock about 9 weeks in 10\.$/,
  );
  assert.match(
    orderSentence({ order: 932, median: 931.1, level: 2 }),
    /^That is what the model expects to sell\. With no buffer/,
  );
  assert.equal(
    orderSentence({ order: 3, median: 3, level: 4 }),
    "That is what the model expects to sell. At this volume the buffer rounds to nothing.",
  );
  assert.match(orderSentence({ order: 3, median: 2.6, level: 10 }), /the buffer rounds to nothing\.$/);
  assert.match(orderSentence({ order: 3, median: 3, level: 2 }), /it runs out about every other week\.$/);
  assert.equal(formatWeek(parseDate("2011-12-05")), "5–11 Dec 2011");
  assert.equal(formatWeek(parseDate("2011-11-28")), "28 Nov – 4 Dec 2011");
  assert.equal(formatWeek(parseDate("2012-12-31")), "31 Dec 2012 – 6 Jan 2013");
});

test("the page's stock choices are quantiles of the model", () => {
  assert.deepEqual(
    STOCK.map((s) => s.level),
    [2, 4, 10],
  );
  assert.ok(STOCK.every((s) => MODEL.quantiles.includes(levelQuantile(s.level))));
});

test("a visitor's series: a shorter replay", () => {
  const units = Array.from({ length: 20 }, (_, i) => 100 + 10 * (i % 4));
  const view = computeView(MODEL, { name: "Your numbers", units, firstWeek: parseDate("2026-06-22"), product: null });
  assert.equal(view.weeks.length, 12);
  assert.equal(isoDate(view.nextWeek), isoDate(addWeeks(parseDate("2026-06-22"), 20)));
  assert.equal(levelStats(view, 10).orders.length, 12);
});

test("a series too short for the model is refused in plain words", () => {
  const source = (n) => ({
    name: "Your numbers",
    units: Array(n).fill(5),
    firstWeek: parseDate("2026-06-22"),
    product: null,
  });
  assert.equal(MIN_WEEKS, 9);
  assert.equal(computeView(MODEL, source(MIN_WEEKS)).weeks.length, 1);
  assert.throws(() => computeView(MODEL, source(MIN_WEEKS - 1)), {
    name: "RangeError",
    message: "The model needs at least 9 weeks of sales, got 8.",
  });
  assert.throws(() => computeView(MODEL, source(0)), RangeError);
});

test("numbers as people write them", () => {
  assert.equal(parseNumber("1234"), 1234);
  assert.equal(parseNumber("1,234"), 1234);
  assert.equal(parseNumber("1 234"), 1234);
  assert.equal(parseNumber("1.234,5"), 1234.5);
  assert.equal(parseNumber("1.234.567"), 1234567);
  assert.equal(parseNumber("12,5"), 12.5);
  assert.equal(parseNumber("12.5"), 12.5);
  assert.equal(parseNumber("-4"), -4);
  assert.ok(Number.isNaN(parseNumber("12 kg")));
  assert.ok(Number.isNaN(parseNumber("")));
});

test("weekly sales are parsed from a column or a line, with errors in plain words", () => {
  const column = Array.from({ length: 20 }, (_, i) => String(100 + i)).join("\n");
  assert.equal(parseWeekly(column, LIMITS).values?.length, 20);
  assert.equal(parseWeekly(`Units\r\n${column}\r\n`, LIMITS).values?.length, 20);
  assert.deepEqual(parseWeekly(Array(20).fill("1,200").join("\n"), LIMITS).values?.[0], 1200);
  assert.equal(parseWeekly(Array(20).fill("7").join(", "), LIMITS).values?.length, 20);
  assert.equal(parseWeekly(Array(20).fill("7").join(";"), LIMITS).values?.length, 20);
  assert.equal(parseWeekly(Array(20).fill("7").join(" "), LIMITS).values?.length, 20);
  assert.equal(parseWeekly("", LIMITS).error, "Paste at least 20 weeks of sales, one number per line.");
  assert.equal(parseWeekly("5\n6\n7", LIMITS).error, "That is 3 weeks; the model needs at least 20.");
  assert.equal(parseWeekly(`${column}\nabc`, LIMITS).error, "Line 21 is not a number: “abc”.");
  assert.equal(parseWeekly(`${column}\n-3`, LIMITS).error, "Line 21 is below zero; sales cannot be negative.");
  assert.equal(
    parseWeekly(Array(20).fill("0").join("\n"), LIMITS).error,
    "Every week is zero; there is nothing to forecast.",
  );
  assert.match(
    parseWeekly(Array(261).fill("1").join("\n"), LIMITS).error ?? "",
    /^That is 261 weeks; paste at most 260/,
  );
});

test("URL switches", () => {
  assert.deepEqual(readUrlOptions("?local=/artifacts/retail&product=22197&level=10"), {
    showcaseUrl: "/artifacts/retail/showcase.json",
    modelUrl: "/artifacts/retail/model.json",
    product: "22197",
    level: 10,
  });
  assert.deepEqual(readUrlOptions("?local=https://example.com/&level=3&product=<x>"), {});
  assert.deepEqual(readUrlOptions("?level=20"), {});
});
