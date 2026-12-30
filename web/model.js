/*
 * The gradient-boosting forecast: the feature vector of features.py, a walk over the trees that
 * export.py writes to model.json, and the calibration and tidying of train.py and runs.py.
 * Parity-tested against Python and XGBoost (artifacts/retail/fixtures.json).
 */

import { isoWeek, mean, std } from "./series.js";

/** @typedef {import("./series.js").Series} Series */

/**
 * One tree as parallel node arrays; node i is a leaf when `split[i]` is -1.
 * @typedef {object} Tree
 * @property {number[]} split feature index
 * @property {number[]} thr go to `yes` when the feature is below the threshold, else to `no`
 * @property {number[]} yes
 * @property {number[]} no
 * @property {number[]} missing where a missing feature goes
 * @property {number[]} leaf
 */

/**
 * model.json as export.py writes it (the fields the widget reads).
 * @typedef {object} Model
 * @property {string[]} features FEATURE_NAMES at export time
 * @property {number[]} quantiles 0.5, 0.75, 0.9, 0.95
 * @property {Record<string, number>} base_score by quantile, "0.5" …
 * @property {Record<string, Tree[]>} trees by quantile
 * @property {Record<string, number> | null} calibration factor on each upper quantile's distance above the median, "q75" …
 * @property {number} scale_weeks
 * @property {[[number, number], [number, number]]} pre_christmas (month, day) range of the target Monday
 * @property {string} data_end the last week of the data
 */

/** @typedef {number[]} Quantiles one value per model quantile, in model.quantiles order */

export const SCALE_WEEKS = 8;
const YEAR = 52;
/** (month, day) range of the target Monday; a test checks it against model.json. */
export const PRE_CHRISTMAS = [
  [9, 1],
  [12, 14],
];
/** In the order of features.py's FEATURE_NAMES; a test checks it against model.json. */
export const FEATURE_NAMES = (
  "week_of_year pre_christmas log_scale lag_1 lag_2 lag_3 lag_4 year_ago year_ago_3 yoy_4 " +
  "mean_4 mean_13 mean_26 max_4 max_13 min_4 std_8 zeros_8 trend_4"
).split(" ");

/** "q75" for 0.75. @param {number} q */
export const quantileKey = (q) => `q${String(Math.round(q * 100)).padStart(2, "0")}`;

/**
 * Mean of the last SCALE_WEEKS weeks, at least 1 unit; NaN with fewer weeks than that.
 * @param {Series} y
 * @returns {number}
 */
export function scaleOf(y) {
  if (y.length < SCALE_WEEKS) return NaN;
  return Math.max(mean(y.slice(-SCALE_WEEKS)), 1);
}

/** Whether the target Monday falls in PRE_CHRISTMAS. @param {Date} week */
export function preChristmas(week) {
  const [[m0, d0], [m1, d1]] = PRE_CHRISTMAS;
  const year = week.getUTCFullYear();
  const t = week.getTime();
  return Date.UTC(year, m0 - 1, d0) <= t && t <= Date.UTC(year, m1 - 1, d1);
}

/** @param {number} a @param {number} b */
const ratio = (a, b) => (b !== 0 && !Number.isNaN(a) && !Number.isNaN(b) ? a / b : NaN);

/**
 * Feature vector (FEATURE_NAMES order) for the week `week`, from `y`, the weeks before it.
 * @param {Series} y
 * @param {Date} week the target Monday
 * @param {number} [scale] scaleOf(y), when the caller has it already
 * @returns {number[]}
 */
export function featuresFor(y, week, scale) {
  const s = scale === undefined ? scaleOf(y) : scale;
  if (Number.isNaN(s)) return FEATURE_NAMES.map(() => NaN);
  const t = y.length; // index of the target week
  /** @param {number} i */
  const scaled = (i) => (i >= 0 && i < t ? y[i] / s : NaN);
  /** The `n` weeks before index `end` (fewer at the start), scaled. @param {number} n @param {number} [end] */
  const last = (n, end = t) => (end > 0 ? y.slice(Math.max(0, end - n), end).map((v) => v / s) : []);
  const yearAgo = t - YEAR + 1 >= 0 ? last(3, t - YEAR + 2) : [];
  const last4 = mean(last(4));
  return [
    isoWeek(week),
    preChristmas(week) ? 1 : 0,
    Math.log(s),
    scaled(t - 1),
    scaled(t - 2),
    scaled(t - 3),
    scaled(t - 4),
    scaled(t - YEAR),
    mean(yearAgo),
    ratio(last4, t - YEAR >= 4 ? mean(last(4, t - YEAR)) : NaN),
    last4,
    mean(last(13)),
    mean(last(26)),
    Math.max(...last(4)),
    Math.max(...last(13)),
    Math.min(...last(4)),
    std(last(8)),
    mean(last(8).map((v) => (v === 0 ? 1 : 0))),
    ratio(last4, t >= 8 ? mean(last(4, t - 4)) : NaN),
  ];
}

/**
 * The leaf value `x` reaches; a missing feature (null or NaN) takes the tree's default branch.
 * @param {Tree} tree
 * @param {(number | null)[]} x
 * @returns {number}
 */
export function evalTree(tree, x) {
  let i = 0;
  for (;;) {
    const f = tree.split[i];
    if (f < 0) return tree.leaf[i];
    const v = x[f];
    if (v == null || Number.isNaN(v)) i = tree.missing[i];
    else i = Math.fround(v) < tree.thr[i] ? tree.yes[i] : tree.no[i]; // xgboost compares in float32
  }
}

/**
 * Each booster's raw output, in scaled units, model.quantiles order. Summed in float32 as
 * XGBoost does, so the output matches booster.predict, not only the float64 reference walk.
 * @param {Model} model
 * @param {(number | null)[]} x
 * @returns {Quantiles}
 */
export function predictScaled(model, x) {
  return model.quantiles.map((q) => {
    let sum = Math.fround(model.base_score[String(q)]);
    for (const tree of model.trees[String(q)]) sum = Math.fround(sum + evalTree(tree, x));
    return sum;
  });
}

/**
 * Sorted raw outputs with each upper quantile moved to median + k × (quantile − median), in
 * float32 like numpy on the float32 predictions (train.py `calibrate`).
 * @param {Model} model
 * @param {Quantiles} raw
 * @returns {Quantiles}
 */
function calibrate(model, raw) {
  const p = [...raw].sort((a, b) => a - b);
  if (!model.calibration) return p;
  return p.map((v, j) => {
    if (j === 0) return v;
    const k = Math.fround(model.calibration[quantileKey(model.quantiles[j])]);
    return Math.fround(p[0] + Math.fround(k * Math.fround(v - p[0])));
  });
}

/** Never negative and never crossing (runs.py `tidy`). @param {number[]} q @returns {number[]} */
const tidy = (q) => q.map((v) => Math.max(0, v)).sort((a, b) => a - b);

/**
 * Next week's quantiles in units, or null with fewer than SCALE_WEEKS weeks of history.
 * @param {Model} model
 * @param {Series} y the weeks before `week`
 * @param {Date} week the target Monday
 * @returns {Quantiles | null}
 */
export function forecastWeek(model, y, week) {
  const s = scaleOf(y);
  if (Number.isNaN(s)) return null;
  return tidy(calibrate(model, predictScaled(model, featuresFor(y, week, s))).map((v) => v * s));
}
