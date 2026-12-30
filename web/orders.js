/*
 * From forecasts to orders (evaluate.py, metrics.py): "run out one week in N" orders the
 * forecast's 1 − 1/N quantile, rounded up to whole units; each week stands alone, no lead time
 * and nothing carried over. The habit it is compared with orders what sold the week before.
 */

/** The stock choices of the page: "run out one week in `level`", each a quantile of the model. */
export const STOCK = [
  { level: 2, name: "Lean" },
  { level: 4, name: "Balanced" },
  { level: 10, name: "Safe" },
];

/** The quantile that runs out one week in `n`: 10 → 0.9. @param {number} n */
export const levelQuantile = (n) => Math.round((1 - 1 / n) * 1e4) / 1e4;

/** Whole units to order from a forecast quantile: rounded up, never negative. @param {number} q */
export const orderUnits = (q) => Math.max(0, Math.ceil(q - 1e-9));

/**
 * @typedef {object} Tally
 * @property {number} stockouts weeks in which more sold than was ordered
 * @property {number} leftover units ordered and not sold
 */

/**
 * The order simulation: each week on its own.
 * @param {number[]} sold units sold each week
 * @param {number[]} ordered units ordered for the same weeks
 * @returns {Tally}
 */
export function simulate(sold, ordered) {
  let stockouts = 0;
  let leftover = 0;
  sold.forEach((y, i) => {
    if (y > ordered[i]) stockouts += 1;
    leftover += Math.max(0, ordered[i] - y);
  });
  return { stockouts, leftover };
}

/**
 * One-week-ahead forecasts for the weeks `from` to the end of `y`, each from the weeks before.
 * @template T
 * @param {number[]} y
 * @param {number} from index of the first forecast week
 * @param {(history: number[], t: number) => T} forecast
 * @returns {T[]}
 */
export function rolling(y, from, forecast) {
  const out = [];
  for (let t = from; t < y.length; t++) out.push(forecast(y.slice(0, t), t));
  return out;
}
