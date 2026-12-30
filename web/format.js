/* Text for the page: dates, counts, the order sentence and the trade-off in plain words. */

import { addDays } from "./series.js";

/** @typedef {import("./orders.js").Tally} Tally */

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "Dec". @param {Date} date */
export const formatMonth = (date) => MONTHS[date.getUTCMonth()];

/** "5 Dec". @param {Date} date @returns {string} */
function formatDay(date) {
  return `${date.getUTCDate()} ${formatMonth(date)}`;
}

/** "5 Dec 2011". @param {Date} date @returns {string} */
export function formatDate(date) {
  return `${formatDay(date)} ${date.getUTCFullYear()}`;
}

/** The Monday-start week: "5–11 Dec 2011", "28 Nov – 4 Dec 2011". @param {Date} monday */
export function formatWeek(monday) {
  const sunday = addDays(monday, 6);
  if (monday.getUTCMonth() === sunday.getUTCMonth()) return `${monday.getUTCDate()}–${formatDate(sunday)}`;
  const first = monday.getUTCFullYear() === sunday.getUTCFullYear() ? formatDay(monday) : formatDate(monday);
  return `${first} – ${formatDate(sunday)}`;
}

/** "1,234", or a dash for no value. @param {number} v @returns {string} */
export function formatCount(v) {
  return Number.isFinite(v) ? Math.round(v).toLocaleString("en-GB") : "—";
}

/** "1 week" / "3 weeks". @param {number} n */
export const weeksText = (n) => `${n} ${n === 1 ? "week" : "weeks"}`;

/**
 * Round axis ticks from 0 to at least `max`, about four steps of 1, 2, 2.5 or 5 × 10^n.
 * @param {number} max
 * @returns {number[]}
 */
export function niceTicks(max) {
  if (!(max > 0)) return [0];
  const raw = max / 4;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = /** @type {number} */ ([1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw));
  const ticks = [];
  for (let v = 0; v - step < max; v += step) ticks.push(v);
  return ticks;
}

/**
 * What next week's order is made of: the units the model expects to sell (its median) and, above
 * "Lean", a buffer that covers all but one week in `level`; a buffer under one unit is said so.
 * @param {{ order: number, median: number, level: number }} next order in whole units
 * @returns {string}
 */
export function orderSentence({ order, median, level }) {
  const expected = Math.round(median);
  const buffer = order - expected;
  if (level <= 2) return "That is what the model expects to sell. With no buffer, it runs out about every other week.";
  if (buffer <= 0) return "That is what the model expects to sell. At this volume the buffer rounds to nothing.";
  return `The model expects about ${formatCount(expected)} to sell. The other ${formatCount(buffer)} are a buffer: enough stock about ${level - 1} weeks in ${level}.`;
}

/**
 * How the model's orders compare with ordering last week's sales, as a trade-off: which rule
 * ran out less and which left less over, never a win when it is not one.
 * @param {Tally} model
 * @param {Tally} habit
 * @returns {string}
 */
export function tradeOff(model, habit) {
  const diff = model.stockouts - habit.stockouts;
  const out = Math.abs(diff) <= 2 ? 0 : Math.sign(diff); // two weeks in 26 either way: about as often
  const left = Math.sign(model.leftover - habit.leftover);
  const outText =
    diff === 0
      ? `Ran out as often (${weeksText(model.stockouts)})`
      : out === 0
        ? `Ran out about as often (${weeksText(model.stockouts)} against ${habit.stockouts})`
        : model.stockouts === 0
          ? `Never ran out, against ${weeksText(habit.stockouts)}`
          : `Ran out in ${weeksText(model.stockouts)} instead of ${habit.stockouts}`;
  const leftText =
    left === 0
      ? "with as many units left over"
      : `with ${formatCount(Math.abs(model.leftover - habit.leftover))} ${left < 0 ? "fewer" : "more"} units left over`;
  const sentence = `${outText}, ${leftText}`;
  if (out < 0 && left > 0) return `${sentence}: running out less takes more stock.`;
  if (out > 0 && left < 0) return `${sentence}: less stock, more weeks out.`;
  if (out >= 0 && left > 0) return `${sentence}: here ordering last week's sales did better.`;
  return `${sentence}.`;
}
