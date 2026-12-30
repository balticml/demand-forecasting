/*
 * Weeks and weekly series, with the conventions of the Python side: UTC days, Monday-start
 * weeks, ISO week numbers, sample standard deviation.
 */

/** @typedef {number[]} Series units per week, oldest first */

const DAY = 86400000;

/**
 * @param {string} iso a date such as "2011-11-28"
 * @returns {Date} midnight UTC of that day
 */
export function parseDate(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d));
}

/** @param {Date} date @returns {string} */
export function isoDate(date) {
  return date.toISOString().slice(0, 10);
}

/** @param {Date} date @param {number} n @returns {Date} */
export function addDays(date, n) {
  return new Date(date.getTime() + n * DAY);
}

/** @param {Date} date @param {number} n @returns {Date} */
export const addWeeks = (date, n) => addDays(date, 7 * n);

/** Whole days from `a` to `b`. @param {Date} a @param {Date} b @returns {number} */
function daysBetween(a, b) {
  return Math.round((b.getTime() - a.getTime()) / DAY);
}

/** Monday = 0 … Sunday = 6, as Python's date.weekday(). @param {Date} date @returns {number} */
function weekday(date) {
  return (date.getUTCDay() + 6) % 7;
}

/** The Monday on or before `date`, at midnight UTC. @param {Date} date @returns {Date} */
export function mondayOf(date) {
  const day = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  return addDays(day, -weekday(day));
}

/** ISO week number, as Python's date.isocalendar().week. @param {Date} date @returns {number} */
export function isoWeek(date) {
  const thursday = addDays(date, 3 - weekday(date));
  const jan4 = new Date(Date.UTC(thursday.getUTCFullYear(), 0, 4));
  return 1 + Math.round((daysBetween(jan4, thursday) - 3 + weekday(jan4)) / 7);
}

/** Mean; NaN for no values. @param {number[]} xs @returns {number} */
export function mean(xs) {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
}

/** Sample standard deviation; NaN for fewer than two values. @param {number[]} xs @returns {number} */
export function std(xs) {
  if (xs.length < 2) return NaN;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}
