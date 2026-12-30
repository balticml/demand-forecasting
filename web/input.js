/*
 * The visitor's own weekly sales, pasted as a column from a spreadsheet or typed as a list:
 * parsed and checked, with errors in plain words.
 */

import { weeksText } from "./format.js";

/** @typedef {{ values: number[], error: null } | { values: null, error: string }} Parsed */

/**
 * One number as people write it: "1234", "1,234", "1 234", "1.234,5", "12,5", "12.5".
 * @param {string} token
 * @returns {number} NaN when it is not a number
 */
export function parseNumber(token) {
  let s = token.trim().replace(/[\s'’_  ]/g, "");
  if (/^-?\d{1,3}(,\d{3})+(\.\d+)?$/.test(s)) s = s.replace(/,/g, "");
  else if (/^-?\d{1,3}(\.\d{3})+,\d+$/.test(s) || /^-?\d{1,3}(\.\d{3}){2,}$/.test(s))
    s = s.replace(/\./g, "").replace(",", ".");
  else if (/^-?\d+,\d+$/.test(s)) s = s.replace(",", ".");
  return /^-?(\d+\.?\d*|\.\d+)$/.test(s) ? Number(s) : NaN;
}

/**
 * One line of numbers: split on semicolons if it has any, else on commas followed by a space,
 * else on spaces (so "1,234 1,456" keeps its thousands), else on commas.
 * @param {string} line
 * @returns {string[]}
 */
function splitLine(line) {
  const sep = line.includes(";") ? ";" : /,\s/.test(line) ? "," : /\s/.test(line) ? /\s+/ : ",";
  return line
    .split(sep)
    .map((t) => t.trim())
    .filter(Boolean);
}

/**
 * Weekly sales, oldest first: one number per line (a pasted column), or one line of numbers
 * separated by semicolons, spaces or commas.
 * @param {string} text
 * @param {{ minWeeks: number, maxWeeks: number }} limits
 * @returns {Parsed}
 */
export function parseWeekly(text, { minWeeks, maxWeeks }) {
  const lines = text
    .split(/\r?\n|\t/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return { values: null, error: `Paste at least ${minWeeks} weeks of sales, one number per line.` };
  const tokens = lines.length === 1 ? splitLine(lines[0]) : lines;
  const header = tokens.length > 1 && Number.isNaN(parseNumber(tokens[0])) && /^[^\d]*$/.test(tokens[0]) ? 1 : 0;
  const values = [];
  for (const [i, token] of tokens.entries()) {
    if (i < header) continue; // a column title such as "Units"
    const v = parseNumber(token);
    const where = lines.length === 1 ? `Number ${i + 1}` : `Line ${i + 1}`;
    if (Number.isNaN(v)) return { values: null, error: `${where} is not a number: “${token.slice(0, 24)}”.` };
    if (v < 0) return { values: null, error: `${where} is below zero; sales cannot be negative.` };
    values.push(v);
  }
  if (values.length < minWeeks)
    return { values: null, error: `That is ${weeksText(values.length)}; the model needs at least ${minWeeks}.` };
  if (values.length > maxWeeks)
    return { values: null, error: `That is ${values.length} weeks; paste at most ${maxWeeks}, the most recent last.` };
  if (values.every((v) => v === 0)) return { values: null, error: "Every week is zero; there is nothing to forecast." };
  return { values, error: null };
}
