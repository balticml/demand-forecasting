/* The widget's options and the switches in the page URL. */

import { STOCK } from "./orders.js";

/** @typedef {typeof DEFAULTS} ForecastOptions */

export const DEFAULTS = {
  showcaseUrl: "./showcase.json", // relative to forecast-widget.js
  modelUrl: "./model.json",
  /** @type {string | null} a showcase product code; null: the first */
  product: null,
  level: 4, // the first view: Balanced, run out one week in 4
  revealMs: 1200, // the chart draws in when a product is picked
  drawWeeks: 52, // weeks the visitor can draw
  drawMax: 1000, // units per week at the top of the drawing strip
  minWeeks: 20, // the shortest series the visitor can paste
  maxWeeks: 260,
  /** @type {string | null} ISO date taken as today for the visitor's own numbers; null: the clock */
  today: null,
  urlOptions: true,
};

/**
 * Switches read from the page URL: ?local=/artifacts/retail/ loads the data from this server,
 * ?product=22197 and ?level=10 open on a product and a level.
 * @param {string} search location.search
 * @returns {Partial<ForecastOptions>}
 */
export function readUrlOptions(search) {
  const params = new URLSearchParams(search);
  /** @type {Partial<ForecastOptions>} */
  const out = {};
  const local = params.get("local");
  if (local?.startsWith("/")) {
    const dir = local.endsWith("/") ? local : `${local}/`;
    out.showcaseUrl = `${dir}showcase.json`;
    out.modelUrl = `${dir}model.json`;
  }
  const product = params.get("product");
  if (product && /^[0-9A-Za-z]{1,12}$/.test(product)) out.product = product;
  const level = Number(params.get("level"));
  if (STOCK.some((s) => s.level === level)) out.level = level;
  return out;
}
