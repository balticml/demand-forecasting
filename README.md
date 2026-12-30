# demand-forecasting

A [Baltic ML](https://balticml.eu/demos/demand-forecasting/) demo: how much should a small
online shop order for next week? A small gradient-boosting model forecasts next week's units for
every product it stocks, as a range (50, 75, 90 and 95% quantiles), and the order follows from
how often the shop is willing to run out. Benchmarked against "same as last week", exponential
smoothing and a zero-shot foundation model (Chronos-Bolt), all free and local.

- Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
  (CC BY 4.0), a UK online gift shop: every transaction from December 2009 to December 2011,
  summed per product and Monday-start week.
- Model: XGBoost, four quantile regressors, one model for every product: 19 features from the
  product's own weeks and the calendar (`features.py`), every count divided by the product's
  last eight weeks, so one model serves slow sellers and best sellers alike.
- Baselines: same as last week; simple exponential smoothing; Chronos-Bolt small and base
  (Amazon, Apache-2.0) zero-shot on the GPU.
- Runtime: the trees are exported to JSON as plain arrays, so a page can walk them without any
  library.

## The problem

A shop orders every week. Order last week's sales and it runs out whenever demand rises; order
more and the leftover ties up cash and shelf space. The useful forecast is a range, not a
number: "run out one week in ten" means ordering the 90% quantile. This shop is a hard case:
many of its customers are wholesalers, and one bulk order can be several normal weeks' worth.

## Results

<!-- RESULTS:BEGIN -->
Data: 1,067,371 transaction rows, 1,036,876 of them sales of a product, 4,707 products, 104 full weeks (2009-12-07 to 2011-11-28); 400 products sold in at least 90% of the weeks before the backtest and are modelled.

**Next week's forecast, rolling one week at a time** (400 products × the weeks of 2011-06-06 to 2011-11-28, 10,400 product-weeks)

| method | WAPE % | vs last week | weeks at or below q50 / q75 / q90 / q95 % | pinball q50 / q75 / q90 / q95 | seconds |
|---|---|---|---|---|---|
| same as last week | 74.3 | +0.0 | 52.8 / 77.4 / 90.5 / 94.8 | 0.743 / 0.667 / 0.472 / 0.339 | 1 |
| exponential smoothing | 60.5 | -13.8 | 61.8 / 74.0 / 89.6 / 94.2 | 0.605 / 0.595 / 0.449 / 0.328 | 1 |
| xgboost quantile | 55.6 | -18.7 | 49.9 / 73.9 / 89.1 / 94.3 | 0.556 / 0.580 / 0.441 / 0.329 | 7 |
| amazon/chronos-bolt-small | 56.5 | -17.8 | 53.2 / 77.7 / 90.6 / 90.6 | 0.565 / 0.587 / 0.436 / 0.337 | 4 |
| amazon/chronos-bolt-base | 56.3 | -18.0 | 52.6 / 77.6 / 90.2 / 90.2 | 0.563 / 0.586 / 0.440 / 0.345 | 7 |

**Ordering the forecast, all products** (share of weeks out of stock · units left over)

| order | run out 1 week in 2 | run out 1 week in 4 | run out 1 week in 10 | run out 1 week in 20 |
|---|---|---|---|---|
| last week's sales | 47.2% · 330,259 | 47.2% · 330,259 | 47.2% · 330,259 | 47.2% · 330,259 |
| same as last week | 47.2% · 330,259 | 22.1% · 624,471 | 9.3% · 1,189,345 | 5.1% · 1,757,530 |
| exponential smoothing | 36.3% · 261,444 | 24.9% · 443,984 | 10.0% · 1,007,100 | 5.7% · 1,609,313 |
| xgboost quantile | 48.0% · 132,648 | 25.1% · 395,270 | 10.6% · 932,396 | 5.6% · 1,500,686 |
| amazon/chronos-bolt-small | 44.7% · 160,787 | 21.5% · 471,851 | 9.1% · 1,016,050 | 9.1% · 1,016,050 |
| amazon/chronos-bolt-base | 45.5% · 157,631 | 21.5% · 461,689 | 9.5% · 986,524 | 9.5% · 986,524 |

**Ordering the forecast, the showcase products** (260 product-weeks)

| order | run out 1 week in 2 | run out 1 week in 4 | run out 1 week in 10 | run out 1 week in 20 |
|---|---|---|---|---|
| last week's sales | 53.5% · 51,978 | 53.5% · 51,978 | 53.5% · 51,978 | 53.5% · 51,978 |
| same as last week | 53.5% · 51,978 | 21.9% · 101,387 | 10.4% · 206,886 | 5.8% · 308,876 |
| exponential smoothing | 36.2% · 42,183 | 24.6% · 78,441 | 10.0% · 174,726 | 6.2% · 269,713 |
| xgboost quantile | 53.8% · 19,637 | 25.4% · 67,435 | 9.6% · 158,534 | 5.0% · 250,959 |
| amazon/chronos-bolt-small | 50.4% · 22,603 | 23.1% · 74,899 | 10.4% · 163,102 | 10.4% · 163,102 |
| amazon/chronos-bolt-base | 53.1% · 21,795 | 23.8% · 71,985 | 11.9% · 154,568 | 11.9% · 154,568 |

**The showcase products, last week's sales against the model at 1 week in 10**

| product | units sold | WAPE % last week / model | weeks out of stock last week / model | units left over last week / model |
|---|---|---|---|---|
| White Hanging Heart T-Light Holder | 15,653 | 57.7 / 45.5 | 14 / 3 | 4,463 / 16,024 |
| Jumbo Bag Red Retrospot | 28,444 | 49.4 / 39.4 | 14 / 1 | 6,641 / 20,962 |
| Lunch Bag Red Retrospot | 10,684 | 42.6 / 32.1 | 15 / 0 | 2,200 / 9,474 |
| Pack Of 72 Retrospot Cake Cases | 15,899 | 66.5 / 45.0 | 16 / 3 | 5,128 / 17,529 |
| World War 2 Gliders Asstd Designs | 24,448 | 76.4 / 50.7 | 12 / 2 | 9,715 / 27,184 |
| Assorted Colour Bird Ornament | 21,418 | 56.0 / 42.4 | 12 / 2 | 5,707 / 17,820 |
| Small Popcorn Holder | 33,217 | 46.7 / 47.3 | 15 / 4 | 6,383 / 17,641 |
| Pink Blue Felt Craft Trinket Box | 8,627 | 100.6 / 76.9 | 16 / 4 | 4,224 / 7,650 |
| Assorted Colours Silk Fan | 10,497 | 92.1 / 69.3 | 11 / 3 | 4,861 / 13,992 |
| Party Bunting | 9,189 | 54.2 / 39.8 | 14 / 3 | 2,656 / 10,258 |

**Seed spread** (xgb: the same config, other seeds)

| seed | WAPE % | weeks at or below q90 % | weeks at or below q95 % |
|---|---|---|---|
| 42 | 55.6 | 89.1 | 94.3 |
| 2026 | 55.3 | 89.1 | 94.1 |
| 7 | 55.5 | 89.3 | 94.2 |

**Browser artifact**

| artifact | trees | model.json | gzip | showcase.json | tree walk vs xgboost |
|---|---|---|---|---|---|
| retail | 854 / 854 / 854 / 854 | 1707 KB | 392 KB | 5 KB | max |Δ| 1.1e-05 |
<!-- RESULTS:END -->

WAPE is the sum of absolute errors of the median over the units sold. "Weeks at or below" is
the share of product-weeks whose real sales were at or below the forecast quantile: a
calibrated 90% quantile has about 90%. Pinball is the weighted quantile loss at each level
(2 × sum of pinball losses / units sold; at q50 it is WAPE / 100). Seconds: the time to
produce every backtest forecast (Chronos on an RTX 5070 Ti; the xgboost line is the final fit
of the four boosters, a forecast then takes milliseconds).

The order simulation orders, every week and for every product, the forecast quantile that
runs out one week in N (1 in 2: the median, 1 in 10: the 90% quantile), rounded up to whole
units; "last week's sales" orders exactly what sold the week before. Each cell is the share of
product-weeks in which demand was above the order, then the units ordered and not sold.

- The model's median misses by 18.7 points of WAPE less than "same as last week" and by 5.0
  less than exponential smoothing; its 90% and 95% quantiles cover 89.1% and 94.3% of the
  weeks.
- Chronos-Bolt is close: 0.9 points of WAPE behind (small) and 0.7 (base). Three seeds of the
  model give 55.3 to 55.6, so the gap is more than noise, but small. Chronos-Bolt is trained
  for the quantiles 0.1 to 0.9 only, so its 95% quantile is its 90% and covers no more weeks.
- Ordering last week's sales runs out in 47.2% of the product-weeks. Ordering the model's 90%
  quantile runs out in 10.6%, at the price of 932,396 units left over against 330,259: running
  out less needs stock. At about the same stock-out rate as last week's sales (the model's
  median, 48.0%), the model leaves 132,648 units over, 40% of the habit's.
- Against "same as last week" with its own range (last week plus the 90% quantile of its past
  week-to-week changes), the model at 1 week in 10 leaves 932,396 units over instead of
  1,189,345, and runs out in 10.6% of the weeks instead of 9.3%.
- The ten showcase products show the same pattern; for the Small Popcorn Holder, with its
  spiky bulk orders, the model's median is no better than last week's sales.

## Reproduce

```bash
uv sync --extra chronos                                    # the extra: torch (CUDA 12.8 index) for Chronos
uv run forecast-data                                       # data/raw/online_retail_II.xlsx -> data/
uv run forecast-baseline --config configs/baseline-naive.yaml
uv run forecast-baseline --config configs/baseline-smoothing.yaml
uv run forecast-train --config configs/xgb.yaml            # seconds on a laptop CPU
uv run forecast-train --config configs/xgb.yaml --set name=xgb-seed-7 --set seed=7
uv run forecast-train --config configs/xgb.yaml --set name=xgb-seed-2026 --set seed=2026
uv run forecast-baseline --config configs/baseline-chronos-bolt-small.yaml
uv run forecast-baseline --config configs/baseline-chronos-bolt-base.yaml
uv run forecast-eval --all                                 # runs/ -> results/*.json
uv run forecast-export --run runs/<timestamp>-xgb --out artifacts/retail   # needs results/xgb.json
uv run forecast-report --readme README.md                  # results/ -> the tables above
```

The workbook `online_retail_II.xlsx` (UCI, dataset 502) goes into `data/raw/`; the first read
caches it as parquet. Without the extra everything but the two Chronos baselines runs; on a
CPU-only machine install torch from the CPU index before `uv sync --extra chronos`, and Chronos
runs on the CPU, slower.

`results/` is committed: one JSON per method (`forecast-eval`) and `data.json`
(`forecast-data`). The tables above are built from these files only. `forecast-export` reads
the run it is given and that run's file in `results/`, so it comes after `forecast-eval` and
refuses a run that was not evaluated.

### The browser artifact

`artifacts/retail/` is committed and holds what a page needs:

| file | contents |
|---|---|
| `model.json` | the four quantile boosters as node arrays, the calibration, the feature settings |
| `showcase.json` | the showcase products (`configs/showcase.yaml`) in menu order: code, name, every week's units |
| `fixtures.json` | for a JavaScript port to reproduce, not loaded by a page: random product-weeks with their history, features and each booster's output; the model's backtest forecasts for the showcase products and the evaluator's order simulation per service level |
| `export.json` | tree counts, sizes, the tree walk's largest gap to xgboost |

### The widget

`web/` is the page's widget (v3.1.1): vanilla ES modules, no build step, no dependencies,
everything computed on the visitor's device. `forecast-widget.js` exports
`createForecastWidget(root, options)`; `showcase.json` and `model.json` are loaded from next to
the module (`config.js`; `?local=/artifacts/retail/` loads another folder).

1. **Pick a product**: the ten showcase products by name. The answer is one number, "Order N",
   for the week after the data (5 December 2011), and one sentence that splits it into what the
   model expects to sell (its median) and the buffer on top.
2. **How much stock?** Lean, Balanced or Safe: the orders that run out 1 week in 2 / 4 / 10
   (the 50 / 75 / 90% quantile). The page opens on Balanced; the 95% quantile is not on it.
3. **How it would have gone over the last six months**: one chart of the 26 backtest weeks.
   Bars are the units sold, a step line is the model's order for each week, and the part of a
   bar above the line, in black, is a week that ran out. Below it, a two-row table counts weeks
   out of stock and units left over for ordering what sold the week before and for the model,
   and a sentence states the trade-off.
4. **Try your own sales** (collapsed): paste or draw weekly sales (20 to 260 weeks). The last
   number is taken as this week, so the calendar features come from today's date. Weeks missing
   at the start (a year ago, under 26 weeks) are missing features, as in training.

The browser computes two things: the model's forecasts (`model.js`) and the orders and tallies
that follow from them, for the model and for ordering what sold the week before (`orders.js`).
The tests check them against `fixtures.json`: the features (equal in float32) and the tree walk
on every random case, the 26 backtest forecasts of every showcase product against the run's,
and every count of weeks out of stock and units left over against the evaluator's, for each
product and service level. `useNumbers(units)` forecasts a series from code; it throws a
`RangeError` for fewer than 9 weeks. `forecast-widget.css` styles everything the widget creates,
on the page's colour and font tokens; `web/index.html` is the development page
(`python -m http.server` from the repo root, open `/web/`).

### Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format
uv run mypy                                           # strict, src and tests
uv run pytest                                         # synthetic data, CPU, seconds
node --test "web/*.test.js"                           # widget, parity with Python on the shipped model
npx prettier@3.3.3 --check "web/*.js"                 # widget format
npx -p typescript@5.6.3 tsc -p jsconfig.json          # widget JSDoc types
```

CI runs all of them, Python on 3.11 and 3.12 from the lockfile.

## Design

- **One model for every product.** Targets and features are divided by the product's mean of
  the last eight weeks, so a best seller and a slow seller are the same problem and a new
  product needs no retraining. The cost: after a jump in demand the scale takes eight weeks
  to catch up.
- **A range, read as an order.** Four quantile boosters (50, 75, 90, 95%); "run out one week
  in N" orders the 1 − 1/N quantile. Each upper quantile gets one factor on its distance above
  the median, fitted on the validation window so that it covers its share of weeks. Quantiles
  can cross, so every forecast sorts them.
- **Honest baselines.** "Same as last week" is what a shop does without a forecast. To compare
  ranges as well as points it gets one the same way exponential smoothing does: its own
  one-week-ahead misses over the product's last 52 weeks, added to the point forecast.
- **Choices on validation, scores on the backtest.** Recipe, calibration and smoothing alpha
  all come from the 13 weeks before the backtest (March to May 2011). A 26-week window would
  start in December and leave the models scored on it less than a year of history and no
  Christmas to learn from. Which products are modelled is decided on the weeks before the
  backtest too.
- **One contract for every method.** Each run writes `forecasts.parquet` and `summary.json` in
  the same layout (`runs.py`), so one evaluator scores the model and every baseline on the
  same product-weeks, and the tables above are generated, not typed.
- **Trees as plain arrays, not a runtime.** `export.py` writes each tree as node arrays; the
  export fails if walking them disagrees with xgboost by more than 1e-4.

## How it works

1. `data.py`: sales are rows that are not cancellations, with positive quantity and price and
   a real product code (no postage, fees or adjustments); units are summed per
   product and full Monday-start week; a week without a sale is 0. Products that sold in at
   least 90% of the weeks before the backtest are modelled.
2. `features.py`: for the week after the origin: week of the year, a pre-Christmas flag
   (September to mid-December), the last four weeks, the same weeks a year earlier and the
   year-on-year change, 4-, 13- and 26-week means, recent maxima and minimum, spread, share of
   weeks without a sale and a four-week trend. Every count is divided by the scale.
3. `train.py`: one XGBoost quantile regressor per quantile, trained on every product and every
   week before the backtest, then frozen. Depth, rate and rounds come from the validation
   window (early stopping on the median's pinball loss).
4. `baselines.py`: same as last week; exponential smoothing (`smoothing.py`); Chronos-Bolt
   zero-shot on every week before the forecast week.
5. `evaluate.py`: the last 26 weeks, each forecast from the weeks before it: WAPE, coverage and
   pinball loss per quantile, and the order simulation per service level, for all products and
   for the showcase products.
6. `export.py`: `artifacts/retail/`, the two files a page loads and the cases its tests reproduce.

## Limitations

- Two years of data: the model sees one Christmas before the backtest, and the backtest
  (June to November 2011) ends before the next one.
- The order simulation is a one-week newsvendor: the order arrives before the week starts (no
  lead time), nothing is carried over from week to week, and a week's demand is what sold.
  Sales in a week the shop ran out understate demand; the data cannot show that.
- Wholesale orders make demand spiky; a single customer's bulk order is not predictable from
  the product's history, and the WAPEs above say what that costs every method.
- Only products that sell nearly every week are modelled; new and intermittent products need
  a different method.
- One cutoff and one backtest window; the seed spread says how much is noise.

## Licence

Apache-2.0. Online Retail II: CC BY 4.0 (Chen, D. 2019, UCI Machine Learning Repository).
Chronos-Bolt: Apache-2.0. XGBoost: Apache-2.0.
