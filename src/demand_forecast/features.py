"""Features for one forecast: a product's weekly units up to the origin and the target week.

Every count is divided by `scale` (the mean of the last SCALE_WEEKS weeks, at least 1), so one
model serves a product that sells 50 units a week and one that sells 5,000, and a product it
has never seen needs no retraining. `web/model.js` mirrors these definitions; the export
writes the cases it must agree on (`fixtures.json`).
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np

from demand_forecast.backtest import week_index
from demand_forecast.data import WeeklySales

SCALE_WEEKS = 8
YEAR = 52
PRE_CHRISTMAS = ((9, 1), (12, 14))  # (month, day) range of the target Monday

FEATURE_NAMES = (
    "week_of_year",
    "pre_christmas",
    "log_scale",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "year_ago",
    "year_ago_3",
    "yoy_4",
    "mean_4",
    "mean_13",
    "mean_26",
    "max_4",
    "max_13",
    "min_4",
    "std_8",
    "zeros_8",
    "trend_4",
)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return math.nan
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _ratio(a: float, b: float) -> float:
    return a / b if b and not math.isnan(a) and not math.isnan(b) else math.nan


def scale_of(y: list[float]) -> float:
    """Mean of the last SCALE_WEEKS weeks, at least 1 unit; NaN with fewer weeks than that."""
    if len(y) < SCALE_WEEKS:
        return math.nan
    return max(_mean(y[-SCALE_WEEKS:]), 1.0)


def pre_christmas(week: date) -> bool:
    (m0, d0), (m1, d1) = PRE_CHRISTMAS
    return date(week.year, m0, d0) <= week <= date(week.year, m1, d1)


def features_for(y: list[float], week: date, scale: float | None = None) -> list[float]:
    """Feature vector (FEATURE_NAMES order) for the week `week`, from `y`, the weeks before it.

    `scale` is `scale_of(y)` when the caller has it already.
    """
    s = scale_of(y) if scale is None else scale
    if math.isnan(s):
        return [math.nan] * len(FEATURE_NAMES)
    t = len(y)  # index of the target week

    def scaled(i: int) -> float:
        return y[i] / s if 0 <= i < t else math.nan

    def last(n: int, end: int = t) -> list[float]:
        """The `n` weeks before index `end` (fewer at the start), scaled."""
        return [y[i] / s for i in range(max(0, end - n), end)]

    year_ago = last(3, t - YEAR + 2) if t - YEAR + 1 >= 0 else []
    return [
        float(week.isocalendar().week),
        float(pre_christmas(week)),
        math.log(s),
        scaled(t - 1),
        scaled(t - 2),
        scaled(t - 3),
        scaled(t - 4),
        scaled(t - YEAR),
        _mean(year_ago),
        _ratio(_mean(last(4)), _mean(last(4, t - YEAR)) if t - YEAR >= 4 else math.nan),
        _mean(last(4)),
        _mean(last(13)),
        _mean(last(26)),
        max(last(4)),
        max(last(13)),
        min(last(4)),
        _std(last(8)),
        _mean([float(v == 0) for v in last(8)]),
        _ratio(_mean(last(4)), _mean(last(4, t - 4)) if t >= 8 else math.nan),
    ]


def histories_at(sales: WeeklySales, week: date) -> dict[str, list[float]]:
    """Each product's units in the weeks before `week`, when there are enough to forecast."""
    t = week_index(sales.weeks, week)
    return {code: y[:t] for code, y in sales.units.items() if t >= SCALE_WEEKS}


def feature_rows(
    sales: WeeklySales, first: date, last: date
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, date]], np.ndarray]:
    """Features, scaled targets, (product, week) keys and scales of the weeks first..last.

    Weeks with fewer than SCALE_WEEKS weeks before them are skipped.
    """
    xs, ys, keys, scales = [], [], [], []
    week = max(first, sales.weeks[0] + timedelta(weeks=SCALE_WEEKS))
    while week <= last:
        t = week_index(sales.weeks, week)
        for code, y in sales.units.items():
            s = scale_of(y[:t])
            xs.append(features_for(y[:t], week, s))
            ys.append(y[t] / s)
            keys.append((code, week))
            scales.append(s)
        week += timedelta(weeks=1)
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        keys,
        np.asarray(scales, dtype=np.float64),
    )
