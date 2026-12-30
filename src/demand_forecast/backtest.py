"""The evaluation protocol every method follows: weeks, quantiles, windows, order levels.

Every forecast is one week ahead, made from the weeks before it. The backtest is the last
BACKTEST_WEEKS full weeks of the data, from `CUTOFF` on; recipes, smoothing constants and the
calibration are chosen on the VALIDATION_WEEKS before it, never on the backtest. Models are fit
on weeks before the cutoff and frozen.

The validation window is 13 weeks (March to May 2011), not 26: a window starting in December
would leave the models scored on it less than a year of history and no Christmas to learn from.
"""

from __future__ import annotations

from datetime import date, timedelta

LAST_WEEK = date(2011, 11, 28)  # the last full week; the data ends on Friday 9 Dec 2011
BACKTEST_WEEKS = 26
VALIDATION_WEEKS = 13
CUTOFF = LAST_WEEK - timedelta(weeks=BACKTEST_WEEKS - 1)  # the first backtest week
QUANTILES = (0.5, 0.75, 0.9, 0.95)
# "run out one week in N": the order is the forecast's 1 - 1/N quantile
SERVICE_LEVELS = (2, 4, 10, 20)


def level_quantile(n: int) -> float:
    """The quantile that runs out one week in `n`: 10 -> 0.9."""
    return round(1 - 1 / n, 4)


def quantile_key(q: float) -> str:
    """0.75 -> "q75": a quantile's column name."""
    return f"q{round(q * 100):02d}"


def validation_start(cutoff: date = CUTOFF, weeks: int = VALIDATION_WEEKS) -> date:
    return cutoff - timedelta(weeks=weeks)


def week_index(weeks: list[date], week: date) -> int:
    """Position of the Monday `week` in the consecutive Mondays `weeks`."""
    return (week - weeks[0]).days // 7
