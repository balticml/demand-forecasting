"""Simple exponential smoothing: one level per product, updated every week, nothing else.

The forecast for next week is the level; a small step `alpha` follows the product slowly, a
large one chases last week. `alpha` is chosen on the validation window before the cutoff
(`search`), never on the backtest.
"""

from __future__ import annotations

from datetime import date

from demand_forecast.backtest import week_index
from demand_forecast.data import WeeklySales

GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7)


def levels(y: list[float], alpha: float) -> list[float]:
    """levels[t] is the forecast for week t from the weeks before it (t >= 1).

    The level starts at the first week and moves `alpha` of the way to each new week.
    """
    out = [float("nan")]
    level = y[0] if y else float("nan")
    for v in y[1:]:
        out.append(level)
        level = alpha * v + (1 - alpha) * level
    out.append(level)
    return out


def errors(y: list[float], alpha: float) -> list[float]:
    """One-week-ahead errors (actual - forecast) for weeks 1..len(y) - 1."""
    forecasts = levels(y, alpha)
    return [y[t] - forecasts[t] for t in range(1, len(y))]


def search(
    sales: WeeklySales, first: date, end: date, grid: tuple[float, ...] = GRID
) -> tuple[float, list[dict[str, float]]]:
    """The alpha with the lowest WAPE over the target weeks from `first` up to `end`."""
    a, b = week_index(sales.weeks, first), week_index(sales.weeks, end)
    trials = []
    for alpha in grid:
        err = total = 0.0
        for y in sales.units.values():
            forecasts = levels(y[:b], alpha)
            for t in range(max(a, 1), b):
                err += abs(y[t] - forecasts[t])
                total += y[t]
        trials.append({"alpha": alpha, "wape": round(100 * err / total, 3)})
    best = min(trials, key=lambda t: t["wape"])
    return best["alpha"], trials
