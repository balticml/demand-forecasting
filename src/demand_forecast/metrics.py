"""Forecast metrics and the order simulation shared by every method's evaluation."""

from __future__ import annotations

from typing import TypedDict

import numpy as np


class Orders(TypedDict):
    """What ordering `order` every week would have done against the real demand."""

    weeks: int
    stockout_weeks: int  # weeks in which demand was above the order
    leftover: float  # units ordered and not sold, summed over the weeks


def wape(y: np.ndarray, point: np.ndarray) -> float:
    """Weighted absolute percentage error, in %: sum |y - point| / sum y."""
    return float(100 * np.abs(y - point).sum() / np.abs(y).sum()) if y.size else float("nan")


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    """Per-row quantile loss of the forecast `q` at level `alpha`."""
    diff = y - q
    loss: np.ndarray = np.maximum(alpha * diff, (alpha - 1) * diff)
    return loss


def weighted_pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """2 * sum(pinball) / sum y: the weighted quantile loss at one level (0.5: WAPE / 100)."""
    total = np.abs(y).sum()
    return float(2 * pinball(y, q, alpha).sum() / total) if total else float("nan")


def coverage(y: np.ndarray, q: np.ndarray) -> float:
    """Share of actuals at or below the forecast quantile `q`, in %."""
    return float(100 * (y <= q).mean()) if y.size else float("nan")


def order_units(q: np.ndarray) -> np.ndarray:
    """Whole units to order from a forecast quantile: rounded up, never negative."""
    out: np.ndarray = np.ceil(np.clip(q, 0, None) - 1e-9)
    return out


def simulate_orders(y: np.ndarray, order: np.ndarray) -> Orders:
    """One week at a time, no lead time, no stock carried over: each week is its own order."""
    return Orders(
        weeks=int(y.size),
        stockout_weeks=int((y > order).sum()),
        leftover=float(np.clip(order - y, 0, None).sum()),
    )
