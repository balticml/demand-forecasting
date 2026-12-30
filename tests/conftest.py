"""Shared fixtures: a tiny synthetic weekly dataset in the layout of data.py.

No network, no GPU: every test runs on a CPU runner in seconds.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_forecast.backtest import LAST_WEEK
from demand_forecast.data import Showcase

FIRST_WEEK = date(2009, 12, 7)  # the first Monday of the real data
WEEKS = [FIRST_WEEK + timedelta(weeks=i) for i in range((LAST_WEEK - FIRST_WEEK).days // 7 + 1)]
LEVELS = {"10001": 500.0, "10002A": 40.0, "20003": 3000.0}
SHOWCASE = [Showcase("20003", "Third"), Showcase("10001", "First")]


def synthetic_units(level: float, seed: int) -> list[float]:
    """Weekly units: an autumn rise, 30% lognormal noise, nothing in the Christmas week."""
    rng = np.random.default_rng(seed)
    y = []
    for week in WEEKS:
        season = 1 + 0.5 * math.exp(-(((week.month - 10.5) / 1.2) ** 2))
        closed = week.month == 12 and week.day >= 25
        y.append(0.0 if closed else float(round(level * season * rng.lognormal(0, 0.3))))
    return y


def build_tiny(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    for seed, (code, level) in enumerate(LEVELS.items()):
        units = synthetic_units(level, seed)
        frames.append(pd.DataFrame({"product": code, "week": WEEKS, "units": units}))
    pd.concat(frames, ignore_index=True).to_parquet(root / "weekly.parquet", index=False)
    return root


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny(tmp_path_factory.mktemp("data"))
