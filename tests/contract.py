"""The run contract every method shares, as one check the run tests reuse."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from demand_forecast.backtest import BACKTEST_WEEKS
from demand_forecast.runs import read_json

FORECAST_COLUMNS = ["product", "week", "q50", "q75", "q90", "q95"]
SUMMARY_HEAD = {"name", "model", "kind", "seconds", "params", "cutoff", "weeks", "products"}


def check_run(run_dir: Path, products: int) -> pd.DataFrame:
    """Assert the run's forecasts and summary follow the contract; returns the forecasts."""
    f = pd.read_parquet(run_dir / "forecasts.parquet")
    assert list(f.columns) == FORECAST_COLUMNS
    assert len(f) == products * BACKTEST_WEEKS
    assert f["week"].nunique() == BACKTEST_WEEKS
    assert (f["q50"] >= 0).all()
    assert (f["q50"] <= f["q75"]).all()
    assert (f["q75"] <= f["q90"]).all()
    assert (f["q90"] <= f["q95"]).all()
    summary = read_json(run_dir / "summary.json")
    assert summary.keys() >= SUMMARY_HEAD
    assert len(summary["weeks"]) == BACKTEST_WEEKS
    return f
