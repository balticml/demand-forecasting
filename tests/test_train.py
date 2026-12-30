from pathlib import Path
from typing import Any

import numpy as np
import pytest

from demand_forecast import metrics
from demand_forecast.runs import read_json
from demand_forecast.train import TrainConfig, calibrate, calibration_factors, run
from tests.contract import check_run


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory, data_dir: Path) -> Path:
    """A small search (one depth, one rate, early stopping) on the synthetic data."""
    cfg = TrainConfig(
        name="tiny",
        n_estimators=40,
        grid_depths=[2],
        grid_rates=[0.2],
        early_stopping_rounds=5,
        min_child_weight=2,
        data_dir=str(data_dir),
        runs_dir=str(tmp_path_factory.mktemp("runs")),
    )
    return run(cfg)


@pytest.fixture(scope="module")
def summary(tiny_run: Path) -> dict[str, Any]:
    return dict(read_json(tiny_run / "summary.json"))


def test_calibration_moves_each_upper_quantile_to_its_nominal_coverage() -> None:
    rng = np.random.default_rng(0)
    q50 = rng.uniform(5, 10, 20000)
    y = q50 + rng.normal(0, 1, q50.size)
    pred = np.stack([q50, q50 + 3, q50 + 4, q50 + 5], axis=1)  # far too high
    factors = calibration_factors(y, pred)
    assert set(factors) == {"q75", "q90", "q95"}
    assert all(k < 1 for k in factors.values())
    after = calibrate(pred, factors)
    for j, q in enumerate((75, 90, 95), 1):
        assert metrics.coverage(y, after[:, j]) == pytest.approx(q, abs=0.5)
    assert calibrate(pred, None) is pred


def test_training_writes_four_boosters(tiny_run: Path) -> None:
    for q in ("q50", "q75", "q90", "q95"):
        assert (tiny_run / f"model_{q}.json").exists()


def test_training_summary_records_the_search_and_the_calibration(summary: dict[str, Any]) -> None:
    assert summary["kind"] == "model"
    assert summary["products"] == 3
    assert summary["chosen"]["max_depth"] == 2
    assert 1 <= summary["chosen"]["rounds"] <= 40
    assert summary["chosen"]["rounds"] == summary["trials"][0]["rounds"]
    assert set(summary["calibration"]) == {"q75", "q90", "q95"}
    assert summary["validation"]["n_val"] == 3 * 13


def test_backtest_forecasts_follow_the_contract_at_every_volume(tiny_run: Path) -> None:
    fc = check_run(tiny_run, products=3)
    # the small product (level 40) forecasts near its level: scaling works across products
    assert 15 < fc[fc["product"] == "10002A"]["q50"].mean() < 120
