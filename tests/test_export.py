import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xgboost as xgb

from demand_forecast import features
from demand_forecast.evaluate import evaluate_run
from demand_forecast.export import booster_to_trees, export, predict_trees
from demand_forecast.train import TrainConfig, run
from tests.conftest import SHOWCASE

N_TREES = 12


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory, data_dir: Path) -> Path:
    """A tiny xgb run, evaluated."""
    root = tmp_path_factory.mktemp("export")
    runs, results = str(root / "runs"), root / "results"
    cfg = TrainConfig(
        search=False,
        n_estimators=N_TREES,
        min_child_weight=2,
        data_dir=str(data_dir),
        runs_dir=runs,
    )
    evaluate_run(run(cfg), data_dir, results, SHOWCASE)
    return root


@pytest.fixture(scope="module")
def tiny_run(root: Path) -> Path:
    return next((root / "runs").glob("*-xgb"))


@pytest.fixture(scope="module")
def exported(root: Path, tiny_run: Path, data_dir: Path) -> tuple[Path, dict[str, Any]]:
    out = root / "artifacts" / "tiny"
    return out, export(tiny_run, out, data_dir, root / "results", SHOWCASE)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_tree_walk_matches_xgboost_including_missing_values(tiny_run: Path) -> None:
    booster = xgb.Booster()
    booster.load_model(str(tiny_run / "model_q90.json"))
    base, trees = booster_to_trees(booster)
    rng = np.random.default_rng(1)
    x = rng.normal(1, 0.3, size=(200, len(features.FEATURE_NAMES))).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    dm = xgb.DMatrix(x, missing=np.nan, feature_names=list(features.FEATURE_NAMES))
    assert np.abs(predict_trees(base, trees, x) - booster.predict(dm)).max() < 1e-5
    assert len(trees) == N_TREES


def test_model_json_carries_the_trees_and_what_a_page_needs(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    out, stats = exported
    model = read(out / "model.json")
    assert model["features"] == list(features.FEATURE_NAMES)
    assert set(model["trees"]) == {"0.5", "0.75", "0.9", "0.95"}
    assert len(model["trees"]["0.5"]) == N_TREES
    assert set(model["calibration"]) == {"q75", "q90", "q95"}
    assert model["data_end"] == "2011-11-28"
    assert stats["parity_max_abs_diff"] < 1e-4


def test_showcase_json_has_each_product_in_menu_order_with_its_weekly_units(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    showcase = read(exported[0] / "showcase.json")
    assert showcase["first_week"] == "2009-12-07"
    assert [p["code"] for p in showcase["products"]] == ["20003", "10001"]
    assert all(set(p) == {"code", "name", "units"} for p in showcase["products"])
    assert len(showcase["products"][0]["units"]) == 104


def test_fixtures_carry_the_backtest_of_each_showcase_product_and_its_orders(
    exported: tuple[Path, dict[str, Any]], root: Path
) -> None:
    backtest = read(exported[0] / "fixtures.json")["backtest"]
    assert len(backtest["weeks"]) == 26
    assert backtest["weeks"][0] == "2011-06-06"
    assert list(backtest["products"]) == ["20003", "10001"]
    first = backtest["products"]["20003"]
    assert all(len(first["forecasts"][q]) == 26 for q in ("q50", "q75", "q90", "q95"))
    assert first["orders"] == read(root / "results" / "xgb.json")["by_product"]["20003"]["orders"]


def test_export_refuses_a_run_that_was_not_evaluated(
    tiny_run: Path, data_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="forecast-eval"):
        export(tiny_run, tmp_path / "out", data_dir, tmp_path / "results", SHOWCASE)


def test_fixtures_carry_the_features_and_every_quantile(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    case = read(exported[0] / "fixtures.json")["cases"][0]
    assert len(case["features"]) == len(features.FEATURE_NAMES)
    assert {"q50", "q75", "q90", "q95"} <= set(case)
    assert case["scale"] == features.scale_of(case["y"])
