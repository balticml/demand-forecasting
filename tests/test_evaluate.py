from pathlib import Path
from typing import Any

import pytest

from demand_forecast import data
from demand_forecast.baselines import BaselineConfig, run_baseline
from demand_forecast.evaluate import evaluate_run
from demand_forecast.runs import read_json
from tests.conftest import SHOWCASE


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("naive")


@pytest.fixture(scope="module")
def naive(root: Path, data_dir: Path) -> dict[str, Any]:
    cfg = BaselineConfig(data_dir=str(data_dir), runs_dir=str(root / "runs"))
    return evaluate_run(run_baseline(cfg), data_dir, root / "results", SHOWCASE)


def test_the_naive_median_is_last_week_so_both_wapes_agree(naive: dict[str, Any]) -> None:
    assert naive["wape"] == naive["wape_last_week"]
    orders = naive["orders"]
    assert orders["levels"]["2"] == orders["last_week"]  # 1 in 2 orders the median


def test_higher_service_levels_run_out_less_and_leave_more_over(naive: dict[str, Any]) -> None:
    levels = [naive["orders"]["levels"][n] for n in ("2", "4", "10", "20")]
    outs = [o["stockout_weeks"] for o in levels]
    left = [o["leftover"] for o in levels]
    assert outs == sorted(outs, reverse=True)
    assert left == sorted(left)


def test_the_showcase_is_scored_on_its_own_and_per_product(naive: dict[str, Any]) -> None:
    assert naive["n"] == 3 * 26
    assert naive["showcase"]["n"] == 2 * 26
    assert list(naive["by_product"]) == ["20003", "10001"]
    total = sum(p["orders"]["last_week"]["leftover"] for p in naive["by_product"].values())
    assert naive["showcase"]["orders"]["last_week"]["leftover"] == total


def test_the_result_is_written_under_the_run_name(
    naive: dict[str, Any], root: Path, data_dir: Path
) -> None:
    assert read_json(root / "results" / "naive.json") == naive
    assert set(naive["coverage"]) == {"q50", "q75", "q90", "q95"}
    assert naive["weeks"][0] == data.load_sales(data_dir).weeks[-26].isoformat()
