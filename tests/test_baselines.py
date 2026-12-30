from pathlib import Path

import numpy as np
import pytest

from demand_forecast import baselines, smoothing
from demand_forecast.baselines import BaselineConfig, run_baseline
from tests.contract import check_run


def test_smoothing_levels_move_alpha_of_the_way_to_each_week() -> None:
    assert smoothing.levels([10.0, 20.0, 0.0], 0.5) == pytest.approx(
        [np.nan, 10.0, 15.0, 7.5], nan_ok=True
    )
    assert smoothing.errors([10.0, 20.0, 0.0], 0.5) == [10.0, -15.0]


def test_smoothing_with_alpha_one_is_the_same_as_last_week() -> None:
    y = [3.0, 9.0, 4.0]
    assert smoothing.levels(y, 1.0)[1:] == y


def test_naive_median_is_last_week_and_the_range_comes_from_past_changes() -> None:
    y = [10.0, 12.0, 8.0, 14.0, 10.0]  # changes +2, -4, +6, -4
    q = baselines.naive(y)
    assert q[0] == 10.0
    assert q[1:].tolist() == pytest.approx(
        [10 + np.quantile([2, -4, 6, -4], a) for a in (0.75, 0.9, 0.95)]
    )


def test_the_range_uses_only_the_last_52_errors() -> None:
    errors = [100.0] * 10 + [1.0] * baselines.ERROR_WEEKS
    assert baselines.with_range(5.0, errors).tolist() == [5.0, 6.0, 6.0, 6.0]
    assert baselines.with_range(5.0, []).tolist() == [5.0] * 4


def test_chronos_needs_a_model_id() -> None:
    with pytest.raises(ValueError, match="needs `model`"):
        BaselineConfig(method="chronos")


@pytest.mark.parametrize("method", ["naive", "smoothing"])
def test_baseline_runs_follow_the_contract(
    method: baselines.Method, data_dir: Path, tmp_path: Path
) -> None:
    cfg = BaselineConfig(name=method, method=method, data_dir=str(data_dir), runs_dir=str(tmp_path))
    check_run(run_baseline(cfg), products=3)
