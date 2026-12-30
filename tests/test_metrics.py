import math

import numpy as np
import pytest

from demand_forecast import metrics

Y = np.array([10.0, 20.0, 30.0])
POINT = np.array([12.0, 20.0, 27.0])


def test_wape_is_the_absolute_error_over_the_total() -> None:
    assert metrics.wape(Y, POINT) == pytest.approx(100 * 5 / 60)
    assert math.isnan(metrics.wape(np.array([]), np.array([])))


def test_pinball_weights_under_and_over_forecasts_by_the_level() -> None:
    y = np.array([10.0])
    assert metrics.pinball(y, np.array([8.0]), 0.9).item() == pytest.approx(0.9 * 2)
    assert metrics.pinball(y, np.array([12.0]), 0.9).item() == pytest.approx(0.1 * 2)


def test_weighted_pinball_of_the_median_is_wape_over_100() -> None:
    assert metrics.weighted_pinball(Y, POINT, 0.5) == pytest.approx(metrics.wape(Y, POINT) / 100)


def test_coverage_is_the_share_of_weeks_at_or_below_the_quantile() -> None:
    assert metrics.coverage(Y, np.array([10.0, 19.0, 31.0])) == pytest.approx(200 / 3)


def test_orders_round_up_to_whole_units_and_never_go_negative() -> None:
    assert metrics.order_units(np.array([3.0, 3.2, -1.0, 0.0])).tolist() == [3.0, 4.0, 0.0, 0.0]


def test_order_simulation_counts_stockouts_and_leftover_week_by_week() -> None:
    demand = np.array([10.0, 20.0, 5.0, 8.0])
    order = np.array([12.0, 15.0, 5.0, 0.0])
    assert metrics.simulate_orders(demand, order) == {
        "weeks": 4,
        "stockout_weeks": 2,  # 20 > 15 and 8 > 0; 5 against 5 is enough
        "leftover": 2.0,  # nothing carried over: week 1's two units do not help week 2
    }
