import math
from datetime import date
from pathlib import Path

import pytest

from demand_forecast import data, features

NAMES = features.FEATURE_NAMES


def feature(values: list[float], name: str) -> float:
    return values[NAMES.index(name)]


def test_scale_is_the_eight_week_mean_floored_at_one_unit() -> None:
    assert features.scale_of([4.0] * 8) == 4.0
    assert features.scale_of([0.0] * 10) == 1.0
    assert math.isnan(features.scale_of([4.0] * 7))


def test_lags_and_rolling_values_are_relative_to_the_scale() -> None:
    y = [10.0] * 7 + [30.0]  # scale 12.5
    x = features.features_for(y, date(2010, 3, 1))
    assert feature(x, "lag_1") == pytest.approx(30 / 12.5)
    assert feature(x, "lag_2") == pytest.approx(10 / 12.5)
    assert feature(x, "max_4") == pytest.approx(30 / 12.5)
    assert feature(x, "log_scale") == pytest.approx(math.log(12.5))
    assert feature(x, "zeros_8") == 0.0


def test_the_year_ago_features_are_missing_until_a_year_of_history() -> None:
    short = features.features_for([5.0] * 30, date(2010, 7, 5))
    assert math.isnan(feature(short, "year_ago"))
    assert math.isnan(feature(short, "yoy_4"))
    y = [float(i) for i in range(1, 61)]  # target index 60, a year earlier is index 8 (= 9)
    long = features.features_for(y, date(2011, 2, 7))
    scale = sum(y[-8:]) / 8
    assert feature(long, "year_ago") == pytest.approx(9 / scale)
    assert feature(long, "year_ago_3") == pytest.approx(9 / scale)  # mean of 8, 9 and 10


def test_pre_christmas_runs_from_september_to_mid_december() -> None:
    assert not features.pre_christmas(date(2011, 8, 29))
    assert features.pre_christmas(date(2011, 9, 5))
    assert features.pre_christmas(date(2011, 12, 12))
    assert not features.pre_christmas(date(2011, 12, 19))


def test_feature_rows_cover_every_product_and_week_with_enough_history(data_dir: Path) -> None:
    sales = data.load_sales(data_dir)
    x, y, keys, scales = features.feature_rows(sales, sales.weeks[0], sales.weeks[-1])
    weeks = len(sales.weeks) - features.SCALE_WEEKS
    assert x.shape == (3 * weeks, len(NAMES))
    assert len(y) == len(keys) == len(scales) == 3 * weeks
    assert keys[0] == ("10001", sales.weeks[features.SCALE_WEEKS])
