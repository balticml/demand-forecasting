from datetime import date, timedelta

from demand_forecast.backtest import (
    BACKTEST_WEEKS,
    CUTOFF,
    LAST_WEEK,
    QUANTILES,
    SERVICE_LEVELS,
    level_quantile,
    quantile_key,
    validation_start,
)


def test_every_service_level_orders_a_forecast_quantile() -> None:
    assert [level_quantile(n) for n in SERVICE_LEVELS] == list(QUANTILES)


def test_the_backtest_is_the_last_26_weeks_and_validation_the_13_before() -> None:
    assert date(2011, 6, 6) == CUTOFF
    assert (LAST_WEEK - CUTOFF).days // 7 + 1 == BACKTEST_WEEKS
    assert validation_start() == CUTOFF - timedelta(weeks=13)


def test_quantile_key_names_a_quantile_in_files() -> None:
    assert [quantile_key(q) for q in QUANTILES] == ["q50", "q75", "q90", "q95"]
