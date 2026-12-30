from datetime import date, datetime
from pathlib import Path

import pandas as pd

from demand_forecast import data
from tests.conftest import FIRST_WEEK


def raw(rows: list[tuple[str, str, int, str, float]]) -> pd.DataFrame:
    """Transactions as (invoice, stock code, quantity, timestamp, price)."""
    return pd.DataFrame(
        {
            "Invoice": [r[0] for r in rows],
            "StockCode": [r[1] for r in rows],
            "Quantity": [r[2] for r in rows],
            "InvoiceDate": [datetime.fromisoformat(r[3]) for r in rows],
            "Price": [r[4] for r in rows],
        }
    )


def test_sales_drop_cancellations_returns_free_items_and_non_products() -> None:
    df = raw(
        [
            ("1", "85123a", 6, "2010-01-04 10:00", 2.55),  # kept, code upper-cased
            ("C2", "85123A", 6, "2010-01-04 11:00", 2.55),  # cancellation
            ("3", "85123A", -2, "2010-01-04 12:00", 2.55),  # return
            ("4", "85123A", 1, "2010-01-04 13:00", 0.0),  # free
            ("5", "POST", 1, "2010-01-04 14:00", 18.0),  # postage
            ("6", "DCGS0058", 1, "2010-01-04 15:00", 5.0),  # not a product code
            ("7", "15056BL", 2, "2010-01-04 16:00", 5.95),  # five digits and two letters
        ]
    )
    kept = data.sales(df)
    assert list(kept["Invoice"]) == ["1", "7"]
    assert list(kept["StockCode"]) == ["85123A", "15056BL"]


def test_full_weeks_start_on_monday_and_leave_out_partial_weeks() -> None:
    # Tuesday 1 Dec 2009 to Friday 9 Dec 2011, as in the data
    weeks = data.full_weeks(date(2009, 12, 1), date(2011, 12, 9))
    assert weeks[0] == date(2009, 12, 7)
    assert weeks[-1] == date(2011, 11, 28)
    assert len(weeks) == 104
    assert {w.weekday() for w in weeks} == {0}


def test_weekly_units_sum_per_monday_week_and_fill_weeks_without_a_sale() -> None:
    df = raw(
        [
            ("1", "10001", 1, "2010-01-02 09:00", 1.0),  # Saturday before the first Monday
            ("2", "10001", 3, "2010-01-04 09:00", 1.0),  # Monday
            ("3", "10001", 4, "2010-01-10 17:00", 1.0),  # Sunday, same week
            ("4", "10002", 5, "2010-01-19 09:00", 1.0),  # third week
            ("5", "10002", 9, "2010-01-26 09:00", 1.0),  # partial last week (ends on Tuesday)
        ]
    )
    table = data.weekly_units(data.sales(df))
    assert list(table.columns) == [date(2010, 1, 4), date(2010, 1, 11), date(2010, 1, 18)]
    assert list(table.loc["10001"]) == [7.0, 0.0, 0.0]
    assert list(table.loc["10002"]) == [0.0, 0.0, 5.0]


def test_select_products_counts_only_the_weeks_before_the_cutoff() -> None:
    weeks = [date(2010, 1, 4), date(2010, 1, 11), date(2010, 1, 18), date(2010, 1, 25)]
    table = pd.DataFrame(
        [[1, 1, 1, 0], [1, 0, 1, 1], [0, 0, 0, 9]], index=["a", "b", "c"], columns=weeks
    )
    assert data.select_products(table, date(2010, 1, 25), min_share=0.9) == ["a"]
    assert data.select_products(table, date(2010, 1, 25), min_share=0.6) == ["a", "b"]


def test_load_sales_keeps_the_weeks_in_order(data_dir: Path) -> None:
    sales = data.load_sales(data_dir)
    assert sales.weeks[0] == FIRST_WEEK
    assert sorted(sales.units) == ["10001", "10002A", "20003"]
    assert all(len(y) == len(sales.weeks) for y in sales.units.values())
    assert list(data.load_sales(data_dir, products=1).units) == ["10001"]


def test_the_shipped_showcase_has_eight_to_ten_distinct_products() -> None:
    showcase = data.load_showcase()
    assert 8 <= len(showcase) <= 10
    assert len({p.code for p in showcase}) == len(showcase)
    assert all(data.PRODUCT_CODE.match(p.code) and p.name for p in showcase)
