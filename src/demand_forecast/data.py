"""Weekly units sold per product, from the UCI Online Retail II transactions (CC BY 4.0).

    forecast-data      # data/raw/online_retail_II.xlsx -> data/weekly.parquet

`results/data.json` records the counts, for the README.

The shop is a UK online gift shop, many of its customers wholesalers. A sale is a row that is
not a cancellation (invoice starting with "C"), with positive quantity and price and a real
product code (five digits plus up to two letters, upper-cased: no postage, fees or manual
adjustments). Units are summed per product and Monday-start week; only full weeks are kept, and
a week without a sale is 0 (the shop closes over Christmas).

Modelled products are those that sold in at least MIN_SHARE of the weeks before the backtest
(`backtest.CUTOFF`), so nothing about the backtest weeks decides which products are scored.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yaml

from demand_forecast import cli
from demand_forecast.backtest import CUTOFF
from demand_forecast.runs import write_json

DEFAULT_DIR = Path("data")
SHOWCASE = Path("configs/showcase.yaml")
RAW_XLSX = "online_retail_II.xlsx"
RAW_PARQUET = "online_retail_II.parquet"
PRODUCT_CODE = re.compile(r"^\d{5}[A-Z]{0,2}$")
MIN_SHARE = 0.9


class WeeklySales(NamedTuple):
    """Units per product over the same consecutive Mondays."""

    weeks: list[date]
    units: dict[str, list[float]]


def load_raw(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """The workbook's two yearly sheets as one frame, cached as parquet after the first read."""
    raw = data_dir / "raw"
    cached = raw / RAW_PARQUET
    if cached.exists():
        return pd.read_parquet(cached)
    if not (raw / RAW_XLSX).exists():
        raise FileNotFoundError(f"put {RAW_XLSX} from UCI (dataset 502) into {raw}")
    df = pd.concat(pd.read_excel(raw / RAW_XLSX, sheet_name=None).values(), ignore_index=True)
    for column in ("Invoice", "StockCode", "Description", "Country"):
        df[column] = df[column].astype(str)
    df.to_parquet(cached, index=False)
    return df


def sales(df: pd.DataFrame) -> pd.DataFrame:
    """The rows that are sales of a product, by the rules in the module docstring."""
    df = df.assign(StockCode=df["StockCode"].astype(str).str.upper())
    keep = (
        ~df["Invoice"].astype(str).str.startswith("C")
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["StockCode"].str.match(PRODUCT_CODE)
    )
    return df[keep]


def full_weeks(first_day: date, last_day: date) -> list[date]:
    """The Mondays whose whole week lies between the two days."""
    monday = first_day + timedelta(days=(7 - first_day.weekday()) % 7)
    weeks = []
    while monday + timedelta(days=6) <= last_day:
        weeks.append(monday)
        monday += timedelta(weeks=1)
    return weeks


def weekly_units(rows: pd.DataFrame) -> pd.DataFrame:
    """Units per product (rows) and full Monday-start week (columns), 0 where nothing sold."""
    day = rows["InvoiceDate"].dt.normalize()
    weeks = full_weeks(day.min().date(), day.max().date())
    monday = (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).dt.date
    table = rows.assign(week=monday).groupby(["StockCode", "week"])["Quantity"].sum().unstack()
    return table.reindex(columns=weeks).fillna(0.0).astype(float)


def select_products(table: pd.DataFrame, cutoff: date, min_share: float = MIN_SHARE) -> list[str]:
    """Products that sold in at least `min_share` of the weeks before `cutoff`."""
    before = table[[w for w in table.columns if date.fromisoformat(str(w)) < cutoff]]
    share = (before > 0).mean(axis=1)
    return sorted(str(code) for code in share[share >= min_share].index)


def build(
    data_dir: Path = DEFAULT_DIR, min_share: float = MIN_SHARE, results_dir: Path = Path("results")
) -> dict[str, Any]:
    """Write `weekly.parquet` (product, week, units) for the modelled set; return the counts."""
    df = load_raw(data_dir)
    rows = sales(df)
    table = weekly_units(rows)
    codes = select_products(table, CUTOFF, min_share)
    modelled = table.loc[codes].rename_axis("product").reset_index()
    weekly = modelled.melt(id_vars="product", var_name="week", value_name="units")
    weekly.to_parquet(data_dir / "weekly.parquet", index=False)
    weeks = list(table.columns)
    info = {
        "rows": len(df),
        "sale_rows": len(rows),
        "products": len(table),
        "modelled": len(codes),
        "min_share": min_share,
        "weeks": len(weeks),
        "first_week": str(weeks[0]),
        "last_week": str(weeks[-1]),
    }
    write_json(results_dir / "data.json", info)
    return info


def load_sales(data_dir: Path = DEFAULT_DIR, products: int | None = None) -> WeeklySales:
    """Every modelled product's weekly units, or the first `products` of them."""
    path = data_dir / "weekly.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `forecast-data` first")
    table = pd.read_parquet(path).pivot(index="product", columns="week", values="units")
    codes = sorted(table.index)[:products]
    weeks = list(pd.to_datetime(pd.Series(table.columns)).dt.date)
    units = {str(c): [float(v) for v in table.loc[c].to_numpy()] for c in codes}
    return WeeklySales(weeks, units)


class Showcase(NamedTuple):
    code: str
    name: str


def load_showcase(path: Path = SHOWCASE) -> list[Showcase]:
    """The widget's products in menu order (configs/showcase.yaml)."""
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))["products"]
    return [Showcase(str(r["code"]), r["name"]) for r in rows]


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    p = cli.parser(__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--min-share", type=float, default=MIN_SHARE)
    args = p.parse_args(argv)
    info = build(args.data_dir, args.min_share)
    print(" ".join(f"{k}={v}" for k, v in info.items()))


if __name__ == "__main__":
    main()
