"""Score a run's backtest forecasts and simulate the orders they would have placed.

    forecast-eval --run runs/20261107-120000-naive
    forecast-eval --all

Reads `<run>/forecasts.parquet`, joins the units really sold and last week's units, and writes
`results/<run name>.json`: WAPE of the median (and of "same as last week" on the same rows),
the share of weeks at or below each quantile, the weighted pinball loss per quantile, and the
order simulation, for every modelled product and for the showcase products on their own.

The order simulation: for "run out one week in N", order the forecast's 1 - 1/N quantile,
rounded up to whole units; the habit it is compared with orders last week's sales. Each week
stands alone: the order arrives before the week starts (no lead time) and what is left over is
not carried into the next week.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from demand_forecast import cli, data, metrics
from demand_forecast.backtest import QUANTILES, SERVICE_LEVELS, level_quantile, quantile_key
from demand_forecast.runs import latest_runs, read_json, write_json

RESULTS_DIR = Path("results")


def scored_rows(run_dir: Path, sales: data.WeeklySales) -> pd.DataFrame:
    """The run's forecasts with `y` (units sold that week) and `last` (the week before)."""
    f = pd.read_parquet(run_dir / "forecasts.parquet")
    index = {w: i for i, w in enumerate(sales.weeks)}
    weeks = [index[w] for w in pd.to_datetime(f["week"]).dt.date]
    f["y"] = [sales.units[c][i] for c, i in zip(f["product"], weeks, strict=True)]
    f["last"] = [sales.units[c][i - 1] for c, i in zip(f["product"], weeks, strict=True)]
    return f


def order_stats(f: pd.DataFrame) -> dict[str, Any]:
    """Orders at every service level, and the habit of ordering last week's sales."""
    y = f["y"].to_numpy(dtype=float)
    return {
        "levels": {
            str(n): metrics.simulate_orders(
                y, metrics.order_units(f[quantile_key(level_quantile(n))].to_numpy(dtype=float))
            )
            for n in SERVICE_LEVELS
        },
        "last_week": metrics.simulate_orders(y, f["last"].to_numpy(dtype=float)),
    }


def summarize(f: pd.DataFrame) -> dict[str, Any]:
    y = f["y"].to_numpy(dtype=float)
    q = {a: f[quantile_key(a)].to_numpy(dtype=float) for a in QUANTILES}
    return {
        "n": len(f),
        "units": float(y.sum()),
        "wape": round(metrics.wape(y, q[0.5]), 2),
        "wape_last_week": round(metrics.wape(y, f["last"].to_numpy(dtype=float)), 2),
        "coverage": {quantile_key(a): round(metrics.coverage(y, q[a]), 1) for a in QUANTILES},
        "pinball": {
            quantile_key(a): round(metrics.weighted_pinball(y, q[a], a), 4) for a in QUANTILES
        },
        "orders": order_stats(f),
    }


def evaluate_run(
    run_dir: Path,
    data_dir: Path = data.DEFAULT_DIR,
    results_dir: Path = RESULTS_DIR,
    showcase: list[data.Showcase] | None = None,
) -> dict[str, Any]:
    """Metrics for one run, also written to `results_dir/<run name>.json`."""
    summary = read_json(run_dir / "summary.json")
    sales = data.load_sales(data_dir)
    f = scored_rows(run_dir, sales)
    expected = len(summary["weeks"]) * summary["products"]
    if len(f) != expected or f[[quantile_key(a) for a in QUANTILES]].isna().any().any():
        raise ValueError(f"{run_dir.name}: {len(f)} forecasts, expected {expected} without gaps")
    showcase = data.load_showcase() if showcase is None else showcase
    picked = f[f["product"].isin({p.code for p in showcase})]
    result = {
        "run": run_dir.name,
        "name": summary["name"],
        "model": summary["model"],
        "kind": summary["kind"],
        "seconds": summary["seconds"],
        "params": summary["params"],
        "seed": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")).get("seed"),
        "weeks": [summary["weeks"][0], summary["weeks"][-1]],
        "products": summary["products"],
        **summarize(f),
        "showcase": summarize(picked),
        "by_product": {
            p.code: {"name": p.name, **summarize(picked[picked["product"] == p.code])}
            for p in showcase
        },
    }
    write_json(results_dir / f"{summary['name']}.json", result)
    return result


def format_row(r: dict[str, Any]) -> str:
    cov = " ".join(f"{v:>5.1f}" for v in r["coverage"].values())
    return f"{r['name']:<22} {r['wape']:>6.1f} {r['wape_last_week']:>6.1f}  {cov}"


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    p = cli.parser(__doc__)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", type=Path, help="run directory with forecasts.parquet")
    which.add_argument("--all", action="store_true", help="the latest run of each name")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--data-dir", type=Path, default=data.DEFAULT_DIR)
    p.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)
    runs = list(latest_runs(args.runs).values()) if args.all else [args.run]
    if not runs:
        p.error(f"no finished runs under {args.runs}")
    keys = " ".join(f"{quantile_key(a):>5}" for a in QUANTILES)
    print(f"{'run':<22} {'WAPE':>6} {'last':>6}  {keys}")
    for run_dir in runs:
        print(format_row(evaluate_run(run_dir, args.data_dir, args.results)))


if __name__ == "__main__":
    main()
