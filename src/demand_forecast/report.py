"""Build the README results block from the committed results. Nothing is typed by hand.

    forecast-report
    forecast-report --readme README.md

Reads `results/*.json` (written by `forecast-eval`, the same schema for every method) and
`artifacts/retail/export.json`, prints Markdown and optionally writes it between the RESULTS markers
of a README.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from demand_forecast import cli
from demand_forecast.backtest import SERVICE_LEVELS
from demand_forecast.metrics import Orders
from demand_forecast.runs import read_json

BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
ORDER = ("naive", "smoothing", "xgb", "chronos-bolt-small", "chronos-bolt-base")
MODEL = "xgb"  # the method the per-product table compares with last week's sales
DATA = "data.json"  # written by forecast-data, not a method
SEED_RUNS = "xgb-seed-"  # the same recipe with other seeds: reported as the seed spread only
LAST_WEEK = "last week's sales"


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    """Every result, in ORDER first; all must score the same product-weeks."""
    files = sorted(Path(results_dir).glob("*.json"))
    results = [read_json(f) for f in files if f.name != DATA]
    rank = {name: i for i, name in enumerate(ORDER)}
    results.sort(key=lambda r: (rank.get(r["name"], len(ORDER)), r["name"]))
    if len({(r["n"], tuple(r["weeks"])) for r in results}) > 1:
        raise ValueError("results score different product-weeks; rerun forecast-eval --all")
    return results


def load_export(artifact_dir: Path) -> dict[str, Any] | None:
    path = artifact_dir / "export.json"
    return {"name": artifact_dir.name, **read_json(path)} if path.exists() else None


def num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}"


def units(x: float) -> str:
    return f"{x:,.0f}"


def markdown_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def accuracy_table(results: list[dict[str, Any]]) -> str:
    head = [
        "method",
        "WAPE %",
        "vs last week",
        "weeks at or below q50 / q75 / q90 / q95 %",
        "pinball q50 / q75 / q90 / q95",
        "seconds",
    ]
    rows = [
        [
            r["model"],
            num(r["wape"]),
            f"{r['wape'] - r['wape_last_week']:+.1f}",
            " / ".join(num(v) for v in r["coverage"].values()),
            " / ".join(f"{v:.3f}" for v in r["pinball"].values()),
            num(r["seconds"], 0),
        ]
        for r in results
    ]
    return markdown_table(head, rows)


def orders_cell(o: Orders) -> str:
    """Share of weeks out of stock · units left over."""
    return f"{100 * o['stockout_weeks'] / o['weeks']:.1f}% · {units(o['leftover'])}"


def orders_table(results: list[dict[str, Any]], scope: str | None) -> str:
    """Rows: the habit, then every method; columns: the service levels."""

    def orders_of(r: dict[str, Any]) -> dict[str, Any]:
        orders: dict[str, Any] = (r if scope is None else r[scope])["orders"]
        return orders

    head = ["order", *[f"run out 1 week in {n}" for n in SERVICE_LEVELS]]
    habit = orders_of(results[0])["last_week"]
    rows = [[LAST_WEEK, *[orders_cell(habit)] * len(SERVICE_LEVELS)]]
    rows += [
        [r["model"], *[orders_cell(orders_of(r)["levels"][str(n)]) for n in SERVICE_LEVELS]]
        for r in results
    ]
    return markdown_table(head, rows)


def product_table(results: list[dict[str, Any]], n: int) -> str:
    """Per showcase product: last week's sales against MODEL at one service level."""
    model = next(r for r in results if r["name"] == MODEL)
    head = [
        "product",
        "units sold",
        "WAPE % last week / model",
        "weeks out of stock last week / model",
        "units left over last week / model",
    ]
    rows = []
    for p in model["by_product"].values():
        habit, ordered = p["orders"]["last_week"], p["orders"]["levels"][str(n)]
        rows.append(
            [
                p["name"],
                units(p["units"]),
                f"{num(p['wape_last_week'])} / {num(p['wape'])}",
                f"{habit['stockout_weeks']} / {ordered['stockout_weeks']}",
                f"{units(habit['leftover'])} / {units(ordered['leftover'])}",
            ]
        )
    return markdown_table(head, rows)


def seed_table(results: list[dict[str, Any]]) -> str:
    head = ["seed", "WAPE %", "weeks at or below q90 %", "weeks at or below q95 %"]
    rows = [
        [str(r["seed"]), num(r["wape"]), num(r["coverage"]["q90"]), num(r["coverage"]["q95"])]
        for r in results
    ]
    return markdown_table(head, rows)


def export_table(e: dict[str, Any]) -> str:
    head = ["artifact", "trees", "model.json", "gzip", "showcase.json", "tree walk vs xgboost"]
    row = [
        e["name"],
        " / ".join(str(v) for v in e["trees"].values()),
        f"{e['size_kb']['model.json']:.0f} KB",
        f"{e['size_gzip_kb']['model.json']:.0f} KB",
        f"{e['size_kb']['showcase.json']:.0f} KB",
        f"max |Δ| {e['parity_max_abs_diff']:.1e}",
    ]
    return markdown_table(head, [row])


def data_line(d: dict[str, Any]) -> str:
    return (
        f"Data: {d['rows']:,} transaction rows, {d['sale_rows']:,} of them sales of a product, "
        f"{d['products']:,} products, {d['weeks']} full weeks ({d['first_week']} to "
        f"{d['last_week']}); {d['modelled']} products sold in at least "
        f"{100 * d['min_share']:.0f}% of the weeks before the backtest and are modelled."
    )


def block(
    every: list[dict[str, Any]], export: dict[str, Any] | None, data: dict[str, Any] | None = None
) -> str:
    results = [r for r in every if not r["name"].startswith(SEED_RUNS)]
    seeds = [r for r in every if r["name"] == MODEL or r["name"].startswith(SEED_RUNS)]
    r = results[0]
    first, last = r["weeks"]
    span = f"{r['products']} products × the weeks of {first} to {last}, {r['n']:,} product-weeks"
    shown = r["showcase"]["n"]
    parts = [data_line(data)] if data else []
    parts += [
        f"**Next week's forecast, rolling one week at a time** ({span})",
        accuracy_table(results),
        "**Ordering the forecast, all products** (share of weeks out of stock · units left over)",
        orders_table(results, None),
        f"**Ordering the forecast, the showcase products** ({shown} product-weeks)",
        orders_table(results, "showcase"),
        "**The showcase products, last week's sales against the model at 1 week in 10**",
        product_table(results, 10),
    ]
    if len(seeds) > 1:
        parts += [f"**Seed spread** ({MODEL}: the same config, other seeds)", seed_table(seeds)]
    if export:
        parts += ["**Browser artifact**", export_table(export)]
    return "\n\n".join(parts)


def inject(readme: Path, text: str) -> None:
    """Replace what is between the RESULTS markers, adding a Results section if there is none."""
    old = readme.read_text(encoding="utf-8")
    if BEGIN not in old:
        old = old.rstrip("\n") + f"\n\n## Results\n\n{BEGIN}\n{END}\n"
    start, end = old.index(BEGIN) + len(BEGIN), old.index(END)
    new = old[:start] + "\n" + text.strip() + "\n" + old[end:]
    readme.write_text(new, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    p = cli.parser(__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--artifact", type=Path, default=Path("artifacts/retail"))
    p.add_argument("--readme", type=Path, default=None)
    args = p.parse_args(argv)
    data = args.results / DATA
    text = block(
        load_results(args.results),
        load_export(args.artifact),
        read_json(data) if data.exists() else None,
    )
    print(text)
    if args.readme:
        inject(args.readme, text)


if __name__ == "__main__":
    main()
