"""Export a run for the browser: trees as plain JSON, the showcase products, parity cases.

    forecast-export --run runs/<timestamp>-xgb --out artifacts/retail

`model.json` holds the four quantile boosters as node arrays a page can walk without any
library, the calibration and the feature settings. `showcase.json` holds each showcase
product's weekly units. `fixtures.json` is what a JavaScript port must reproduce: random cases
for `features.py` and the tree walk, and the run's backtest of the showcase products with the
order simulation `forecast-eval` wrote to `results/`, so the run must be evaluated first.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecast import cli, data, features
from demand_forecast.backtest import QUANTILES, quantile_key
from demand_forecast.evaluate import RESULTS_DIR
from demand_forecast.runs import read_json, write_json
from demand_forecast.train import Boosters, dmatrix, load_boosters

FORMAT_VERSION = "3.0.0"  # of model.json, showcase.json and fixtures.json
FIXTURE_SEED = 0
FIXTURE_CASES = 200
MAX_TREE_WALK_ERROR = 1e-4  # the export fails when the JSON trees disagree with xgboost by more


class Tree(TypedDict):
    """One tree as parallel node arrays; node i is a leaf when `split[i]` is -1."""

    split: list[int]  # feature index
    thr: list[float]  # go to `yes` when the feature is below the threshold, else `no`
    yes: list[int]
    no: list[int]
    missing: list[int]  # where a missing feature goes
    leaf: list[float]


def booster_to_trees(booster: xgb.Booster) -> tuple[float, list[Tree]]:
    """(base_score, trees) from the xgboost JSON model.

    A node is a leaf when it has no left child; its value then sits in `split_conditions`.
    """
    raw = json.loads(booster.save_raw("json"))
    base = float(raw["learner"]["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        left, right = t["left_children"], t["right_children"]
        cond, idx, default_left = t["split_conditions"], t["split_indices"], t["default_left"]
        n = len(left)
        trees.append(
            Tree(
                split=[-1 if left[i] == -1 else int(idx[i]) for i in range(n)],
                thr=[0.0 if left[i] == -1 else float(np.float32(cond[i])) for i in range(n)],
                yes=[int(v) for v in left],
                no=[int(v) for v in right],
                missing=[int(left[i] if default_left[i] else right[i]) for i in range(n)],
                leaf=[float(np.float32(cond[i])) if left[i] == -1 else 0.0 for i in range(n)],
            )
        )
    return base, trees


def predict_trees(base: float, trees: list[Tree], x: np.ndarray) -> np.ndarray:
    """Reference tree walk, the one a browser port does."""
    out = np.full(len(x), base, dtype=np.float64)
    for r, row in enumerate(x):
        for t in trees:
            i = 0
            while t["split"][i] != -1:
                v = row[t["split"][i]]
                if math.isnan(v):
                    i = t["missing"][i]
                else:
                    i = t["yes"][i] if v < t["thr"][i] else t["no"][i]
            out[r] += t["leaf"][i]
    return out


def nan_to_none(v: float) -> float | None:
    """JSON has no NaN; a missing feature is written as null."""
    return None if math.isnan(v) else v


def write_compact(path: Path, obj: Any) -> str:
    """The smallest JSON text, for the files the browser loads; returns the text."""
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return text


def model_bundle(summary: dict[str, Any], boosters: Boosters) -> dict[str, Any]:
    """model.json: the trees of every quantile and what a page needs around them."""
    trees = {str(q): booster_to_trees(boosters[q]) for q in QUANTILES}
    return {
        "version": FORMAT_VERSION,
        "features": list(features.FEATURE_NAMES),
        "quantiles": list(QUANTILES),
        "base_score": {q: base for q, (base, _) in trees.items()},
        "trees": {q: t for q, (_, t) in trees.items()},
        "calibration": summary["calibration"],
        "scale_weeks": features.SCALE_WEEKS,
        "pre_christmas": features.PRE_CHRISTMAS,
        "data_end": summary["data_end"],
    }


def showcase_bundle(sales: data.WeeklySales, showcase: list[data.Showcase]) -> dict[str, Any]:
    """showcase.json: the showcase products in menu order, each with its weekly units."""
    return {
        "version": FORMAT_VERSION,
        "first_week": sales.weeks[0].isoformat(),
        "products": [
            {"code": p.code, "name": p.name, "units": [round(v) for v in sales.units[p.code]]}
            for p in showcase
        ],
    }


def backtest_cases(
    run_dir: Path, result: dict[str, Any], showcase: list[data.Showcase]
) -> dict[str, Any]:
    """Per showcase product, the run's backtest forecasts and the evaluator's order simulation.

    `result` is the run's evaluation, as `forecast-eval` writes it.
    """
    f = pd.read_parquet(run_dir / "forecasts.parquet").sort_values("week")
    products = {}
    for p in showcase:
        rows = f[f["product"] == p.code]
        products[p.code] = {
            "forecasts": {
                quantile_key(q): [float(v) for v in rows[quantile_key(q)]] for q in QUANTILES
            },
            "orders": result["by_product"][p.code]["orders"],
        }
    return {"weeks": sorted(str(w) for w in f["week"].unique()), "products": products}


def fixture_cases(
    sales: data.WeeklySales, boosters: Boosters, n: int, rng: random.Random
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Random (product, week) cases: history, features and every quantile booster's output."""
    cases: list[dict[str, Any]] = []
    rows: list[list[float]] = []
    codes = sorted(sales.units)
    while len(cases) < n:
        code = rng.choice(codes)
        t = rng.randrange(features.SCALE_WEEKS, len(sales.weeks))
        y = sales.units[code][:t]
        feats = features.features_for(y, sales.weeks[t])
        rows.append(feats)
        cases.append(
            {
                "y": y,
                "week": sales.weeks[t].isoformat(),
                "scale": features.scale_of(y),
                "features": [nan_to_none(float(np.float32(v))) for v in feats],
            }
        )
    x = np.asarray(rows, dtype=np.float32)
    for q in QUANTILES:
        for case, v in zip(cases, boosters[q].predict(dmatrix(x)), strict=True):
            case[quantile_key(q)] = float(v)
    return cases, x


def tree_walk_error(model: dict[str, Any], x: np.ndarray, boosters: Boosters) -> float:
    """Largest gap between the exported trees, walked in Python, and xgboost."""
    return max(
        float(
            np.abs(
                predict_trees(model["base_score"][str(q)], model["trees"][str(q)], x)
                - boosters[q].predict(dmatrix(x))
            ).max()
        )
        for q in QUANTILES
    )


def export(
    run_dir: Path,
    out_dir: Path,
    data_dir: Path = data.DEFAULT_DIR,
    results_dir: Path = RESULTS_DIR,
    showcase: list[data.Showcase] | None = None,
) -> dict[str, Any]:
    """Write model.json, showcase.json and fixtures.json to `out_dir`; return the stats.

    The stats are also written to `export.json`. `results_dir` must hold the run's evaluation.
    """
    summary = read_json(run_dir / "summary.json")
    boosters = load_boosters(run_dir)
    sales = data.load_sales(data_dir)
    showcase = data.load_showcase() if showcase is None else showcase
    missing = {p.code for p in showcase} - set(sales.units)
    if missing:
        raise ValueError(f"showcase products not modelled: {sorted(missing)}")
    scored = results_dir / f"{summary['name']}.json"
    if not scored.exists() or read_json(scored)["run"] != run_dir.name:
        raise ValueError(f"{scored} does not score {run_dir.name}; run `forecast-eval` first")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = model_bundle(summary, boosters)
    cases, x = fixture_cases(sales, boosters, FIXTURE_CASES, random.Random(FIXTURE_SEED))
    error = tree_walk_error(model, x, boosters)
    if error > MAX_TREE_WALK_ERROR:
        raise RuntimeError(f"tree walk disagrees with xgboost by {error}")
    model_text = write_compact(out_dir / "model.json", model)
    write_compact(out_dir / "showcase.json", showcase_bundle(sales, showcase))
    backtest = backtest_cases(run_dir, read_json(scored), showcase)
    write_json(out_dir / "fixtures.json", {"cases": cases, "backtest": backtest})

    stats = {
        "run": run_dir.name,
        "version": FORMAT_VERSION,
        "trees": {q: len(t) for q, t in model["trees"].items()},
        "parity_max_abs_diff": error,
        "size_kb": {
            name: round((out_dir / name).stat().st_size / 1024, 1)
            for name in ("model.json", "showcase.json")
        },
        "size_gzip_kb": {
            "model.json": round(len(gzip.compress(model_text.encode("utf-8"))) / 1024, 1)
        },
    }
    write_json(out_dir / "export.json", stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    p = cli.parser(__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=data.DEFAULT_DIR)
    p.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)
    print(json.dumps(export(args.run, args.out, args.data_dir, args.results), indent=1))


if __name__ == "__main__":
    main()
