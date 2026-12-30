"""Fit one gradient-boosting model per quantile on every product and every week before the cutoff.

    forecast-train --config configs/xgb.yaml
    forecast-train --config configs/smoke.yaml --set n_estimators=10

Targets are divided by the product's scale (see features.py), so one model serves all products.
Writes `runs/<timestamp>-<name>/` with `config.yaml`, `model_q50.json` ... `model_q95.json`,
`summary.json` (with the search and the calibration) and `forecasts.parquet`: the backtest
forecasts for every week from the cutoff on, in the format `forecast-eval` reads for every
method.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecast import cli, data, features, metrics
from demand_forecast.backtest import QUANTILES, quantile_key, validation_start
from demand_forecast.runs import RunConfig, forecast_row, write_json

Boosters = dict[float, xgb.Booster]
Rows = tuple[np.ndarray, np.ndarray]  # features and scaled targets
Calibration = dict[str, float]  # quantile key -> factor on its distance above the median
MIN_GAP = 1e-6  # floor on q - q50 when dividing by it


class Recipe(TypedDict):
    max_depth: int
    learning_rate: float
    rounds: int


class Trial(Recipe):
    val_pinball_50: float


@dataclass
class TrainConfig(RunConfig):
    name: str = "xgb"
    n_estimators: int = 2000  # upper bound when `search` is on; exact number otherwise
    max_depth: int = 3
    learning_rate: float = 0.05
    search: bool = True  # pick depth, rate and rounds on the validation window
    calibrate: bool = True  # fit the upper quantiles' calibration on the validation window
    early_stopping_rounds: int = 50
    grid_depths: list[int] = field(default_factory=lambda: [2, 3, 4])
    grid_rates: list[float] = field(default_factory=lambda: [0.03, 0.1])
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 20.0
    seed: int = 42

    def recipe(self) -> Recipe:
        """The recipe as configured, used when `search` is off."""
        return Recipe(
            max_depth=self.max_depth, learning_rate=self.learning_rate, rounds=self.n_estimators
        )


def dmatrix(x: np.ndarray, y: np.ndarray | None = None) -> xgb.DMatrix:
    return xgb.DMatrix(x, label=y, missing=np.nan, feature_names=list(features.FEATURE_NAMES))


def fit_quantile(
    train: Rows, q: float, cfg: TrainConfig, recipe: Recipe, validation: Rows | None = None
) -> xgb.Booster:
    """One quantile booster.

    With `validation`, trains up to `recipe["rounds"]` with early stopping on the validation
    pinball loss and keeps the best iteration.
    """
    params = {
        "objective": "reg:quantileerror",
        "quantile_alpha": q,
        "tree_method": "hist",
        "max_depth": recipe["max_depth"],
        "learning_rate": recipe["learning_rate"],
        "subsample": cfg.subsample,
        "colsample_bytree": cfg.colsample_bytree,
        "min_child_weight": cfg.min_child_weight,
        "seed": cfg.seed,
    }
    if validation is None:
        return xgb.train(params, dmatrix(*train), num_boost_round=recipe["rounds"])
    return xgb.train(
        params,
        dmatrix(*train),
        num_boost_round=recipe["rounds"],
        evals=[(dmatrix(*validation), "val")],
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose_eval=False,
    )


def fit_boosters(train: Rows, cfg: TrainConfig, recipe: Recipe) -> Boosters:
    return {q: fit_quantile(train, q, cfg, recipe) for q in QUANTILES}


def predict(boosters: Boosters, x: np.ndarray) -> np.ndarray:
    """(n, len(QUANTILES)) scaled predictions, sorted along each row."""
    pred = np.stack([boosters[q].predict(dmatrix(x)) for q in QUANTILES], axis=1)
    out: np.ndarray = np.sort(pred, axis=1)
    return out


def search(train: Rows, val: Rows, cfg: TrainConfig) -> tuple[Trial, list[Trial]]:
    """The best trial of the grid, and every trial.

    Depth and learning rate are chosen by the validation pinball loss of the median model,
    rounds by early stopping.
    """
    trials: list[Trial] = []
    for depth in cfg.grid_depths:
        for rate in cfg.grid_rates:
            recipe = Recipe(max_depth=depth, learning_rate=rate, rounds=cfg.n_estimators)
            booster = fit_quantile(train, 0.5, cfg, recipe, val)
            rounds = booster.best_iteration + 1
            pred = booster.predict(dmatrix(val[0]), iteration_range=(0, rounds))
            loss = float(metrics.pinball(val[1], pred, 0.5).mean())
            trials.append(
                Trial(
                    max_depth=depth,
                    learning_rate=rate,
                    rounds=rounds,
                    val_pinball_50=round(loss, 5),
                )
            )
    return min(trials, key=lambda t: t["val_pinball_50"]), trials


def calibration_factors(y: np.ndarray, pred: np.ndarray) -> Calibration:
    """Per quantile above the median, the factor k on its distance above the median.

    k makes the share of targets at or below the quantile equal to its level; `pred` holds
    sorted predictions in QUANTILES order; k < 1 lowers the quantile.
    """
    out = {}
    for j, q in enumerate(QUANTILES[1:], 1):
        gap = np.maximum(pred[:, j] - pred[:, 0], MIN_GAP)
        need = (y - pred[:, 0]) / gap
        out[quantile_key(q)] = round(float(np.quantile(need, q)), 4)
    return out


def calibrate(pred: np.ndarray, factors: Calibration | None) -> np.ndarray:
    """`pred` with each upper quantile moved to median + k * (quantile - median)."""
    if not factors:
        return pred
    out = pred.copy()
    for j, q in enumerate(QUANTILES[1:], 1):
        out[:, j] = pred[:, 0] + factors[quantile_key(q)] * (pred[:, j] - pred[:, 0])
    return out


def choose(
    cfg: TrainConfig, sales: data.WeeklySales
) -> tuple[Recipe, list[Trial], Calibration | None, dict[str, Any]]:
    """The recipe, the trials, the calibration and the validation scores.

    Boosters fit on the weeks before the validation window are scored on it; they are
    discarded afterwards.
    """
    first = validation_start(cfg.cutoff, cfg.validation_weeks)
    last_train, last_val = first - timedelta(weeks=1), cfg.cutoff - timedelta(weeks=1)
    x, y, _, _ = features.feature_rows(sales, sales.weeks[0], last_train)
    xv, yv, _, _ = features.feature_rows(sales, first, last_val)
    chosen: Recipe = cfg.recipe()
    trials: list[Trial] = []
    if cfg.search:
        best, trials = search((x, y), (xv, yv), cfg)
        chosen = Recipe(
            max_depth=best["max_depth"], learning_rate=best["learning_rate"], rounds=best["rounds"]
        )
    pred = predict(fit_boosters((x, y), cfg, chosen), xv)
    factors = calibration_factors(yv, pred) if cfg.calibrate else None
    after = calibrate(pred, factors)
    validation = {
        "n_train": len(y),
        "n_val": len(yv),
        "coverage_before": {
            quantile_key(q): round(metrics.coverage(yv, pred[:, j]), 1)
            for j, q in enumerate(QUANTILES)
        },
        "coverage_after": {
            quantile_key(q): round(metrics.coverage(yv, after[:, j]), 1)
            for j, q in enumerate(QUANTILES)
        },
    }
    return chosen, trials, factors, validation


def booster_path(run_dir: Path, q: float) -> Path:
    return run_dir / f"model_{quantile_key(q)}.json"


def load_boosters(run_dir: Path) -> Boosters:
    out = {}
    for q in QUANTILES:
        booster = xgb.Booster()
        booster.load_model(str(booster_path(run_dir, q)))
        out[q] = booster
    return out


def importance(booster: xgb.Booster, top: int = 10) -> dict[str, float]:
    """The `top` features by share of the total gain."""
    # xgboost returns a list per feature only for multi-output models, never for these
    score = booster.get_score(importance_type="gain")
    gain = {k: v for k, v in score.items() if isinstance(v, float)}
    total = sum(gain.values())
    ranked = sorted(gain.items(), key=lambda kv: -kv[1])[:top]
    return {k: round(v / total, 4) for k, v in ranked}


def run(cfg: TrainConfig, run_dir: Path | None = None) -> Path:
    run_dir = cfg.start(run_dir)
    sales = data.load_sales(Path(cfg.data_dir), cfg.products)

    t0 = time.perf_counter()
    chosen, trials, factors, validation = choose(cfg, sales)
    search_seconds = time.perf_counter() - t0

    # the final boosters: the chosen recipe refit on every week before the cutoff
    t0 = time.perf_counter()
    x, y, _, _ = features.feature_rows(sales, sales.weeks[0], cfg.cutoff - timedelta(weeks=1))
    boosters = fit_boosters((x, y), cfg, chosen)
    fit_seconds = time.perf_counter() - t0
    for q, booster in boosters.items():
        booster.save_model(str(booster_path(run_dir, q)))

    xb, _, keys, scales = features.feature_rows(sales, cfg.cutoff, sales.weeks[-1])
    pred = calibrate(predict(boosters, xb), factors) * scales[:, None]
    rows = [forecast_row(code, week, q) for (code, week), q in zip(keys, pred, strict=True)]
    pd.DataFrame(rows).to_parquet(run_dir / "forecasts.parquet", index=False)

    weeks = sorted({week for _, week in keys})
    summary = cfg.summary(
        model="xgboost quantile",
        kind="model",
        seconds=round(fit_seconds, 1),  # the final fit of the four boosters
        params=None,
        weeks=weeks,
        products=len(sales.units),
        data_end=sales.weeks[-1].isoformat(),
        n_rows=len(y),
        n_features=len(features.FEATURE_NAMES),
        search_seconds=round(search_seconds, 1),
        chosen=chosen,
        trials=trials,
        calibration=factors,
        validation=validation,
        importance_gain=importance(boosters[0.5]),
    )
    write_json(run_dir / "summary.json", summary)
    print(f"done: fit {fit_seconds:.0f}s, {len(rows)} backtest forecasts -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    run(TrainConfig.load(*cli.config_args(__doc__, argv)))


if __name__ == "__main__":
    main()
