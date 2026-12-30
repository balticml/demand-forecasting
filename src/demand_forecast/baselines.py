"""Reference forecasters, refit every backtest week on the weeks before it.

    forecast-baseline --config configs/baseline-naive.yaml
    forecast-baseline --config configs/baseline-chronos-bolt-small.yaml --set products=5

Methods: `naive` (same as last week), `smoothing` (simple exponential smoothing, see
smoothing.py; alpha from the validation window), `chronos` (Chronos-Bolt zero-shot on the
whole history; `uv sync --extra chronos`). The two simple methods get their range the same
way: the median is the point forecast itself, each higher quantile adds that quantile of the
method's own one-week-ahead errors over the product's last ERROR_WEEKS weeks. Every run
writes `forecasts.parquet` and `summary.json` in the same layout as `forecast-train`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
import pandas as pd

from demand_forecast import cli, data, features, smoothing
from demand_forecast.backtest import QUANTILES, validation_start
from demand_forecast.runs import RunConfig, forecast_row, write_json

Method = Literal["naive", "smoothing", "chronos"]
# {product: units in the weeks before the target week} -> {product: quantiles, QUANTILES order}
Forecaster = Callable[[dict[str, list[float]]], dict[str, np.ndarray]]

MODEL_NAMES = {"naive": "same as last week", "smoothing": "exponential smoothing"}
ERROR_WEEKS = 52


@dataclass
class BaselineConfig(RunConfig):
    name: str = "naive"
    method: Method = "naive"
    model: str | None = None  # chronos: the Hugging Face model id
    context_weeks: int = 104  # chronos: history each forecast sees
    batch_size: int = 64  # chronos: products per forward pass

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.method not in get_args(Method):
            raise ValueError(f"unknown method {self.method!r}, expected one of {get_args(Method)}")
        if self.method == "chronos" and not self.model:
            raise ValueError("method chronos needs `model`, e.g. amazon/chronos-bolt-small")


def with_range(point: float, errors: list[float]) -> np.ndarray:
    """Quantiles: the point as the median, plus each higher quantile of the recent errors.

    np.quantile with its default linear interpolation; with no errors every quantile is the
    point.
    """
    recent = errors[-ERROR_WEEKS:]
    offsets = [float(np.quantile(recent, a)) if recent else 0.0 for a in QUANTILES[1:]]
    return np.array([point] + [point + o for o in offsets])


def naive(y: list[float]) -> np.ndarray:
    """Same as last week; the range from the product's week-to-week changes."""
    return with_range(y[-1], [y[t] - y[t - 1] for t in range(1, len(y))])


def smoothed(y: list[float], alpha: float) -> np.ndarray:
    """The smoothed level; the range from the smoothing's own past misses."""
    return with_range(smoothing.levels(y, alpha)[-1], smoothing.errors(y, alpha))


def per_product(forecast: Callable[[list[float]], np.ndarray]) -> Forecaster:
    """A forecaster that runs `forecast` on each product's history on its own."""

    def forecast_all(histories: dict[str, list[float]]) -> dict[str, np.ndarray]:
        return {code: forecast(y) for code, y in histories.items()}

    return forecast_all


class Chronos:
    """Chronos-Bolt zero-shot on the last `context_weeks`, on the GPU when there is one.

    Chronos-Bolt predicts the quantiles 0.1 to 0.9, so its 0.95 is its 0.9.
    """

    def __init__(self, model_id: str, context_weeks: int, batch_size: int) -> None:
        # imported here: torch and chronos come with the optional `chronos` extra
        import torch
        from chronos import BaseChronosPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=self.device,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        )
        self.context_weeks = context_weeks
        self.batch_size = batch_size
        self.params: int = sum(p.numel() for p in self.pipeline.model.parameters())
        self.levels = [min(q, max(self.pipeline.quantiles)) for q in QUANTILES]

    def __call__(self, histories: dict[str, list[float]]) -> dict[str, np.ndarray]:
        import torch

        codes = list(histories)
        out = {}
        for b in range(0, len(codes), self.batch_size):
            batch = codes[b : b + self.batch_size]
            context = [
                torch.tensor(histories[c][-self.context_weeks :], dtype=torch.float32)
                for c in batch
            ]
            with torch.no_grad():
                q, _ = self.pipeline.predict_quantiles(
                    context, prediction_length=1, quantile_levels=self.levels
                )
            for c, row in zip(batch, q.float().cpu().numpy(), strict=True):
                out[c] = row[0]
        return out


class Baseline(NamedTuple):
    """A ready forecaster and what the run summary records about it."""

    forecast: Forecaster
    model: str
    params: int | None = None  # parameter count, for the foundation model
    extra: dict[str, Any] | None = None


def prepare(cfg: BaselineConfig, sales: data.WeeklySales) -> Baseline:
    """The configured method, fitted on the validation window or loaded, ready to forecast."""
    match cfg.method:
        case "naive":
            return Baseline(per_product(naive), MODEL_NAMES[cfg.method])
        case "smoothing":
            first = validation_start(cfg.cutoff, cfg.validation_weeks)
            alpha, trials = smoothing.search(sales, first, cfg.cutoff)
            forecast = per_product(partial(smoothed, alpha=alpha))
            extra = {"smoothing": {"alpha": alpha}, "trials": trials}
            return Baseline(forecast, MODEL_NAMES[cfg.method], extra=extra)
        case "chronos":
            assert cfg.model is not None  # checked by BaselineConfig
            chronos = Chronos(cfg.model, cfg.context_weeks, cfg.batch_size)
            return Baseline(chronos, cfg.model, params=chronos.params)


def backtest_weeks(sales: data.WeeklySales, cutoff: date) -> list[date]:
    """The weeks from the cutoff to the end of the data, each forecast from the weeks before."""
    return [w for w in sales.weeks if w >= cutoff]


def run_baseline(cfg: BaselineConfig, run_dir: Path | None = None) -> Path:
    run_dir = cfg.start(run_dir)
    sales = data.load_sales(Path(cfg.data_dir), cfg.products)
    weeks = backtest_weeks(sales, cfg.cutoff)
    baseline = prepare(cfg, sales)  # before the clock starts: "seconds" is the time to forecast

    t0 = time.perf_counter()
    rows = []
    for week in weeks:
        forecasts = baseline.forecast(features.histories_at(sales, week))
        rows += [forecast_row(code, week, q) for code, q in forecasts.items()]
    seconds = round(time.perf_counter() - t0, 1)

    pd.DataFrame(rows).to_parquet(run_dir / "forecasts.parquet", index=False)
    summary = cfg.summary(
        model=baseline.model,
        kind="baseline",
        seconds=seconds,
        params=baseline.params,
        weeks=weeks,
        products=len(sales.units),
        **(baseline.extra or {}),
    )
    write_json(run_dir / "summary.json", summary)
    print(f"done: {len(rows)} forecasts in {seconds}s -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    cli.utf8_output()
    run_baseline(BaselineConfig.load(*cli.config_args(__doc__, argv)))


if __name__ == "__main__":
    main()
