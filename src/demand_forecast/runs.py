"""Run directories and the files every method writes into them.

A run is `<runs_dir>/<timestamp>-<name>/` with `config.yaml`, `summary.json` (the same head for
every method, see `RunConfig.summary`) and `forecasts.parquet` (`forecast_row`: one row per
product and backtest week), which is all `forecast-eval` needs to score any method.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import yaml

from demand_forecast.backtest import CUTOFF, QUANTILES, VALIDATION_WEEKS, quantile_key

SMOKE_PREFIX = "smoke"  # runs named smoke* check the pipeline and are never exported


@dataclass
class RunConfig:
    """Fields every run shares; `forecast-train` and `forecast-baseline` extend it."""

    name: str = "run"
    cutoff: date = CUTOFF  # the first backtest week; fitting sees only the weeks before it
    validation_weeks: int = VALIDATION_WEEKS  # the weeks before the cutoff that choose recipes
    products: int | None = None  # keep only the first n products (smoke runs)
    data_dir: str = "data"
    runs_dir: str = "runs"

    def __post_init__(self) -> None:
        if not isinstance(self.cutoff, date):
            raise TypeError(f"cutoff must be a date such as 2011-06-06, got {self.cutoff!r}")

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | None = None) -> Self:
        """A YAML file plus `key=value` overrides (YAML-typed); unknown keys are an error."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for item in overrides or []:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"override must look like key=value, got {item!r}")
            raw[key.strip()] = yaml.safe_load(value)
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown config key(s): {unknown}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "cutoff": self.cutoff.isoformat()}

    def start(self, run_dir: Path | None = None) -> Path:
        """Create `<runs_dir>/<timestamp>-<name>/` unless given one, and record the config."""
        if run_dir is None:
            run_dir = Path(self.runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.name}"
            run_dir.mkdir(parents=True, exist_ok=False)
        config = yaml.safe_dump(self.to_dict())
        (run_dir / "config.yaml").write_text(config, encoding="utf-8", newline="\n")
        return run_dir

    def summary(  # noqa: PLR0913 (one keyword per field of the summary head)
        self,
        *,
        model: str,
        kind: Literal["model", "baseline"],
        seconds: float,
        params: int | None,
        weeks: list[date],
        products: int,
        **extra: Any,
    ) -> dict[str, Any]:
        """`summary.json`: the same head for every method, then `extra`."""
        return {
            "name": self.name,
            "model": model,
            "kind": kind,
            "seconds": seconds,
            "params": params,
            "cutoff": self.cutoff.isoformat(),
            "weeks": [w.isoformat() for w in weeks],
            "products": products,
            **extra,
        }


def tidy(q: np.ndarray) -> np.ndarray:
    """Quantiles in QUANTILES order, never negative and never crossing."""
    out: np.ndarray = np.sort(np.clip(np.asarray(q, dtype=float), 0.0, None))
    return out


def forecast_row(product: str, week: date, q: np.ndarray) -> dict[str, Any]:
    """A `forecasts.parquet` row: the forecast of `product` for `week`, one column per quantile."""
    return {
        "product": product,
        "week": week,
        **{quantile_key(a): float(v) for a, v in zip(QUANTILES, tidy(q), strict=True)},
    }


def latest_runs(runs_dir: Path) -> dict[str, Path]:
    """{run name: its latest directory} over the finished runs; smoke runs are skipped."""
    out: dict[str, Path] = {}
    for run_dir in sorted(Path(runs_dir).glob("*/")):
        name = run_dir.name.split("-", 2)[-1]
        if name.startswith(SMOKE_PREFIX) or not (run_dir / "summary.json").exists():
            continue
        if name in out:
            print(f"warning: several runs named {name}; using {run_dir.name}")
        out[name] = run_dir
    return out


def write_json(path: str | Path, obj: Any) -> None:
    """Indented UTF-8 JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
