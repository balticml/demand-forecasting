from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from demand_forecast.backtest import CUTOFF
from demand_forecast.baselines import BaselineConfig
from demand_forecast.runs import RunConfig, forecast_row, latest_runs, write_json
from demand_forecast.train import TrainConfig

CONFIGS = sorted(
    p for p in (Path(__file__).parents[1] / "configs").glob("*.yaml") if p.stem != "showcase"
)


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text("name: x\ncutoff: 2011-06-06\nn_estimators: 5\n", encoding="utf-8")
    return path


def test_config_overrides_are_parsed_as_yaml(config_file: Path) -> None:
    cfg = TrainConfig.load(config_file, ["n_estimators=2", "cutoff=2011-01-03", "products=2"])
    assert cfg.n_estimators == 2
    assert cfg.products == 2
    assert cfg.cutoff == date(2011, 1, 3)


def test_config_rejects_unknown_keys(config_file: Path) -> None:
    with pytest.raises(ValueError, match="unknown config key"):
        TrainConfig.load(config_file, ["nope=1"])


def test_config_rejects_an_override_without_a_value(config_file: Path) -> None:
    with pytest.raises(ValueError, match="key=value"):
        TrainConfig.load(config_file, ["n_estimators"])


def test_config_rejects_a_cutoff_that_is_not_a_date() -> None:
    with pytest.raises(TypeError, match="cutoff must be a date"):
        RunConfig(cutoff="June 6")  # type: ignore[arg-type]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_load_with_the_protocol_cutoff(path: Path) -> None:
    config = BaselineConfig if path.stem.startswith("baseline") else TrainConfig
    assert config.load(path).cutoff == CUTOFF


def test_start_records_the_config_in_the_run_directory(tmp_path: Path) -> None:
    cfg = RunConfig(name="probe", runs_dir=str(tmp_path))
    run_dir = cfg.start()
    assert run_dir.parent == tmp_path
    assert run_dir.name.endswith("-probe")
    recorded = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert recorded == cfg.to_dict()


def test_forecast_row_sorts_the_quantiles_and_clips_them_at_zero() -> None:
    row = forecast_row("85123A", date(2011, 6, 6), np.array([5.0, -1.0, 9.0, 7.0]))
    assert row == {
        "product": "85123A", "week": date(2011, 6, 6),
        "q50": 0.0, "q75": 5.0, "q90": 7.0, "q95": 9.0,
    }  # fmt: skip


def test_latest_runs_keep_the_newest_finished_run_of_each_name(tmp_path: Path) -> None:
    for run in ("20260101-000000-xgb", "20260102-000000-xgb", "20260101-000000-smoke"):
        write_json(tmp_path / run / "summary.json", {})
    (tmp_path / "20260103-000000-naive").mkdir()  # unfinished: no summary
    assert latest_runs(tmp_path) == {"xgb": tmp_path / "20260102-000000-xgb"}
