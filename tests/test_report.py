from pathlib import Path
from typing import Any

import pytest

from demand_forecast.report import BEGIN, END, inject, load_results, main
from demand_forecast.runs import write_json


def orders(out: int, left: float) -> dict[str, Any]:
    return {"weeks": 52, "stockout_weeks": out, "leftover": left}


def scored(wape: float, out: int, left: float) -> dict[str, Any]:
    levels = {n: orders(out, left) for n in ("2", "4", "10", "20")}
    return {
        "n": 52,
        "units": 1234.0,
        "wape": wape,
        "wape_last_week": 70.0,
        "coverage": {"q50": 50.0, "q75": 75.0, "q90": 90.0, "q95": 95.0},
        "pinball": {"q50": 0.5, "q75": 0.4, "q90": 0.3, "q95": 0.2},
        "orders": {"levels": levels, "last_week": orders(26, 900.0)},
    }


def result(name: str, model: str, wape: float) -> dict[str, Any]:
    return {
        "run": f"20261107-000000-{name}",
        "name": name,
        "model": model,
        "seconds": 3.6,
        "weeks": ["2011-06-06", "2011-11-28"],
        "products": 2,
        **scored(wape, 5, 1500.0),
        "showcase": scored(wape, 5, 1500.0),
        "by_product": {
            "85123A": {"name": "White Hanging Heart T-Light Holder", **scored(wape, 3, 800.0)}
        },
    }


@pytest.fixture
def results(tmp_path: Path) -> Path:
    write_json(tmp_path / "xgb.json", result("xgb", "xgboost quantile", 55.5))
    write_json(tmp_path / "naive.json", result("naive", "same as last week", 70.0))
    return tmp_path


def test_results_come_in_the_fixed_method_order(results: Path) -> None:
    assert [r["name"] for r in load_results(results)] == ["naive", "xgb"]


def test_results_scoring_different_weeks_are_refused(results: Path) -> None:
    other = result("smoothing", "exponential smoothing", 60.0) | {"n": 51}
    write_json(results / "smoothing.json", other)
    with pytest.raises(ValueError, match="different product-weeks"):
        load_results(results)


def test_the_block_reports_accuracy_orders_and_products(
    results: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["--results", str(results), "--artifact", str(tmp_path / "none")])
    out = capsys.readouterr().out
    assert "| xgboost quantile | 55.5 | -14.5 | 50.0 / 75.0 / 90.0 / 95.0 |" in out
    assert "| last week's sales | 50.0% · 900 | 50.0% · 900 |" in out
    assert "| xgboost quantile | 9.6% · 1,500 |" in out
    assert (
        "| White Hanging Heart T-Light Holder | 1,234 | 70.0 / 55.5 | 26 / 3 | 900 / 800 |" in out
    )
    assert "Browser artifact" not in out


def test_inject_adds_a_results_section_then_replaces_only_its_content(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# x\n\nintro\n", encoding="utf-8")
    inject(readme, "BLOCK")
    assert (
        readme.read_text(encoding="utf-8")
        == f"# x\n\nintro\n\n## Results\n\n{BEGIN}\nBLOCK\n{END}\n"
    )
    inject(readme, "NEW")
    assert (
        readme.read_text(encoding="utf-8") == f"# x\n\nintro\n\n## Results\n\n{BEGIN}\nNEW\n{END}\n"
    )
