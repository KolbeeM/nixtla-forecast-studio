"""Fast unit tests for the non-UI modules (run: python -m pytest tests -q)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "full_pipeline"))
import codegen  # noqa: E402
import eda  # noqa: E402
import evaluation as ev  # noqa: E402
from config import RunConfig  # noqa: E402
from data_loading import DataError, infer_frequency, prepare_series, read_csv_safely  # noqa: E402


def test_metrics_known_values():
    m = ev.point_metrics(np.array([100, 200]), np.array([110, 180]), scale=10)
    assert m["MAE"] == pytest.approx(15)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["MAPE"] == pytest.approx((10 + 10) / 2)
    assert m["MASE"] == pytest.approx(1.5)


def test_mape_skips_zero_actuals():
    assert ev.point_metrics(np.array([0, 100]), np.array([5, 90]))["MAPE"] == pytest.approx(10)


def test_leaderboard_ranks_and_benchmark():
    wm = pd.DataFrame({"model": ["A", "B", "A", "B"], "unique_id": "s", "cutoff": [1, 1, 2, 2],
                       "MAE": [1, 2, 1, 4], "RMSE": 1, "MAPE": 1, "sMAPE": 1, "MASE": [0.5, 1, 0.5, 2]})
    lb = ev.leaderboard(wm, "MASE", benchmark="B")
    assert list(lb["Model"]) == ["A", "B"]
    assert lb.loc[0, "vs benchmark"] == pytest.approx((1 - 0.5 / 1.5) * 100)
    assert lb.loc[0, "Wins"] == 2


def test_config_roundtrip_and_validation():
    cfg = RunConfig(h=6, models=["AutoARIMA", "NHITS"], arima_order=(2, 1, 0))
    back, warns = RunConfig.from_json(cfg.to_json())
    assert back == cfg and not warns
    bad, warns = RunConfig.from_json('{"config": {"h": -3, "models": ["AutoARIMA", "Nope"], "x": 1}}')
    assert bad.h == RunConfig().h and bad.models == ["AutoARIMA"] and len(warns) == 3
    with pytest.raises(ValueError):
        RunConfig.from_json("not json")


@pytest.mark.parametrize("kind", ["log", "boxcox"])
def test_transform_roundtrip(kind):
    y = np.array([1.0, 5.0, 10.0, 50.0, 120.0])
    lam = eda.boxcox_lambda(y) if kind == "boxcox" else None
    assert np.allclose(eda.invert_transform(eda.apply_transform(y, kind, lam), kind, lam), y)


def test_frequency_inference():
    assert infer_frequency(pd.Series(pd.date_range("2020-01-01", periods=30, freq="MS"))) == "MS"
    assert infer_frequency(pd.Series(pd.date_range("2020-01-31", periods=30, freq="ME"))) == "ME"
    assert infer_frequency(pd.Series(pd.date_range("2020-01-05", periods=30, freq="W-SUN"))) == "W-SUN"


def test_constant_target_rejected():
    raw = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=30, freq="D"), "v": 5.0})
    with pytest.raises(DataError, match="constant"):
        prepare_series(raw, "d", "v")


def test_excel_bytes_rejected():
    with pytest.raises(DataError):
        read_csv_safely(b"PK\x03\x04\x00\x00binary\x00junk")


def test_generated_code_runs(tmp_path):
    csv = tmp_path / "air.csv"
    pd.read_csv(ROOT / "data" / "airpassengers.csv").to_csv(csv, index=False)
    cfg = RunConfig(date_col="Month", target_col="Passengers", models=["SeasonalNaive", "AutoETS", "LightGBM"],
                    h=12, n_windows=2, step_size=12)
    script = tmp_path / "run.py"
    script.write_text(codegen.generate_script(cfg, "MS", 12, 24, str(csv)))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "AutoETS" in out.stdout
