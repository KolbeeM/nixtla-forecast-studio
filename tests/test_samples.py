"""Every sample dataset runs end to end with defaults like the app's (run: python -m pytest tests -q)."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "full_pipeline"))
import backtest  # noqa: E402
from config import RunConfig  # noqa: E402
from data_loading import check_backtest_feasible, prepare_series  # noqa: E402
from sample_data import DATASETS, get_sample_data  # noqa: E402


@pytest.mark.parametrize("name", list(DATASETS))
def test_sample(name):
    df, meta = get_sample_data(name)
    p = prepare_series(df, "ds", "y", meta.get("id_col"))
    s = p.season_length
    h = s if 2 <= s <= 52 else 12
    n = p.min_series_length
    while backtest.min_train_size(s) + h > n:
        h //= 2
    windows = 3
    while windows > 1 and backtest.min_train_size(s) + h * windows > n:
        windows -= 1
    check_backtest_feasible(p.df, h, windows, h, backtest.min_train_size(s))
    cfg = RunConfig(h=h, n_windows=windows, step_size=h, nn_max_steps=50,
                    models=["SeasonalNaive", "AutoARIMA", "AutoETS", "LightGBM", "NHITS"],
                    ml_lags=[1, 2, 3] + ([s] if s < n // 3 else []), ml_rolling_window=min(max(3, s), n // 6))
    res = backtest.run_backtest(p.df, cfg, s, p.freq)
    assert not res.errors, res.errors
    assert len(res.leaderboard) == 5
    assert res.cv["unique_id"].nunique() == p.n_series
    fc, fitted, err = backtest.run_final_forecast(p.df, cfg, s, p.freq, ["AutoETS", "LightGBM", "NHITS"])
    assert not err, err
    assert len(fc) == h * p.n_series
