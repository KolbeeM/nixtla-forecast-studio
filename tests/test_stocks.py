"""Stock-price source. Yahoo is never called: a fake downloader stands in for it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "full_pipeline"))
import stock_data  # noqa: E402
from data_loading import DataError, prepare_series  # noqa: E402

HOLIDAYS = pd.to_datetime(["2024-01-01", "2024-07-04", "2024-12-25", "2025-01-01", "2025-07-04"])


class YFTickerMissingError(Exception):
    pass


class YFRateLimitError(Exception):
    pass


def fake_history(ticker, period, interval):
    """Looks like yfinance's Ticker.history: tz-aware index, OHLCV columns, trading days only."""
    if ticker == "NOPE":
        raise YFTickerMissingError("$NOPE: possibly delisted; no timezone found")
    if ticker == "SLOW":
        raise YFRateLimitError("Too Many Requests. Rate limited. Try after a while.")
    if interval == "1d":
        idx = pd.bdate_range("2024-01-02", "2025-12-31")
        idx = idx[~idx.isin(HOLIDAYS)]
    elif interval == "1wk":
        idx = pd.date_range("2023-01-02", "2025-12-29", freq="W-MON").append(pd.DatetimeIndex(["2025-12-31"]))
    else:
        idx = pd.date_range("2020-01-01", "2025-12-01", freq="MS").append(pd.DatetimeIndex(["2025-12-17"]))
    rng = np.random.default_rng(sum(map(ord, ticker)))
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(idx))))
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": rng.integers(1e6, 5e6, len(idx))},
                        index=idx.tz_localize("America/New_York"))


def test_parse_tickers():
    assert stock_data.parse_tickers(" aapl, msft;  aapl ^gspc btc-usd") == ["AAPL", "MSFT", "^GSPC", "BTC-USD"]
    for bad in ["", "AAPL, <script>", "A,B,C,D,E,F"]:
        with pytest.raises(DataError):
            stock_data.parse_tickers(bad)


def test_daily_prices_become_business_day_series():
    raw, warns = stock_data.fetch_prices(["AAPL", "MSFT"], "2y", "1d", history=fake_history)
    assert list(raw.columns) == ["Date", "Ticker", "Close"] and not warns
    p = prepare_series(raw, "Date", "Close", "Ticker", "interpolate", None)
    assert p.freq == "B" and p.n_series == 2
    assert any("market holidays" in n for n in p.notes)
    assert p.df["ds"].dt.weekday.max() < 5 and p.df["y"].notna().all()


def test_partial_weekly_and_monthly_bars_dropped():
    for interval, freq in [("1wk", "W-MON"), ("1mo", "MS")]:
        raw, warns = stock_data.fetch_prices(["AAPL"], "5y", interval, history=fake_history)
        assert any("partial bar" in w for w in warns)
        assert prepare_series(raw, "Date", "Close", None, "interpolate", None).freq == freq


def test_errors_are_readable():
    with pytest.raises(DataError, match="No prices found for NOPE"):
        stock_data.fetch_prices(["NOPE"], history=fake_history)
    with pytest.raises(DataError, match="limiting requests"):
        stock_data.fetch_prices(["SLOW"], history=fake_history)
    raw, warns = stock_data.fetch_prices(["AAPL", "NOPE"], history=fake_history)
    assert set(raw["Ticker"]) == {"AAPL"} and any("NOPE" in w for w in warns)


def test_app_stock_source_runs_backtest(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(stock_data, "_yahoo_history", fake_history)
    at = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=600)
    at.run()
    at.radio(key="source").set_value("Stock prices").run()
    at.text_input(key="tickers").set_value("AAPL, MSFT").run()
    assert not at.exception, at.exception
    assert at.selectbox(key="cfg.id_col").value == "Ticker"
    assert at.session_state["model.Naive"] and not at.session_state["model.SeasonalNaive"]
    at.number_input(key="cfg.nn_max_steps").set_value(50).run()
    next(b for b in at.button if "Run back-test" in b.label).click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    res = at.session_state["result"]["res"]
    assert res.benchmark == "Naive" and res.cv["unique_id"].nunique() == 2 and not res.errors
    print(res.leaderboard[["Model", "MASE", "vs benchmark"]].to_string())
    next(b for b in at.button if "Forecast the future" in b.label).click().run()
    assert not at.exception, at.exception
    chosen, fc, fitted, errors = at.session_state["future"]
    assert not errors and fc["ds"].dt.weekday.max() < 5


def test_bad_ticker_in_app_shows_error(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(stock_data, "_yahoo_history", fake_history)
    at = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=600)
    at.run()
    at.radio(key="source").set_value("Stock prices").run()
    at.text_input(key="tickers").set_value("NOPE").run()
    assert not at.exception, at.exception
    assert any("No prices found for NOPE" in e.value for e in at.sidebar.error)
