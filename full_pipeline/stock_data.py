"""
stock_data.py
Download stock (or index, ETF, crypto) prices from Yahoo Finance with the ``yfinance`` package
and return them in the same "raw CSV" shape the rest of the app reads: a date column, a ticker
column and a price column. ``data_loading.prepare_series`` then turns that into Nixtla's
[unique_id, ds, y] format like any uploaded file.

Notes on the data:
- Prices are adjusted for splits and dividends (``auto_adjust=True``), so a 4-for-1 split
  does not look like a 75% crash.
- Daily bars exist only on trading days. The frequency is detected as business days ("B");
  the few market holidays are added as missing dates and filled like any other gap.
- Weekly and monthly bars: Yahoo sometimes adds a partial bar for the current week or month
  with an off-calendar date. Those rows are dropped so the calendar stays regular.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

import pandas as pd

from data_loading import DataError

INTERVALS = {"Daily": "1d", "Weekly": "1wk", "Monthly": "1mo"}
PERIODS = {"6 months": "6mo", "1 year": "1y", "2 years": "2y", "5 years": "5y", "10 years": "10y",
           "All available": "max"}
FIELDS = ["Close", "Open", "High", "Low", "Volume"]
MAX_TICKERS = 5
_TICKER = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")

EXAMPLES = "AAPL, MSFT, SPY, ^GSPC (S&P 500 index), BTC-USD"


def parse_tickers(text: str) -> List[str]:
    """'aapl, msft' -> ['AAPL', 'MSFT'], with readable errors for anything that is not a symbol."""
    parts = [p.strip().upper() for p in re.split(r"[,\s;]+", text or "") if p.strip()]
    if not parts:
        raise DataError(f"Type at least one ticker symbol, for example {EXAMPLES}.")
    bad = [p for p in parts if not _TICKER.match(p)]
    if bad:
        raise DataError(f"{', '.join(bad)} does not look like a ticker symbol. Symbols are letters, digits and "
                        f". - ^ =, for example {EXAMPLES}.")
    unique = list(dict.fromkeys(parts))
    if len(unique) > MAX_TICKERS:
        raise DataError(f"Up to {MAX_TICKERS} tickers at a time (got {len(unique)}). Networks and the back-test "
                        "get slow with more.")
    return unique


def _yahoo_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """The one call to Yahoo. Kept separate so tests can replace it."""
    try:
        import yfinance as yf
    except ImportError as e:
        raise DataError("The 'yfinance' package is not installed (pip install yfinance).") from e
    return yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True, raise_errors=True)


def _friendly(ticker: str, err: Exception) -> str:
    name = type(err).__name__
    text = str(err)
    if "RateLimit" in name or "Too Many Requests" in text or "429" in text:
        return ("Yahoo Finance is limiting requests right now (this happens on shared hosts such as "
                "Streamlit Cloud). Wait a minute and try again, or download the prices as a CSV and use "
                "Upload CSV.")
    if "TickerMissing" in name or "PricesMissing" in name or "delisted" in text or "No data found" in text:
        return f"No prices found for {ticker}. Check the symbol (examples: {EXAMPLES})."
    if any(k in name for k in ("Connection", "Timeout", "SSL", "Proxy")) or "resolve" in text.lower():
        return "Could not reach Yahoo Finance (network problem). Try again, or upload a CSV of prices instead."
    return f"Could not download {ticker}: {text[:200] or name}"


def _regular_bars(df: pd.DataFrame, interval: str) -> Tuple[pd.DataFrame, int]:
    """Drop partial weekly/monthly bars dated off the usual calendar. Returns (frame, rows dropped)."""
    if df.empty or interval == "1d":
        return df, 0
    d = df["Date"]
    keep = d.dt.day == 1 if interval == "1mo" else d.dt.weekday == d.dt.weekday.mode().iloc[0]
    return df[keep], int((~keep).sum())


def fetch_prices(tickers: List[str], period: str = "2y", interval: str = "1d", field: str = "Close",
                 history: Optional[Callable[[str, str, str], pd.DataFrame]] = None
                 ) -> Tuple[pd.DataFrame, List[str]]:
    """Download prices for each ticker.

    Returns (frame with columns Date, Ticker, <field>; list of warnings). Tickers that fail are
    skipped with a warning; if all of them fail, DataError carries the first reason.
    """
    if field not in FIELDS:
        raise DataError(f"Unknown price field {field!r}. Choose one of {', '.join(FIELDS)}.")
    if interval not in INTERVALS.values():
        raise DataError(f"Unknown bar size {interval!r}.")
    history = history or _yahoo_history
    frames, warnings, errors = [], [], []
    for t in tickers:
        try:
            raw = history(t, period, interval)
        except DataError:
            raise
        except Exception as e:  # yfinance raises many types; each becomes one readable sentence
            errors.append(_friendly(t, e))
            continue
        if raw is None or raw.empty or field not in raw.columns:
            errors.append(f"No prices found for {t}. Check the symbol (examples: {EXAMPLES}).")
            continue
        idx = pd.DatetimeIndex(raw.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        part = pd.DataFrame({"Date": idx.normalize(), "Ticker": t, field: raw[field].to_numpy()})
        part = part.dropna(subset=[field]).drop_duplicates("Date", keep="last")
        part, dropped = _regular_bars(part, interval)
        if dropped:
            warnings.append(f"{t}: dropped {dropped} partial bar(s) for the current period.")
        if len(part) == 0:
            errors.append(f"No complete bars for {t} in this period.")
            continue
        frames.append(part)
    if not frames:
        raise DataError(errors[0] if len(errors) == 1 else " ".join(dict.fromkeys(errors)))
    warnings = errors + warnings  # partial failure: say which tickers are missing
    out = pd.concat(frames, ignore_index=True).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return out, warnings
