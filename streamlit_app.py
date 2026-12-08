"""
Nixtla Forecast Studio: the Streamlit user interface.

This file only lays out the screens and calls the modules in full_pipeline/:
    data_loading   read and clean the CSV          eda          decomposition, ACF, tests
    backtest       run the three libraries          evaluation   metrics and leaderboard
    plots          Plotly charts                    config       save / load settings
    narrative      plain-language summary           codegen      "show me the code"
    df_statsforecast / df_mlforecast / df_neuralforecast   the course template modules, extended

Run:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "full_pipeline"))

import backtest  # noqa: E402
import codegen  # noqa: E402
import eda  # noqa: E402
import evaluation as ev  # noqa: E402
import narrative  # noqa: E402
import plots  # noqa: E402
import stock_data  # noqa: E402
from config import RANK_METRICS, SCALERS, RunConfig  # noqa: E402
from data_loading import (  # noqa: E402
    FREQUENCY_CHOICES, MISSING_METHODS, DataError, check_backtest_feasible, detect_date_columns,
    detect_id_columns, detect_numeric_columns, filter_last_n, prepare_series, read_csv_safely,
    season_length_for,
)
from model_registry import CATALOG, LIBRARIES, ML, NEURAL, STATS, models_for  # noqa: E402
from sample_data import DATASETS, get_sample_data  # noqa: E402

st.set_page_config(page_title="Nixtla Forecast Studio", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

K = "cfg."   # prefix of every widget key that maps to a RunConfig field
DATA_DIR = Path(__file__).parent / "data"


# =============================================================================
# Session state and configuration
# =============================================================================
def init_state() -> None:
    defaults = {"result": None, "future": None, "seeds": None, "ai_text": None, "data_sig": None,
                "config_warnings": [], "loaded_config": None}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    base = RunConfig()
    for f, v in base.__dict__.items():
        st.session_state.setdefault(K + f, v)
    for m in CATALOG:
        st.session_state.setdefault(f"model.{m}", m in base.models)
    for key, v in zip(("arima_p", "arima_d", "arima_q", "arima_P", "arima_D", "arima_Q"),
                      (*base.arima_order, *base.arima_seasonal_order)):
        st.session_state.setdefault(key, int(v))


def clamp(key: str, lo, hi) -> None:
    """Keep a stored widget value inside the range the widget will allow (data may have changed)."""
    v = st.session_state.get(key)
    if v is not None:
        st.session_state[key] = type(v)(min(max(v, lo), hi))


def config_from_state() -> RunConfig:
    """Build a RunConfig from the widgets' current values."""
    vals = {f: st.session_state.get(K + f) for f in RunConfig().__dict__}
    vals["arima_order"] = (st.session_state["arima_p"], st.session_state["arima_d"], st.session_state["arima_q"])
    vals["arima_seasonal_order"] = (st.session_state["arima_P"], st.session_state["arima_D"], st.session_state["arima_Q"])
    vals["models"] = [m for m in CATALOG if st.session_state.get(f"model.{m}")]
    vals["id_col"] = vals["id_col"] or None
    return RunConfig(**vals)


def apply_config(cfg: RunConfig) -> None:
    """Push a loaded configuration into the widgets (takes effect on the next rerun)."""
    for f, v in cfg.__dict__.items():
        st.session_state[K + f] = v
    for m in CATALOG:
        st.session_state[f"model.{m}"] = m in cfg.models
    for key, v in zip(("arima_p", "arima_d", "arima_q"), cfg.arima_order):
        st.session_state[key] = int(v)
    for key, v in zip(("arima_P", "arima_D", "arima_Q"), cfg.arima_seasonal_order):
        st.session_state[key] = int(v)


def reset_results() -> None:
    for k in ("result", "future", "seeds", "ai_text"):
        st.session_state[k] = None


# =============================================================================
# Cached computations
# =============================================================================
def cached_backtest(df: pd.DataFrame, cfg_json: str, season_length: int, freq: str, progress=None):
    """Back-test with a small per-session cache (re-running identical settings is instant).

    Not st.cache_data: the progress bar is updated from inside the run, and Streamlit cannot
    replay UI updates made inside a cached function.
    """
    key = (int(pd.util.hash_pandas_object(df, index=False).sum()), cfg_json, season_length, freq)
    cache = st.session_state.setdefault("bt_cache", {})
    if key not in cache:
        cfg, _ = RunConfig.from_json(cfg_json)
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[key] = backtest.run_backtest(df, cfg, season_length, freq, progress)
    return cache[key]


@st.cache_data(show_spinner=False, max_entries=8)
def cached_future(df: pd.DataFrame, cfg_json: str, season_length: int, freq: str, models: tuple):
    cfg, _ = RunConfig.from_json(cfg_json)
    return backtest.run_final_forecast(df, cfg, season_length, freq, list(models))


@st.cache_data(show_spinner=False, max_entries=4)
def cached_seeds(df, name, key, seeds, freq, h, n_windows, step, input_size, training_json, season_length):
    import json
    from df_neuralforecast import seed_variability
    cv = seed_variability(df, name, key, list(seeds), freq, h, n_windows, step, input_size, json.loads(training_json))
    cv = cv.drop(columns="y").merge(df, on=["unique_id", "ds"], how="left")
    return cv


# =============================================================================
# Sidebar: data source and configuration file
# =============================================================================
def sidebar() -> tuple:
    """Returns (raw DataFrame or None, source label, id column hint, season-length hint or None)."""
    st.sidebar.title("📈 Nixtla Forecast Studio")
    st.sidebar.caption("StatsForecast · MLForecast · NeuralForecast, side by side on the same back-test.")

    st.sidebar.header("1. Data")
    source = st.sidebar.radio("Source", ["Sample dataset", "Upload CSV", "Stock prices"], horizontal=True,
                              key="source")
    raw, label, id_hint, season_hint = None, "", None, None
    if source == "Stock prices":
        raw, label, id_hint = stock_source()
        season_hint = 1   # prices have no reliable season: Naive (random walk) is the benchmark
    elif source == "Sample dataset":
        name = st.sidebar.selectbox("Dataset", list(DATASETS), key="sample_name")
        df, meta = get_sample_data(name)
        st.sidebar.caption(meta["description"])
        raw, label, id_hint = df, name, meta.get("id_col")
    else:
        up = st.sidebar.file_uploader("CSV file", type=["csv", "txt"], key="upload",
                                      help="One row per time period: a date column and at least one numeric "
                                           "column. Optional: a column naming several series.")
        demo = sorted(p.name for p in DATA_DIR.glob("*.csv"))
        pick = st.sidebar.selectbox("…or try a demo file", ["(none)"] + demo, key="demo_file",
                                    help="Files starting with bad_ show how the app handles broken input.")
        try:
            if up is not None:
                raw, label = read_csv_safely(up), up.name
            elif pick != "(none)":
                raw, label = read_csv_safely(DATA_DIR / pick), pick
        except DataError as e:
            st.sidebar.error(str(e))

    st.sidebar.header("2. Configuration")
    cfg_file = st.sidebar.file_uploader("Load settings (JSON)", type=["json"], key="cfg_upload")
    if cfg_file is not None and st.session_state.loaded_config != cfg_file.file_id:
        try:
            cfg, warns = RunConfig.from_json(cfg_file.getvalue().decode("utf-8", errors="replace"))
            apply_config(cfg)
            st.session_state.config_warnings = warns
            st.session_state.loaded_config = cfg_file.file_id
            st.session_state.data_sig = "__loaded__"   # keep the loaded horizon etc.
            reset_results()
            st.rerun()
        except ValueError as e:
            st.sidebar.error(f"Could not load settings: {e}")
    for w in st.session_state.config_warnings:
        st.sidebar.warning(w)
    st.sidebar.download_button("💾 Save current settings", config_from_state().to_json(),
                               file_name="forecast_config.json", mime="application/json",
                               width="stretch")
    st.sidebar.divider()
    st.sidebar.caption("Tip: the tabs go left to right. Pick the data, look at it, choose models, run the "
                       "back-test, then forecast the future with the winners.")
    return raw, label, id_hint, season_hint


@st.cache_data(ttl=3600, show_spinner="Downloading prices from Yahoo Finance…")
def cached_prices(tickers: tuple, period: str, interval: str, field: str):
    # Errors are not cached, so a rate-limited request can simply be retried.
    return stock_data.fetch_prices(list(tickers), period, interval, field)


def stock_source() -> tuple:
    """Sidebar inputs for the 'Stock prices' source. Returns (raw, label, id hint)."""
    text = st.sidebar.text_input("Ticker symbols", "AAPL", key="tickers",
                                 help=f"Up to {stock_data.MAX_TICKERS}, separated by commas. Examples: "
                                      f"{stock_data.EXAMPLES}. Several tickers become several series "
                                      "for one global model.")
    a, b = st.sidebar.columns(2)
    period = a.selectbox("History", list(stock_data.PERIODS), index=2, key="stock_period")
    interval = b.selectbox("Bar size", list(stock_data.INTERVALS), key="stock_interval")
    field = st.sidebar.selectbox("Price", stock_data.FIELDS, key="stock_field",
                                 help="Prices are adjusted for splits and dividends.")
    st.sidebar.caption("From Yahoo Finance via yfinance. Stock prices are close to a random walk, so the "
                       "Naive forecast (tomorrow = today) is very hard to beat. Finding that out is a "
                       "valid result.")
    try:
        tickers = stock_data.parse_tickers(text)
        raw, warns = cached_prices(tuple(tickers), stock_data.PERIODS[period],
                                   stock_data.INTERVALS[interval], field)
    except DataError as e:
        st.sidebar.error(str(e))
        return None, "", None
    for w in warns:
        st.sidebar.warning(w)
    got = list(raw["Ticker"].unique())
    label = f"{', '.join(got)} ({interval.split(' ')[0].lower()} {field.lower()}, {period.lower()})"
    return raw, label, ("Ticker" if len(got) > 1 else None)


# =============================================================================
# Tab 1: Data
# =============================================================================
def tab_data(raw: pd.DataFrame | None, label: str, id_hint: str | None, season_hint: int | None = None):
    """Column pickers and cleaning. Returns the PreparedData or None."""
    if raw is None:
        st.info("👈 Pick a sample dataset, upload a CSV or load stock prices to start.")
        return None

    dates = detect_date_columns(raw)
    if not dates:
        st.error("No date column found. The file needs one column with dates (like 2024-01-31 or "
                 "01/31/2024) or years. Columns found: " + ", ".join(map(str, raw.columns)))
        st.dataframe(raw.head(10), width="stretch")
        return None
    numeric = detect_numeric_columns(raw, exclude=dates)
    others = [c for c in raw.columns if c not in dates]

    # New data → sensible defaults for the column pickers and the back-test
    sig = f"{label}|{list(raw.columns)}|{len(raw)}"
    new_data = st.session_state.data_sig != sig
    from_config = st.session_state.data_sig == "__loaded__"
    if new_data:
        if not from_config or st.session_state.get(K + "date_col") not in raw.columns:
            st.session_state[K + "date_col"] = dates[0]
            st.session_state[K + "target_col"] = (numeric or others)[0]
            st.session_state[K + "id_col"] = id_hint or ""
        st.session_state.data_sig = sig
        reset_results()

    st.subheader(f"Data: {label}")
    c1, c2, c3 = st.columns(3)
    date_options = dates + [c for c in raw.columns if c not in dates]
    if st.session_state[K + "date_col"] not in date_options:
        st.session_state[K + "date_col"] = dates[0]
    c1.selectbox("Date column", date_options, key=K + "date_col",
                 help="Detected automatically; change it if the guess is wrong.")
    target_options = [c for c in raw.columns if c != st.session_state[K + "date_col"]]
    if st.session_state[K + "target_col"] not in target_options:
        st.session_state[K + "target_col"] = (numeric or target_options)[0]
    c2.selectbox("Target (what to forecast)", target_options, key=K + "target_col",
                 help="A numeric column. Text columns are rejected with an explanation.")
    id_options = [""] + [c for c in detect_id_columns(raw, exclude=[st.session_state[K + "date_col"],
                                                                     st.session_state[K + "target_col"]])]
    if st.session_state[K + "id_col"] not in id_options:
        st.session_state[K + "id_col"] = ""
    c3.selectbox("Series id (optional)", id_options, key=K + "id_col",
                 format_func=lambda v: "— one series —" if v == "" else v,
                 help="If the file holds several series (stores, products), pick the column that names "
                      "them. Every model is then fit once on all series together (a global model).")

    c4, c5, c6, c7 = st.columns(4)
    c4.selectbox("Missing values", list(MISSING_METHODS), key=K + "missing",
                 format_func=lambda m: MISSING_METHODS[m],
                 help="Gaps in the calendar are added as missing values first, then filled this way.")
    freq_choice = c5.selectbox("Frequency", ["Auto-detect"] + list(FREQUENCY_CHOICES),
                               index=0 if not st.session_state.get(K + "freq") else
                               1 + list(FREQUENCY_CHOICES.values()).index(st.session_state[K + "freq"])
                               if st.session_state[K + "freq"] in FREQUENCY_CHOICES.values() else 0,
                               help="Auto-detect works for regular data; override it if the guess is wrong.")
    st.session_state[K + "freq"] = None if freq_choice == "Auto-detect" else FREQUENCY_CHOICES[freq_choice]

    try:
        pdata = prepare_series(raw, st.session_state[K + "date_col"], st.session_state[K + "target_col"],
                               st.session_state[K + "id_col"] or None, st.session_state[K + "missing"],
                               st.session_state[K + "freq"])
    except DataError as e:
        st.error(str(e))
        st.dataframe(raw.head(10), width="stretch")
        return None

    full_len = pdata.min_series_length
    clamp(K + "last_n", 0, int(full_len))
    c6.number_input("Use only the last N periods (0 = all)", min_value=0, max_value=int(full_len),
                    step=1, key=K + "last_n",
                    help="Older history can hurt if the series changed behaviour. 0 keeps everything.")
    default_season = season_hint or pdata.season_length
    if new_data and not from_config:
        st.session_state[K + "season_length"] = None    # new data: start from its own default
    sl = c7.number_input("Season length", min_value=1, max_value=400,
                         value=int(st.session_state.get(K + "season_length") or default_season),
                         help=f"Periods per seasonal cycle. Default for {pdata.freq_label.lower()} data: {default_season}."
                              + (" Stock prices: 1 (no season), so Naive is the benchmark." if season_hint else ""))
    st.session_state[K + "season_length"] = int(sl)
    pdata.season_length = int(sl)
    pdata.df = filter_last_n(pdata.df, st.session_state[K + "last_n"])

    if new_data and not from_config:
        _set_backtest_defaults(pdata)

    m = st.columns(5)
    m[0].metric("Series", pdata.n_series)
    m[1].metric("Observations", f"{len(pdata.df):,}")
    m[2].metric("Frequency", pdata.freq_label, help=f"pandas alias: {pdata.freq}")
    m[3].metric("From", str(pdata.df["ds"].min().date()))
    m[4].metric("To", str(pdata.df["ds"].max().date()))
    if pdata.notes:
        with st.expander("What was done to clean the data", expanded=len(pdata.notes) > 1):
            for n in pdata.notes:
                st.write("• " + n)
    st.plotly_chart(plots.series_plot(pdata.df), width="stretch", theme="streamlit")
    with st.expander("Cleaned data (the [unique_id, ds, y] table every Nixtla library uses)"):
        st.dataframe(pdata.df, width="stretch", height=260)
    return pdata


def _set_backtest_defaults(pdata) -> None:
    """When new data arrives: horizon = one season (or 12), step = horizon, 3 windows if they fit."""
    s = pdata.season_length
    h = s if 2 <= s <= 52 else (14 if pdata.freq.startswith("D") else 12)
    n = pdata.min_series_length
    min_train = backtest.min_train_size(s)
    while h > 1 and min_train + h > n:
        h //= 2
    windows = 3
    while windows > 1 and min_train + h + (windows - 1) * h > n:
        windows -= 1
    st.session_state[K + "h"] = int(max(1, h))
    st.session_state[K + "step_size"] = int(max(1, h))
    st.session_state[K + "n_windows"] = int(windows)
    # The benchmark follows the data: SeasonalNaive for seasonal series, Naive and drift otherwise
    st.session_state["model.SeasonalNaive"] = s > 1
    st.session_state["model.Naive"] = s <= 1
    st.session_state["model.RWDrift"] = s <= 1
    st.session_state[K + "ml_lags"] = sorted({1, 2, 3} | ({s} if 1 < s < n // 3 else set()))
    st.session_state[K + "ml_rolling_window"] = int(min(max(3, s), max(3, n // 6)))
    import df_mlforecast
    st.session_state[K + "ml_date_features"] = df_mlforecast.default_feature_config(pdata.freq, s)["date_features"]


# =============================================================================
# Tab 2: Explore
# =============================================================================
def tab_explore(pdata):
    if pdata is None:
        st.info("Load data in the Data tab first.")
        return
    uids = list(pdata.df["unique_id"].unique())
    uid = st.selectbox("Series", uids, key="eda_uid") if len(uids) > 1 else uids[0]
    g = pdata.df[pdata.df["unique_id"] == uid].reset_index(drop=True)
    y, ds, s = g["y"], g["ds"], pdata.season_length

    stats = eda.summary_stats(y)
    cols = st.columns(len(stats))
    for c, (k, v) in zip(cols, stats.items()):
        c.metric(k, f"{v:,.2f}" if isinstance(v, float) else f"{v:,}")

    st.markdown("#### Decomposition")
    dec = eda.decompose(y, s)
    if dec is None:
        st.info(f"Decomposition needs at least two full seasons ({2 * s + 1} points, season length {s}) "
                "and a season length above 1.")
    else:
        strength = eda.strength_of(dec)
        a, b = st.columns(2)
        a.metric("Trend strength", f"{strength['trend']:.2f}", help="0 = none, 1 = the trend explains everything. Above ~0.6 is strong.")
        b.metric("Seasonal strength", f"{strength['seasonality']:.2f}", help="Above ~0.6: models that ignore seasonality will struggle.")
        st.plotly_chart(plots.decomposition_plot(dec, ds), width="stretch", theme="streamlit")

    st.markdown("#### Transformations and stationarity")
    t1, t2 = st.columns([1, 2])
    with t1:
        kind = st.radio("Transformation", ["None", "Log", "Box-Cox"], horizontal=True, key="eda_tf")
        d1 = st.checkbox("First difference (yₜ − yₜ₋₁)", key="eda_d1")
        ds_ = st.checkbox(f"Seasonal difference (yₜ − yₜ₋{s})", key="eda_ds", disabled=s <= 1)
    z = y.to_numpy(float)
    label = []
    try:
        if kind != "None":
            lam = eda.boxcox_lambda(z) if kind == "Box-Cox" else None
            z = eda.apply_transform(z, "log" if kind == "Log" else "boxcox", lam)
            label.append("log" if kind == "Log" else f"Box-Cox (λ = {lam:.2f})")
        if ds_ and s > 1:
            z = eda.difference(z, s); label.append(f"seasonal diff ({s})")
        if d1:
            z = eda.difference(z, 1); label.append("diff (1)")
    except ValueError as e:
        st.warning(f"{e} Showing the series without that transformation.")
        z, label = y.to_numpy(float), []
    with t2:
        st.plotly_chart(plots.before_after_plot(ds, y.to_numpy(float), z, " + ".join(label) or "No transformation"),
                        width="stretch", theme="streamlit")

    zc = pd.Series(z).dropna()
    if len(zc) >= 12:
        res = eda.stationarity_tests(zc)
        icon = "✅" if res.verdict == "Stationary" else "⚠️"
        st.markdown(f"**{icon} Verdict for the series shown on the right: {res.verdict}.** {res.explanation} "
                    f"*Next step:* {res.suggestion}")
        st.caption(f"ADF statistic {res.adf_stat:.3f}, p = {res.adf_p:.3f} (H0: unit root, not stationary). "
                   f"KPSS statistic {res.kpss_stat:.3f}, p = {res.kpss_p:.3f} (H0: stationary; KPSS p-values are "
                   "capped at 0.01 and 0.10).")
        nl = int(min(max(2 * s, 24), len(zc) // 2 - 1))
        acf_df, bound = eda.acf_pacf(zc, nl)
        a, b = st.columns(2)
        a.plotly_chart(plots.correlogram(acf_df, bound, "acf", s), width="stretch", theme="streamlit")
        b.plotly_chart(plots.correlogram(acf_df, bound, "pacf", s), width="stretch", theme="streamlit")
        st.caption("Bars outside the grey band are significant at 5%. Orange bars are seasonal lags. A slowly "
                   "decaying ACF means a trend (difference it); spikes at seasonal lags mean seasonality. "
                   "A PACF that cuts off after lag p suggests AR(p); an ACF that cuts off after lag q suggests MA(q).")
        if kind != "None":
            st.info("To model on this scale, set **Target transformation** in the Models tab. Forecasts are "
                    "transformed back automatically, so metrics stay in your original units.")
    else:
        st.info("Too few points left for the stationarity tests.")


# =============================================================================
# Tab 3: Models
# =============================================================================
def tab_models(pdata):
    if pdata is None:
        st.info("Load data in the Data tab first.")
        return
    s, n = pdata.season_length, pdata.min_series_length

    st.markdown("#### Back-test design")
    st.caption("A rolling-origin back-test: each window trains on everything before its cutoff and forecasts "
               "the next *h* periods. Averaging over several windows is far more honest than one train/test split.")
    clamp(K + "h", 1, max(1, n - 5))
    clamp(K + "step_size", 1, max(1, n))
    clamp(K + "nn_input_size", 0, max(2, n))
    st.session_state[K + "ml_lags"] = [l for l in st.session_state[K + "ml_lags"] if l < max(2, min(n // 2, 60))] or [1]
    c = st.columns(5)
    c[0].number_input("Horizon h", 1, max(1, n - 5), key=K + "h", help="How many periods ahead to forecast.")
    c[1].number_input("Windows", 1, 20, key=K + "n_windows", help="Number of back-test windows (cutoffs).")
    c[2].number_input("Step between windows", 1, max(1, n), key=K + "step_size",
                      help="Equal to h → windows do not overlap.")
    c[3].selectbox("Rank models by", RANK_METRICS, key=K + "rank_by", help=ev.METRIC_HELP["MASE"])
    c[4].selectbox("Target transformation", ["none", "log", "boxcox"], key=K + "transform",
                   format_func={"none": "None", "log": "Log", "boxcox": "Box-Cox"}.get,
                   help="Applied before modelling and inverted after; useful when the seasonal swings grow with the level.")
    st.multiselect("Prediction intervals (%)", [50, 80, 90, 95, 99], key=K + "levels",
                   help="Statistical models: analytic intervals. ML: conformal intervals. Networks: quantile loss.")
    _draw_split_diagram(pdata)

    st.markdown("#### Models")
    st.caption("Tick at least two statistical models, one ML model and one network. SeasonalNaive is the benchmark "
               "every other model has to beat (Naive when the season length is 1, as for stock prices).")
    cols = st.columns(3)
    for col, lib in zip(cols, LIBRARIES):
        with col:
            st.markdown(f"**{lib}**")
            for name in models_for(lib):
                info = CATALOG[name]
                st.session_state.setdefault(f"model.{name}", name in RunConfig().models)
                st.checkbox(name, key=f"model.{name}",
                            help=f"{info.description}\n\nStrategy: {info.strategy}.\n\nDocs: {info.docs}")
                if name == "ARIMA" and st.session_state[f"model.{name}"]:
                    _arima_inputs(s)
            st.caption(" · ".join(f"[{m} docs]({CATALOG[m].docs})" for m in models_for(lib)))

    with st.expander("MLForecast features"):
        a, b = st.columns(2)
        a.multiselect("Lags", list(range(1, max(2, min(n // 2, 60)))), key=K + "ml_lags",
                      help="y one, two, … periods ago as inputs.")
        b.number_input("Rolling-mean window (0 = off)", 0, max(3, n // 2), key=K + "ml_rolling_window")
        a.multiselect("Calendar features", ["month", "quarter", "week", "dayofweek", "hour", "year"],
                      key=K + "ml_date_features")
        b.checkbox("Difference the target before training", key=K + "ml_difference",
                   help="Trees cannot predict above the highest value they have seen. Modelling the change "
                        "instead of the level lets them follow a trend.")
    with st.expander("NeuralForecast training"):
        a, b, c2 = st.columns(3)
        a.number_input("Training steps", 10, 5000, step=50, key=K + "nn_max_steps")
        b.number_input("Learning rate", 1e-5, 0.1, format="%.4f", key=K + "nn_learning_rate")
        c2.selectbox("Scaler", SCALERS, key=K + "nn_scaler")
        a.number_input("Input size (0 = automatic: 2 seasons)", 0, max(2, n), key=K + "nn_input_size")
        b.number_input("Random seed", 0, 10_000, key=K + "nn_seed")
        c2.checkbox("Re-train at every window (slower)", key=K + "nn_refit",
                    help="Off: each network is trained once, before the first window, then slid forward.")

    cfg = config_from_state()
    issues = _config_issues(cfg, pdata)
    for i in issues:
        st.warning(i)

    with st.expander("🧑‍💻 Show me the code for these settings"):
        size = backtest.nn_input_size(pdata.df, cfg, s) if cfg.h + (cfg.n_windows - 1) * cfg.step_size < n else 12
        st.code(codegen.generate_script(cfg, pdata.freq, s, size, "your_data.csv"), language="python")

    run = st.button("▶ Run back-test", type="primary", width="stretch", disabled=not cfg.models)
    if run:
        _run_backtest(pdata, cfg)


def _arima_inputs(s: int):
    st.caption("ARIMA(p, d, q)(P, D, Q)ₛ")
    r = st.columns(3)
    for col, key, lab, v in zip(r, ("arima_p", "arima_d", "arima_q"), "pdq", (1, 1, 1)):
        st.session_state.setdefault(key, v)
        col.number_input(lab, 0, 5, key=key)
    r = st.columns(3)
    for col, key, lab, v in zip(r, ("arima_P", "arima_D", "arima_Q"), "PDQ", (0, 1, 1)):
        st.session_state.setdefault(key, v)
        col.number_input(lab, 0, 2, key=key, disabled=s <= 1)


def _draw_split_diagram(pdata):
    """A one-line text picture of the windows, so the user sees what will be trained and tested."""
    cfg_h, nw, step = st.session_state[K + "h"], st.session_state[K + "n_windows"], st.session_state[K + "step_size"]
    n = pdata.min_series_length
    test_span = cfg_h + (nw - 1) * step
    train0 = n - test_span
    g = pdata.df[pdata.df["unique_id"] == pdata.df["unique_id"].iloc[0]]
    if train0 > 0:
        cut = g["ds"].iloc[train0 - 1].date()
        st.caption(f"First window trains on {train0} periods (up to {cut}); the {nw} window(s) cover the last "
                   f"{test_span} periods. Final forecast: models re-fit on all {n} periods.")


def _config_issues(cfg: RunConfig, pdata) -> list:
    issues = []
    libs = {CATALOG[m].library for m in cfg.models}
    n_stats = sum(CATALOG[m].library == STATS for m in cfg.models)
    if not cfg.models:
        issues.append("Pick at least one model.")
    elif n_stats < 2 or ML not in libs or NEURAL not in libs:
        issues.append("For the full comparison pick ≥ 2 StatsForecast, ≥ 1 MLForecast and ≥ 1 NeuralForecast model.")
    if cfg.transform != "none" and (pdata.df["y"] <= 0).any():
        issues.append(f"The {cfg.transform} transformation needs every value above 0; this series has zeros or "
                      "negatives. Set the transformation to None.")
    if pdata.season_length > 52 and any(CATALOG[m].key in ("auto_arima", "arima", "auto_ets") for m in cfg.models):
        issues.append(f"Season length {pdata.season_length} is long for ARIMA/ETS (slow, and ETS only supports "
                      "up to 24). Consider a shorter season length in the Data tab.")
    if len(pdata.df) > 20_000 and any(CATALOG[m].library == NEURAL for m in cfg.models):
        issues.append("Large data: the networks may take a few minutes.")
    return issues


def _run_backtest(pdata, cfg: RunConfig):
    try:
        if cfg.transform != "none" and (pdata.df["y"] <= 0).any():
            raise DataError("The log / Box-Cox transformation needs every value above 0. Set it to None.")
        check_backtest_feasible(pdata.df, cfg.h, cfg.n_windows, cfg.step_size,
                                backtest.min_train_size(pdata.season_length))
    except DataError as e:
        st.error(str(e))
        return
    bar = st.progress(0.0, text="Starting…")
    try:
        res = cached_backtest(pdata.df, cfg.to_json(), pdata.season_length, pdata.freq,
                              progress=lambda msg, f: bar.progress(min(max(f, 0.0), 1.0), text=msg))
    except Exception as e:
        bar.empty()
        st.error(f"The back-test failed: {e}")
        return
    bar.empty()
    reset_results()
    st.session_state.result = {"res": res, "cfg": cfg, "freq": pdata.freq, "season": pdata.season_length,
                               "freq_label": pdata.freq_label}
    st.success("Back-test finished. Open the **Results** tab.")
    for lib, err in res.errors.items():
        st.warning(f"{lib} failed and was left out: {err}")


# =============================================================================
# Tab 4: Results
# =============================================================================
def tab_results(pdata):
    r = st.session_state.result
    if r is None or pdata is None:
        st.info("Run a back-test in the Models tab to see the leaderboard.")
        return
    res, cfg = r["res"], r["cfg"]
    lb, rank_by = res.leaderboard, res.leaderboard.attrs.get("rank_by", cfg.rank_by)
    models = list(lb["Model"])
    colors = plots.color_map(models)

    best = lb.iloc[0]
    k = st.columns(4)
    k[0].metric("Best model", best["Model"], best.get("Library", ""), delta_color="off")
    k[1].metric(f"Mean {rank_by}", f"{best[rank_by]:,.3f}")
    if "vs benchmark" in lb and res.benchmark:
        k[2].metric(f"vs {res.benchmark}", f"{best['vs benchmark']:+.1f}%", help="Percent less error than the benchmark.")
    k[3].metric("Run time", f"{sum(res.timings.values()):.1f} s",
                help=" · ".join(f"{a}: {b:.1f}s" for a, b in res.timings.items()))
    for lib, err in res.errors.items():
        st.warning(f"{lib} failed and is missing from the table: {err}")
    for note in res.notes:
        st.caption("ℹ️ " + note)

    st.markdown("#### Leaderboard")
    fmt = {m: st.column_config.NumberColumn(m, format="%.3f", help=ev.METRIC_HELP[m]) for m in ev.METRICS}
    fmt[f"{rank_by} std"] = st.column_config.NumberColumn(f"{rank_by} std", format="%.3f",
                                                          help="Spread across windows. Big → the score depends on which window you look at.")
    fmt["vs benchmark"] = st.column_config.NumberColumn("vs benchmark", format="%+.1f%%",
                                                        help=f"Percent lower {rank_by} than {res.benchmark}. Negative = worse than the benchmark.")
    fmt["Wins"] = st.column_config.NumberColumn("Wins", help="Windows in which this model had the lowest error.")
    st.dataframe(lb, width="stretch", hide_index=True, column_config=fmt)
    if res.fitted_descriptions:
        st.caption("Fitted on all data: " + " · ".join(f"**{k}** = {v}" for k, v in res.fitted_descriptions.items()))

    a, b = st.columns([3, 2])
    a.plotly_chart(plots.leaderboard_bar(lb, rank_by, res.benchmark), width="stretch", theme="streamlit")
    b.plotly_chart(plots.window_strip(res.window_metrics, rank_by, colors, models), width="stretch", theme="streamlit")

    st.markdown("#### Top models: actual vs forecast")
    c1, c2, c3 = st.columns([2, 1, 1])
    chosen = c1.multiselect("Models", models, default=models[:3], key="res_models",
                            help="The first model's interval band is shaded.")
    uids = list(res.cv["unique_id"].unique())
    uid = c2.selectbox("Series", uids, key="res_uid") if len(uids) > 1 else uids[0]
    lvl = c3.selectbox("Band", [None] + list(cfg.levels), index=min(1, len(cfg.levels)),
                       format_func=lambda v: "none" if v is None else f"{v}%", key="res_band")
    if chosen:
        st.plotly_chart(plots.backtest_plot(res.cv, pdata.df, chosen, colors, uid, lvl),
                        width="stretch", theme="streamlit")

    a, b = st.columns(2)
    with a:
        metric_h = st.selectbox("Error by steps ahead", ["MAE", "RMSE", "MAPE", "sMAPE"], key="res_hmetric")
        mbh = ev.metrics_by_horizon(res.cv, metric_h)[chosen or models[:3]]
        st.plotly_chart(plots.horizon_plot(mbh, colors, metric_h), width="stretch", theme="streamlit")
    with b:
        st.markdown("**Prediction-interval coverage**")
        if res.coverage.empty:
            st.info("No intervals in this run (pick levels in the Models tab).")
        else:
            st.dataframe(res.coverage, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(c, format="%.1f") for c in res.coverage.columns[1:]})
            st.caption("Coverage = share of actuals inside the band. Close to the nominal level (80 → ~80%) means the "
                       "bands are honest; far below means the model is over-confident.")

    _explain_panel(res, cfg, r)
    _seed_panel(pdata, res, cfg)

    st.markdown("#### Downloads")
    d = st.columns(3)
    d[0].download_button("Leaderboard (CSV)", lb.to_csv(index=False), "leaderboard.csv", width="stretch")
    d[1].download_button("All back-test forecasts (CSV)", res.cv.to_csv(index=False), "backtest_forecasts.csv",
                         width="stretch")
    d[2].download_button("Metrics per window (CSV)", res.window_metrics.to_csv(index=False), "window_metrics.csv",
                         width="stretch")


def _explain_panel(res, cfg, r):
    st.markdown("#### 💬 Explain these results")
    args = (res.leaderboard, res.coverage, res.benchmark, res.leaderboard.attrs.get("rank_by", cfg.rank_by),
            cfg.h, cfg.n_windows, r["freq_label"], res.fitted_descriptions)
    for line in narrative.rule_based_summary(*args):
        st.markdown("- " + line)
    key = _secret("ANTHROPIC_API_KEY")
    if key:
        if st.button("✨ Write an AI summary (Claude)", key="ai_btn"):
            with st.spinner("Asking Claude…"):
                try:
                    st.session_state.ai_text = narrative.ai_summary(narrative.results_facts(*args), key)
                except RuntimeError as e:
                    st.error(str(e))
        if st.session_state.ai_text:
            st.info(st.session_state.ai_text)
            st.caption("AI-written from the leaderboard numbers only (your raw data is not sent). Check it against the table.")
    else:
        st.caption("Optional: add `ANTHROPIC_API_KEY` to `.streamlit/secrets.toml` (or the Streamlit Cloud secrets) "
                   "to get an AI-written summary as well.")


def _secret(name: str):
    try:
        return st.secrets.get(name)
    except Exception:   # no secrets file at all
        return None


def _seed_panel(pdata, res, cfg):
    nets = [m for m in res.leaderboard["Model"] if m in CATALOG and CATALOG[m].library == NEURAL]
    if not nets:
        return
    with st.expander("🎲 Network variability: train with several random seeds"):
        st.caption("A network starts from random weights, so one run can be lucky or unlucky. This re-runs the "
                   "back-test with different seeds and shows the spread.")
        a, b, c = st.columns([2, 1, 1])
        net = a.selectbox("Network", nets, key="seed_net")
        k = b.number_input("Seeds", 2, 10, 5, key="seed_k")
        go = c.button("Run seeds", key="seed_go", width="stretch")
        if go:
            with st.spinner(f"Training {net} {k} times…"):
                try:
                    import json
                    size = backtest.nn_input_size(pdata.df, cfg, pdata.season_length)
                    cv = cached_seeds(pdata.df, net, CATALOG[net].key, tuple(range(1, k + 1)), pdata.freq, cfg.h,
                                      cfg.n_windows, cfg.step_size, size, json.dumps(backtest.nn_training(cfg)),
                                      pdata.season_length)
                    st.session_state.seeds = (net, cv)
                except Exception as e:
                    st.error(f"Seed run failed: {e}")
        if st.session_state.seeds and st.session_state.seeds[0] == net:
            _, cv = st.session_state.seeds
            rank_by = res.leaderboard.attrs.get("rank_by", cfg.rank_by)
            wm = ev.window_metrics(cv, pdata.df, pdata.season_length)
            per_seed = wm.groupby("model")[rank_by].mean().reset_index()
            per_seed["seed"] = per_seed["model"].str.extract(r"seed(\d+)")[0].astype(int)
            lb = res.leaderboard.set_index("Model")[rank_by]
            ref = {m: lb[m] for m in [res.benchmark, lb.index[0]] if m in lb}
            st.plotly_chart(plots.seed_plot(per_seed, rank_by, plots.color_map(list(lb.index)).get(net, plots.PALETTE[0]), ref),
                            width="stretch", theme="streamlit")
            v = per_seed[rank_by]
            st.markdown(f"**{net}** over {len(v)} seeds: mean {rank_by} {v.mean():,.3f}, min {v.min():,.3f}, "
                        f"max {v.max():,.3f} (range {v.max() - v.min():,.3f}, {100 * (v.max() - v.min()) / v.mean():.0f}% of the mean).")


# =============================================================================
# Tab 5: Forecast
# =============================================================================
def tab_forecast(pdata):
    r = st.session_state.result
    if r is None or pdata is None:
        st.info("Run a back-test first: the forecast uses the models that won it.")
        return
    res, cfg = r["res"], r["cfg"]
    models = list(res.leaderboard["Model"])
    st.markdown(f"Re-fit the chosen models on **all** the data and forecast **{cfg.h}** periods past "
                f"{pdata.df['ds'].max().date()}.")
    a, b = st.columns([3, 1])
    chosen = a.multiselect("Models", models, default=models[:3], key="fc_models")
    go = b.button("🔮 Forecast the future", type="primary", width="stretch", disabled=not chosen)
    if go:
        with st.spinner("Fitting on all the data…"):
            try:
                fc, fitted, errors = cached_future(pdata.df, cfg.to_json(), pdata.season_length, pdata.freq, tuple(chosen))
                st.session_state.future = (tuple(chosen), fc, fitted, errors)
            except Exception as e:
                st.error(f"Forecast failed: {e}")
    if not st.session_state.future:
        return
    chosen_t, fc, fitted, errors = st.session_state.future
    for lib, err in errors.items():
        st.warning(f"{lib} failed: {err}")
    if fc.empty:
        return
    colors = plots.color_map(models)
    uids = list(fc["unique_id"].unique())
    c1, c2 = st.columns([1, 1])
    uid = c1.selectbox("Series", uids, key="fc_uid") if len(uids) > 1 else uids[0]
    show = c2.slider("History to show", 12, max(13, pdata.min_series_length), min(pdata.min_series_length, 5 * cfg.h),
                     key="fc_hist")
    st.plotly_chart(plots.future_plot(pdata.df, fc, list(chosen_t), colors, uid, list(cfg.levels), show,
                                      title=f"Forecast for the next {cfg.h} periods"),
                    width="stretch", theme="streamlit")
    st.caption("Shaded bands: the 80% (darker) and 95% (lighter) prediction intervals.")
    table = fc[fc["unique_id"] == uid]
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config={"ds": st.column_config.DateColumn("ds"),
                                **{c: st.column_config.NumberColumn(c, format="%.2f")
                                   for c in table.columns if c not in ("unique_id", "ds")}})
    st.download_button("Download the forecast (CSV)", fc.to_csv(index=False), "forecast.csv")

    st.markdown("#### Residual diagnostics")
    st.caption("Residuals = actual − fitted value on the training data. Good residuals look like noise: centred on "
               "0, no pattern, no significant autocorrelation (Ljung-Box p > 0.05).")
    avail = [m for m in chosen_t if m in fitted.columns]
    if not avail:
        st.info("In-sample residuals are available for StatsForecast and MLForecast models. Networks are judged "
                "on their back-test errors instead.")
        return
    m = st.selectbox("Model", avail, key="resid_model")
    rr = backtest.residuals_from(fitted, m, uid)
    if len(rr) < 10:
        st.info("Too few residuals to diagnose.")
        return
    lags = int(min(max(2 * pdata.season_length, 10), len(rr) // 2 - 1))
    acf_df, bound = eda.acf_pacf(rr["residual"], lags)
    st.plotly_chart(plots.residual_plots(rr, acf_df, bound, colors.get(m, plots.PALETTE[0])),
                    width="stretch", theme="streamlit")
    lb = ev.ljung_box(rr["residual"].to_numpy(), lags=min(2 * pdata.season_length if pdata.season_length > 1 else 10, len(rr) // 3))
    ok = lb["pvalue"] > 0.05
    st.markdown(f"**Ljung-Box** (lag {lb['lags']}): Q = {lb['stat']:.2f}, p = {lb['pvalue']:.3f} → "
                + ("✅ no evidence of leftover autocorrelation: the model has captured the pattern."
                   if ok else "⚠️ the residuals are still autocorrelated: there is structure the model missed "
                              "(try another model, seasonality, or a transformation)."))
    k = st.columns(3)
    k[0].metric("Mean residual", f"{rr['residual'].mean():,.3f}", help="Should be close to 0 (no bias).")
    k[1].metric("Std of residuals", f"{rr['residual'].std():,.3f}")
    k[2].metric("Residuals", len(rr))


# =============================================================================
# Tab 6: About
# =============================================================================
def tab_about():
    about = Path(__file__).parent / "ABOUT.md"
    st.markdown(about.read_text() if about.exists() else "See README.md.")


# =============================================================================
# Main
# =============================================================================
def main():
    init_state()
    # Charts follow the theme the viewer sees (dark by default; switchable under ⋮ → Settings).
    # On a session's first run the browser has not reported its theme yet, so use the configured one.
    theme = st.context.theme.type if st.session_state.get("_theme_known") else None
    st.session_state["_theme_known"] = True
    plots.set_theme((theme or st.get_option("theme.base") or "dark") == "dark")
    raw, label, id_hint, season_hint = sidebar()
    tabs = st.tabs(["📄 Data", "🔎 Explore", "🧪 Models", "🏆 Results", "🔮 Forecast", "ℹ️ About"])
    with tabs[0]:
        pdata = tab_data(raw, label, id_hint, season_hint)
    with tabs[1]:
        tab_explore(pdata)
    with tabs[2]:
        tab_models(pdata)
    with tabs[3]:
        tab_results(pdata)
    with tabs[4]:
        tab_forecast(pdata)
    with tabs[5]:
        tab_about()


main()
