"""
backtest.py
Runs the selected models from all three Nixtla libraries on the SAME rolling windows and
merges their forecasts into one table, then scores them.

How the three libraries fit together
------------------------------------
StatsForecast, MLForecast and NeuralForecast all speak the same data format
([unique_id, ds, y]) and all have a ``cross_validation`` method with the same idea of a
window: given h, n_windows and step_size, the cutoffs are the same dates in all three.
So each library back-tests its own models, and the three result frames are joined on
(unique_id, ds, cutoff). From then on a model is just a column; the evaluation code does
not care which library produced it.

               +--> StatsForecast.cross_validation  (AutoARIMA, AutoETS, ...) --+
    df, cfg ---+--> MLForecast.cross_validation     (LightGBM, XGBoost, ...)  --+--> merged CV --> metrics
               +--> NeuralForecast.cross_validation (NHITS, LSTM, ...)        --+

A failure in one library (say, PyTorch is missing) is recorded and the others still run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import df_mlforecast as mlf_mod
import df_neuralforecast as nf_mod
import df_statsforecast as sf_mod
import eda
import evaluation as ev
from config import RunConfig
from model_registry import CATALOG, ML, NEURAL, STATS, benchmark_for, library_of

Progress = Optional[Callable[[str, float], None]]


@dataclass
class BacktestResult:
    cv: pd.DataFrame                       # merged CV frame on the original scale
    window_metrics: pd.DataFrame
    leaderboard: pd.DataFrame
    coverage: pd.DataFrame
    benchmark: Optional[str]
    notes: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    fitted_descriptions: Dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- specs per library
def split_specs(cfg: RunConfig) -> Dict[str, Dict[str, Tuple[str, dict]]]:
    """Group the selected models by library as {library: {name: (model_type, params)}}."""
    out: Dict[str, Dict[str, Tuple[str, dict]]] = {STATS: {}, ML: {}, NEURAL: {}}
    for name in cfg.models:
        info = CATALOG.get(name)
        if info is None:
            continue
        params = dict(info.params)
        if info.key == "arima":
            params.update(order=tuple(cfg.arima_order), seasonal_order=tuple(cfg.arima_seasonal_order))
        out[info.library][name] = (info.key, params)
    return out


def ml_features(cfg: RunConfig) -> Dict:
    return {
        "lags": cfg.ml_lags,
        "rolling_window": cfg.ml_rolling_window,
        "date_features": cfg.ml_date_features,
        "difference": cfg.ml_difference,
    }


def nn_training(cfg: RunConfig) -> Dict:
    return {
        "max_steps": cfg.nn_max_steps,
        "learning_rate": cfg.nn_learning_rate,
        "scaler_type": cfg.nn_scaler,
        "random_seed": cfg.nn_seed,
    }


def min_train_size(season_length: int) -> int:
    """Shortest training set we allow before the first window: two full seasons for normal
    seasonal data (so seasonal models can see the pattern twice), at least 10 points."""
    if season_length <= 1:
        return 10
    return max(10, 2 * season_length if season_length <= 52 else season_length + 1)


def first_train_size(df: pd.DataFrame, cfg: RunConfig) -> int:
    """Length of the shortest series' training set at the first cutoff."""
    shortest = int(df.groupby("unique_id").size().min())
    return shortest - cfg.h - (cfg.n_windows - 1) * cfg.step_size


def nn_input_size(df: pd.DataFrame, cfg: RunConfig, season_length: int) -> int:
    if cfg.nn_input_size:
        return int(cfg.nn_input_size)
    return nf_mod.default_input_size(cfg.h, season_length, first_train_size(df, cfg))


# --------------------------------------------------------------------------- transforms
def fit_transform(df: pd.DataFrame, kind: str, train_end: Optional[Dict] = None) -> Tuple[pd.DataFrame, Dict]:
    """Transform y per series. Box-Cox lambda is estimated only on data up to `train_end`
    (the first cutoff) so the back-test windows do not influence it."""
    if kind == "none":
        return df, {}
    out, lambdas = [], {}
    for uid, g in df.groupby("unique_id", sort=False):
        lam = None
        if kind == "boxcox":
            hist = g if not train_end else g[g["ds"] <= train_end[uid]]
            lam = eda.boxcox_lambda(hist["y"].to_numpy())
            lambdas[uid] = lam
        out.append(g.assign(y=eda.apply_transform(g["y"].to_numpy(), kind, lam)))
    return pd.concat(out, ignore_index=True), lambdas


def inverse_frame(frame: pd.DataFrame, kind: str, lambdas: Dict, skip: Tuple[str, ...] = ()) -> pd.DataFrame:
    """Back-transform every numeric forecast column, series by series."""
    if kind == "none":
        return frame
    frame = frame.copy()
    cols = [c for c in frame.columns if c not in ("unique_id", "ds", "cutoff") + skip
            and pd.api.types.is_numeric_dtype(frame[c])]
    for uid, idx in frame.groupby("unique_id").groups.items():
        for c in cols:
            frame.loc[idx, c] = eda.invert_transform(frame.loc[idx, c].to_numpy(float), kind, lambdas.get(uid))
    return frame


# --------------------------------------------------------------------------- back-test
def run_backtest(df: pd.DataFrame, cfg: RunConfig, season_length: int, freq: str,
                 progress: Progress = None) -> BacktestResult:
    """Back-test every selected model on the same windows and score them.

    Parameters
    ----------
    df : clean long frame [unique_id, ds, y] (from data_loading.prepare_series)
    cfg : the run configuration
    season_length, freq : from the data (or overridden by the user)
    progress : optional callback(message, fraction) for the UI's progress bar
    """
    progress = progress or (lambda msg, frac: None)
    specs = split_specs(cfg)
    levels = list(cfg.levels) or None
    notes: List[str] = []
    errors: Dict[str, str] = {}
    timings: Dict[str, float] = {}

    # Cutoff of the first window for each series (for leak-free Box-Cox lambdas)
    first_cut = {
        uid: g["ds"].iloc[-(cfg.h + (cfg.n_windows - 1) * cfg.step_size) - 1]
        for uid, g in df.groupby("unique_id")
    }
    model_df, lambdas = fit_transform(df, cfg.transform, first_cut)
    if cfg.transform == "boxcox":
        notes.append("Box-Cox lambda per series (estimated before the first window): "
                     + ", ".join(f"{k}: {v:.2f}" for k, v in list(lambdas.items())[:5]))

    frames: List[pd.DataFrame] = []
    active = [lib for lib in (STATS, ML, NEURAL) if specs[lib]]
    for i, lib in enumerate(active):
        progress(f"Back-testing {len(specs[lib])} {lib} model(s): {', '.join(specs[lib])}", i / len(active))
        t0 = time.perf_counter()
        try:
            if lib == STATS:
                cv = sf_mod.cross_validate(model_df, specs[lib], freq, season_length, cfg.h,
                                           cfg.n_windows, cfg.step_size, levels)
            elif lib == ML:
                cv, ml_notes = mlf_mod.cross_validate(model_df, specs[lib], freq, ml_features(cfg), cfg.h,
                                                      cfg.n_windows, cfg.step_size, levels)
                notes.extend(ml_notes)
            else:
                cv = nf_mod.cross_validate(model_df, specs[lib], freq, cfg.h, cfg.n_windows, cfg.step_size,
                                           nn_input_size(df, cfg, season_length), levels,
                                           nn_training(cfg), refit=cfg.nn_refit)
            frames.append(_standardise(cv))
        except Exception as e:  # keep the other libraries running
            errors[lib] = f"{type(e).__name__}: {e}"
        timings[lib] = time.perf_counter() - t0

    if not frames:
        raise RuntimeError("Every library failed. " + " | ".join(f"{k}: {v}" for k, v in errors.items()))

    progress("Scoring the models", 0.95)
    cv = _merge(frames)
    cv = inverse_frame(cv, cfg.transform, lambdas, skip=("y",))
    # y on the original scale, straight from the data (no round trip through the transform)
    cv = cv.drop(columns="y").merge(df, on=["unique_id", "ds"], how="left")
    cv = cv[["unique_id", "ds", "cutoff", "y"] + [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")]]
    cv = fix_interval_crossing(cv)

    wm = ev.window_metrics(cv, df, season_length)
    bench = benchmark_for(season_length)
    if bench not in ev.model_columns(cv):
        bench = next((m for m in ("SeasonalNaive", "Naive", "RWDrift") if m in ev.model_columns(cv)), None)
    lb = ev.leaderboard(wm, cfg.rank_by, bench, library_of(ev.model_columns(cv)))
    cov = ev.interval_coverage(cv, levels or [])

    described = {}
    auto = {k: v for k, v in specs[STATS].items() if v[0] in ("auto_arima", "auto_ets", "arima")}
    if auto:
        try:
            described = sf_mod.describe_fitted_models(model_df, auto, freq, season_length)
        except Exception:
            pass
    progress("Done", 1.0)
    return BacktestResult(cv, wm, lb, cov, bench, notes, errors, timings, described)


def _standardise(cv: pd.DataFrame) -> pd.DataFrame:
    cv = cv.copy()
    if "unique_id" not in cv.columns:
        cv = cv.reset_index()
    cv["unique_id"] = cv["unique_id"].astype(str)
    cv["ds"] = pd.to_datetime(cv["ds"]).astype("datetime64[ns]")
    cv["cutoff"] = pd.to_datetime(cv["cutoff"]).astype("datetime64[ns]")
    return cv


def fix_interval_crossing(frame: pd.DataFrame) -> pd.DataFrame:
    """Make the bands nested: lo-95 <= lo-80 <= forecast <= hi-80 <= hi-95.

    Quantile networks learn each quantile separately, so now and then the 95% bound lands
    inside the 80% one (quantile crossing). Sorting the bounds row by row fixes it.
    """
    frame = frame.copy()
    for m in ev.model_columns(frame):
        los = sorted([c for c in frame.columns if c.startswith(f"{m}-lo-")], key=lambda c: -int(c.rsplit("-", 1)[1]))
        his = sorted([c for c in frame.columns if c.startswith(f"{m}-hi-")], key=lambda c: int(c.rsplit("-", 1)[1]))
        if not los or len(los) != len(his):
            continue
        # Widen bounds outward from the point forecast; the point forecast itself never moves.
        inner = frame[m]
        for c in reversed(los):          # narrowest lower bound first
            frame[c] = np.fmin(frame[c], inner)
            inner = frame[c]
        inner = frame[m]
        for c in his:                    # narrowest upper bound first
            frame[c] = np.fmax(frame[c], inner)
            inner = frame[c]
    return frame


def _merge(frames: List[pd.DataFrame]) -> pd.DataFrame:
    keys = ["unique_id", "ds", "cutoff"]
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f.drop(columns="y", errors="ignore"), on=keys, how="inner")
    return out.sort_values(keys).reset_index(drop=True)


# --------------------------------------------------------------------------- final forecast
def run_final_forecast(df: pd.DataFrame, cfg: RunConfig, season_length: int, freq: str,
                       model_names: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Re-fit the chosen models on ALL the data and forecast h periods into the future.

    Returns (forecast, fitted, errors): the future forecast with intervals, the in-sample
    fitted values of the StatsForecast and MLForecast models (for residual diagnostics),
    and any per-library error messages.
    """
    sub = RunConfig(**{**cfg.__dict__, "models": model_names})
    specs = split_specs(sub)
    levels = list(cfg.levels) or None
    last = {uid: g["ds"].iloc[-1] for uid, g in df.groupby("unique_id")}
    model_df, lambdas = fit_transform(df, cfg.transform, last)

    fcs, fitted, errors = [], [], {}
    keys = ["unique_id", "ds"]
    for lib in (STATS, ML, NEURAL):
        if not specs[lib]:
            continue
        try:
            if lib == STATS:
                fc, fit = sf_mod.forecast_future(model_df, specs[lib], freq, season_length, cfg.h, levels)
                fitted.append(fit)
            elif lib == ML:
                fc, fit = mlf_mod.forecast_future(model_df, specs[lib], freq, ml_features(cfg), cfg.h, levels)
                fitted.append(fit[["unique_id", "ds", "y"] + list(specs[lib])].copy())
            else:
                full_cfg = RunConfig(**{**cfg.__dict__, "n_windows": 1, "step_size": 1})
                size = nn_input_size(df, full_cfg, season_length) if not cfg.nn_input_size else cfg.nn_input_size
                fc = nf_mod.forecast_future(model_df, specs[lib], freq, cfg.h, size, levels, nn_training(cfg))
            fc = fc.reset_index() if "unique_id" not in fc.columns else fc
            fc["unique_id"] = fc["unique_id"].astype(str)
            fc["ds"] = pd.to_datetime(fc["ds"]).astype("datetime64[ns]")
            fcs.append(fc)
        except Exception as e:
            errors[lib] = f"{type(e).__name__}: {e}"

    forecast = pd.DataFrame(columns=keys)
    if fcs:
        forecast = fcs[0]
        for f in fcs[1:]:
            forecast = forecast.merge(f, on=keys, how="outer")
        forecast = fix_interval_crossing(inverse_frame(forecast, cfg.transform, lambdas))

    fit_df = pd.DataFrame(columns=keys)
    if fitted:
        fit_df = fitted[0]
        for f in fitted[1:]:
            fit_df = fit_df.merge(f.drop(columns="y", errors="ignore"), on=keys, how="outer")
        fit_df["unique_id"] = fit_df["unique_id"].astype(str)
        fit_df = inverse_frame(fit_df, cfg.transform, lambdas, skip=("y",)).drop(columns="y", errors="ignore")
        fit_df["ds"] = pd.to_datetime(fit_df["ds"]).astype("datetime64[ns]")
        fit_df = fit_df.merge(df, on=keys, how="left")
    return forecast, fit_df, errors


def residuals_from(fitted: pd.DataFrame, model: str, uid: str) -> pd.DataFrame:
    """In-sample residuals y - fitted for one model and series (NaNs from warm-up removed)."""
    g = fitted[fitted["unique_id"] == uid]
    if model not in g:
        return pd.DataFrame(columns=["ds", "residual"])
    r = (g["y"] - g[model]).to_numpy(float)
    out = pd.DataFrame({"ds": g["ds"].to_numpy(), "residual": r})
    return out[np.isfinite(out["residual"])].reset_index(drop=True)
