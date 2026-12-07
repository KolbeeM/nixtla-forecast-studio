"""
evaluation.py
Metrics, the leaderboard, interval coverage and residual tests.

Input everywhere is the long cross-validation frame produced by ``backtest.py``:

    unique_id | ds | cutoff | y | <model> | <model>-lo-80 | <model>-hi-80 | ...

One *window* is one (unique_id, cutoff) pair: a model is trained on everything up to
``cutoff`` and forecasts the next ``h`` periods. Metrics are computed per window and
then averaged, so every window counts the same no matter how long it is.

Metrics
-------
MAE    mean |error|                         same units as y; robust, easy to explain
RMSE   sqrt(mean error^2)                   same units; punishes big misses more
MAPE   mean |error / y| x 100               percent; undefined when y = 0 (those rows skipped)
sMAPE  mean 2|error| / (|y|+|yhat|) x 100   percent, bounded 0..200, handles y near 0
MASE   MAE / in-sample MAE of the seasonal naive forecast
       < 1 means better than "same as last season" on the training data.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

METRICS = ["MAE", "RMSE", "MAPE", "sMAPE", "MASE"]

METRIC_HELP = {
    "MAE": "Mean absolute error, in the units of your data. Lower is better.",
    "RMSE": "Root mean squared error, in the units of your data. Punishes large misses. Lower is better.",
    "MAPE": "Mean absolute percentage error. 5 means off by 5% on average. Skips rows where the actual is 0.",
    "sMAPE": "Symmetric MAPE (0 to 200). Behaves better than MAPE when actuals are near 0.",
    "MASE": "MAE divided by the seasonal-naive MAE on the training data. Below 1 beats the naive rule.",
}

_ID_COLS = {"unique_id", "ds", "cutoff", "y"}


def model_columns(cv: pd.DataFrame) -> List[str]:
    """Point-forecast columns in a CV frame (everything except ids and interval bounds)."""
    return [c for c in cv.columns if c not in _ID_COLS and "-lo-" not in c and "-hi-" not in c]


# --------------------------------------------------------------------------- single-array metrics
def _mae(e: np.ndarray) -> float:
    return float(np.mean(np.abs(e)))


def _rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def _mape(y: np.ndarray, yhat: np.ndarray) -> float:
    mask = y != 0
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def _smape(y: np.ndarray, yhat: np.ndarray) -> float:
    denom = np.abs(y) + np.abs(yhat)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(y[mask] - yhat[mask]) / denom[mask]) * 100)


def naive_scale(history: np.ndarray, season_length: int) -> float:
    """In-sample MAE of the seasonal naive forecast (falls back to naive if too short)."""
    m = season_length if len(history) > season_length else 1
    if len(history) <= m:
        return np.nan
    scale = float(np.mean(np.abs(history[m:] - history[:-m])))
    return scale if scale > 0 else np.nan


def point_metrics(y: np.ndarray, yhat: np.ndarray, scale: float = np.nan) -> Dict[str, float]:
    """All five metrics for one window."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    if len(y) == 0:
        return {m: np.nan for m in METRICS}
    e = y - yhat
    mae = _mae(e)
    return {
        "MAE": mae,
        "RMSE": _rmse(e),
        "MAPE": _mape(y, yhat),
        "sMAPE": _smape(y, yhat),
        "MASE": mae / scale if scale and np.isfinite(scale) else np.nan,
    }


# --------------------------------------------------------------------------- per-window table
def window_metrics(cv: pd.DataFrame, train_df: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """Metrics for every (model, series, window).

    ``train_df`` is the full history [unique_id, ds, y]; for each window the MASE scale
    is computed only from data up to that window's cutoff, so no future data leaks in.
    """
    rows = []
    models = model_columns(cv)
    hist = {uid: g.sort_values("ds") for uid, g in train_df.groupby("unique_id")}
    for (uid, cutoff), g in cv.groupby(["unique_id", "cutoff"], sort=True):
        h = hist[uid]
        scale = naive_scale(h.loc[h["ds"] <= cutoff, "y"].to_numpy(float), season_length)
        for m in models:
            row = {"model": m, "unique_id": uid, "cutoff": cutoff}
            row.update(point_metrics(g["y"].to_numpy(), g[m].to_numpy(), scale))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- leaderboard
def leaderboard(
    wm: pd.DataFrame,
    rank_by: str = "MASE",
    benchmark: Optional[str] = None,
    library_of: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Average the window metrics per model, rank them and compare to the benchmark.

    Columns: Rank, Model, Library, the five metrics (mean over windows), '<rank_by> std'
    (how much the score moves between windows), 'Wins' (windows where the model was the
    best one) and 'vs benchmark' (% lower error than the benchmark on `rank_by`).
    """
    if wm.empty:
        return pd.DataFrame()
    if rank_by not in METRICS:
        raise ValueError(f"rank_by must be one of {METRICS}")
    if wm[rank_by].isna().all():
        rank_by = "MAE"   # e.g. MAPE with all-zero actuals

    agg = wm.groupby("model")[METRICS].mean()
    agg[f"{rank_by} std"] = wm.groupby("model")[rank_by].std().fillna(0.0)

    # Wins: in how many windows was this model the best?
    best = wm.loc[wm.groupby(["unique_id", "cutoff"])[rank_by].idxmin().dropna()]
    agg["Wins"] = best["model"].value_counts().reindex(agg.index).fillna(0).astype(int)
    agg["Windows"] = wm.groupby("model").size()

    if benchmark and benchmark in agg.index:
        base = agg.loc[benchmark, rank_by]
        agg["vs benchmark"] = (1 - agg[rank_by] / base) * 100 if base else np.nan
    agg = agg.sort_values(rank_by)
    agg = agg.reset_index().rename(columns={"model": "Model"})
    agg.insert(0, "Rank", np.arange(1, len(agg) + 1))
    if library_of:
        agg.insert(2, "Library", agg["Model"].map(library_of).fillna(""))
    agg.attrs["rank_by"] = rank_by
    return agg


def metrics_by_horizon(cv: pd.DataFrame, metric: str = "MAE") -> pd.DataFrame:
    """Error by step ahead (1..h), averaged over windows: shows how fast each model degrades."""
    df = cv.sort_values(["unique_id", "cutoff", "ds"]).copy()
    df["step"] = df.groupby(["unique_id", "cutoff"]).cumcount() + 1
    out = {}
    for m in model_columns(cv):
        e = df["y"] - df[m]
        if metric == "RMSE":
            out[m] = (e ** 2).groupby(df["step"]).mean() ** 0.5
        elif metric in ("MAPE", "sMAPE"):
            if metric == "MAPE":
                v = (e.abs() / df["y"].abs()).where(df["y"] != 0) * 100
            else:
                v = 2 * e.abs() / (df["y"].abs() + df[m].abs()) * 100
            out[m] = v.groupby(df["step"]).mean()
        else:
            out[m] = e.abs().groupby(df["step"]).mean()
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- intervals
def interval_coverage(cv: pd.DataFrame, levels: Iterable[int]) -> pd.DataFrame:
    """How often the actual falls inside each model's interval, next to the nominal level.

    A well-calibrated 80% interval contains about 80% of the actuals. Much lower means the
    model is over-confident; much higher means the bands are wider than they need to be.
    """
    rows = []
    for m in model_columns(cv):
        row = {"Model": m}
        for lv in levels:
            lo, hi = f"{m}-lo-{lv}", f"{m}-hi-{lv}"
            if lo in cv and hi in cv and cv[lo].notna().any():
                inside = (cv["y"] >= cv[lo]) & (cv["y"] <= cv[hi])
                row[f"{lv}% coverage"] = float(inside[cv[lo].notna()].mean() * 100)
                row[f"{lv}% avg width"] = float((cv[hi] - cv[lo]).mean())
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- residual tests
def ljung_box(residuals: np.ndarray, lags: int = 10) -> Dict[str, float]:
    """Ljung-Box test for leftover autocorrelation in residuals.

    p > 0.05: no evidence of autocorrelation left (the model captured the pattern).
    p <= 0.05: the residuals still have structure the model missed.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = np.asarray(residuals, float)
    r = r[np.isfinite(r)]
    lags = max(1, min(lags, len(r) // 2 - 1))
    if len(r) < 8:
        return {"lags": lags, "stat": np.nan, "pvalue": np.nan}
    res = acorr_ljungbox(r, lags=[lags], return_df=True)
    return {"lags": lags, "stat": float(res["lb_stat"].iloc[0]), "pvalue": float(res["lb_pvalue"].iloc[0])}
