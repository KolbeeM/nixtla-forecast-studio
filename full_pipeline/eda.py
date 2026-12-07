"""
eda.py
Exploratory analysis for one series: decomposition, ACF/PACF, stationarity tests and
transformations. Everything returns plain numbers or DataFrames; ``plots.py`` draws them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


# --------------------------------------------------------------------------- summary
def summary_stats(y: pd.Series) -> Dict[str, float]:
    """A few descriptive numbers for the header of the EDA tab."""
    y = pd.Series(y, dtype=float)
    return {
        "Observations": int(y.size),
        "Mean": float(y.mean()),
        "Std": float(y.std()),
        "Min": float(y.min()),
        "Max": float(y.max()),
        "Zeros": int((y == 0).sum()),
    }


# --------------------------------------------------------------------------- decomposition
def decompose(y: pd.Series, season_length: int, robust: bool = True) -> Optional[pd.DataFrame]:
    """STL decomposition into trend, seasonal and remainder.

    Returns None when there are fewer than two full seasons (STL needs at least that),
    or the series has no seasonality (season_length < 2).
    """
    y = pd.Series(y, dtype=float).reset_index(drop=True)
    if season_length < 2 or len(y) < 2 * season_length + 1:
        return None
    res = STL(y, period=season_length, robust=robust).fit()
    return pd.DataFrame({"observed": y, "trend": res.trend, "seasonal": res.seasonal, "remainder": res.resid})


def strength_of(dec: pd.DataFrame) -> Dict[str, float]:
    """Strength of trend and seasonality (Hyndman & Athanasopoulos, FPP3 section 4.3), 0..1.

    Above ~0.6 the component is strong; below ~0.3 it is weak.
    """
    r = dec["remainder"].var()
    trend = max(0.0, 1 - r / (dec["trend"] + dec["remainder"]).var())
    seas = max(0.0, 1 - r / (dec["seasonal"] + dec["remainder"]).var())
    return {"trend": float(trend), "seasonality": float(seas)}


# --------------------------------------------------------------------------- autocorrelation
def acf_pacf(y: pd.Series, nlags: int) -> Tuple[pd.DataFrame, float]:
    """ACF and PACF up to `nlags`, plus the 95% significance bound (+-1.96/sqrt(n))."""
    y = pd.Series(y, dtype=float).dropna().to_numpy()
    nlags = int(max(1, min(nlags, len(y) // 2 - 1)))
    a = acf(y, nlags=nlags, fft=True)
    p = pacf(y, nlags=nlags, method="ywm")
    bound = 1.96 / np.sqrt(len(y))
    return pd.DataFrame({"lag": np.arange(nlags + 1), "acf": a, "pacf": p}), float(bound)


# --------------------------------------------------------------------------- stationarity
@dataclass
class StationarityResult:
    adf_stat: float
    adf_p: float
    kpss_stat: float
    kpss_p: float
    verdict: str          # one-line verdict
    explanation: str      # plain-language paragraph
    suggestion: str       # what to try next


def stationarity_tests(y: pd.Series) -> StationarityResult:
    """Run ADF and KPSS and combine them into a plain-language verdict.

    The two tests have opposite null hypotheses, which is why they are read together:
      ADF   H0: the series has a unit root (NOT stationary).  p < 0.05 -> stationary.
      KPSS  H0: the series IS stationary.                     p < 0.05 -> not stationary.
    """
    y = pd.Series(y, dtype=float).dropna().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # KPSS warns when p is outside its lookup table
        adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")

    adf_says_stat = adf_p < 0.05
    kpss_says_stat = kpss_p >= 0.05
    if adf_says_stat and kpss_says_stat:
        verdict = "Stationary"
        expl = ("Both tests agree: the series moves around a stable mean, so its statistical "
                "properties do not change over time.")
        sugg = "No differencing needed. ARIMA will likely pick d = 0."
    elif not adf_says_stat and not kpss_says_stat:
        verdict = "Not stationary"
        expl = ("Both tests agree: the level of the series drifts (a trend or a random walk), "
                "so the past mean is a poor guide to the future mean.")
        sugg = "Difference it once (toggle 'Difference' below) and test again. AutoARIMA will do this for you (d >= 1)."
    elif adf_says_stat and not kpss_says_stat:
        verdict = "Difference-stationary (mixed)"
        expl = ("ADF rejects a unit root but KPSS rejects stationarity: typical of a series that "
                "is stationary only after removing the change in level.")
        sugg = "Try one difference; check that the ACF then dies out quickly."
    else:
        verdict = "Trend-stationary (mixed)"
        expl = ("ADF cannot reject a unit root but KPSS does not reject stationarity: the tests "
                "lack power here, often because the series is short.")
        sugg = "Look at the plot and ACF. A deterministic trend can be handled with drift or detrending."
    return StationarityResult(float(adf_stat), float(adf_p), float(kpss_stat), float(kpss_p), verdict, expl, sugg)


# --------------------------------------------------------------------------- transformations
def boxcox_lambda(y: np.ndarray) -> float:
    """Maximum-likelihood Box-Cox lambda (needs strictly positive data)."""
    y = np.asarray(y, float)
    if (y <= 0).any():
        raise ValueError("Box-Cox needs every value to be above 0.")
    _, lam = sps.boxcox(y)
    return float(lam)


def apply_transform(y: np.ndarray, kind: str, lam: Optional[float] = None) -> np.ndarray:
    """Forward transform: 'none', 'log' (log1p-safe needs y > -1; plain log needs y > 0) or 'boxcox'."""
    y = np.asarray(y, float)
    if kind == "none":
        return y
    if kind == "log":
        if (y <= 0).any():
            raise ValueError("The log transform needs every value to be above 0.")
        return np.log(y)
    if kind == "boxcox":
        if (y <= 0).any():
            raise ValueError("Box-Cox needs every value to be above 0.")
        lam = boxcox_lambda(y) if lam is None else lam
        return np.log(y) if abs(lam) < 1e-8 else (y ** lam - 1) / lam
    raise ValueError(f"Unknown transform '{kind}'")


def invert_transform(z: np.ndarray, kind: str, lam: Optional[float] = None) -> np.ndarray:
    """Inverse of apply_transform. Monotone, so it also maps interval bounds correctly."""
    z = np.asarray(z, float)
    if kind == "none":
        return z
    if kind == "log":
        return np.exp(z)
    if kind == "boxcox":
        if abs(lam) < 1e-8:
            return np.exp(z)
        base = np.maximum(lam * z + 1, 1e-12)   # guard: outside the domain -> ~0
        return base ** (1 / lam)
    raise ValueError(f"Unknown transform '{kind}'")


def difference(y: np.ndarray, lag: int = 1) -> np.ndarray:
    """y_t - y_{t-lag}; the first `lag` values are NaN."""
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    out[lag:] = y[lag:] - y[:-lag]
    return out
