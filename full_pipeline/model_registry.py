"""
model_registry.py
One catalogue of every model the app offers: which Nixtla library runs it, the key the
library module understands, a one-line description and a link to its documentation.

The UI builds its checkboxes from this table and ``backtest.py`` routes each selected
model to the right library, so adding a model means adding one entry here (and, if it
is new to the library, one branch in that library's ``_create_model``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

STATS = "StatsForecast"
ML = "MLForecast"
NEURAL = "NeuralForecast"
LIBRARIES = [STATS, ML, NEURAL]

_SF = "https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html"
_MLF = "https://nixtlaverse.nixtla.io/mlforecast/"
_NF = "https://nixtlaverse.nixtla.io/neuralforecast/models"


@dataclass(frozen=True)
class ModelInfo:
    name: str            # display name and column name in every output table
    library: str         # STATS / ML / NEURAL
    key: str             # model_type understood by the library module
    description: str
    docs: str
    strategy: str        # how it produces an h-step forecast (for the "three horizons" story)
    params: Dict = field(default_factory=dict)


CATALOG: Dict[str, ModelInfo] = {m.name: m for m in [
    # ---------------------------------------------------------------- StatsForecast
    ModelInfo("SeasonalNaive", STATS, "seasonal_naive",
              "Repeats the value from one season ago. The benchmark every model must beat.",
              f"{_SF}#seasonalnaive", "Recursive (trivially)"),
    ModelInfo("Naive", STATS, "naive",
              "Repeats the last value. The benchmark for series without seasonality.",
              f"{_SF}#naive", "Recursive (trivially)"),
    ModelInfo("RWDrift", STATS, "rw_drift",
              "Random walk with drift: the last value plus the average historical change.",
              f"{_SF}#randomwalkwithdrift", "Recursive (trivially)"),
    ModelInfo("AutoARIMA", STATS, "auto_arima",
              "Searches (p,d,q)(P,D,Q) by AICc, Hyndman-Khandakar style.",
              f"{_SF}#autoarima", "Recursive multi-step"),
    ModelInfo("AutoETS", STATS, "auto_ets",
              "Exponential smoothing: picks error, trend and season types (Holt-Winters family) by AICc.",
              f"{_SF}#autoets", "Recursive multi-step"),
    ModelInfo("AutoTheta", STATS, "auto_theta",
              "Theta method (M3 competition winner) with automatic variant selection.",
              f"{_SF}#autotheta", "Recursive multi-step"),
    ModelInfo("ARIMA", STATS, "arima",
              "ARIMA with the (p,d,q)(P,D,Q) orders you choose in the Model tab.",
              f"{_SF}#arima", "Recursive multi-step"),
    # ---------------------------------------------------------------- MLForecast
    ModelInfo("LightGBM", ML, "lightgbm",
              "Gradient-boosted trees on lag, rolling-mean and calendar features.",
              "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html",
              "Recursive (one model, fed its own forecasts)"),
    ModelInfo("XGBoost", ML, "xgboost",
              "Gradient-boosted trees (XGBoost) on the same features.",
              "https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor",
              "Recursive (one model, fed its own forecasts)"),
    ModelInfo("RandomForest", ML, "random_forest",
              "Averages many decision trees trained on bootstrap samples.",
              "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html",
              "Recursive (one model, fed its own forecasts)"),
    ModelInfo("LinearRegression", ML, "linear",
              "Ordinary least squares on the lag features: an AR model in ML clothing.",
              "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html",
              "Recursive (one model, fed its own forecasts)"),
    # ---------------------------------------------------------------- NeuralForecast
    ModelInfo("NHITS", NEURAL, "nhits",
              "Stacks of MLPs that forecast at several time scales, then interpolate.",
              f"{_NF}.nhits.html", "Multi-output (all h steps at once)"),
    ModelInfo("NBEATS", NEURAL, "nbeats",
              "Interpretable trend + seasonality basis expansion with MLP blocks.",
              f"{_NF}.nbeats.html", "Multi-output (all h steps at once)"),
    ModelInfo("MLP", NEURAL, "mlp",
              "A plain feed-forward network on the last input_size values.",
              f"{_NF}.mlp.html", "Multi-output (all h steps at once)"),
    ModelInfo("LSTM", NEURAL, "lstm",
              "Long short-term memory recurrent network with an MLP decoder.",
              f"{_NF}.lstm.html", "Multi-output (all h steps at once)"),
    ModelInfo("GRU", NEURAL, "gru",
              "Gated recurrent unit network: a lighter LSTM.",
              f"{_NF}.gru.html", "Multi-output (all h steps at once)"),
    ModelInfo("RNN", NEURAL, "rnn",
              "Elman recurrent network: the simplest recurrent model.",
              f"{_NF}.rnn.html", "Multi-output (all h steps at once)"),
    ModelInfo("TCN", NEURAL, "tcn",
              "Temporal convolutional network with dilated causal convolutions.",
              f"{_NF}.tcn.html", "Multi-output (all h steps at once)"),
]}

DEFAULT_SELECTION = ["SeasonalNaive", "AutoARIMA", "AutoETS", "LightGBM", "NHITS"]


def models_for(library: str) -> List[str]:
    return [n for n, m in CATALOG.items() if m.library == library]


def library_of(names: List[str]) -> Dict[str, str]:
    """Model name -> library name, for the leaderboard's Library column."""
    out = {}
    for n in names:
        base = n.split("_seed")[0]
        if base in CATALOG:
            out[n] = CATALOG[base].library
    return out


def benchmark_for(season_length: int) -> str:
    """SeasonalNaive for seasonal data, Naive otherwise."""
    return "SeasonalNaive" if season_length > 1 else "Naive"
