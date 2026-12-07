"""
config.py
Every setting of a run in one dataclass, saved to and loaded from JSON.

The sidebar writes a RunConfig, ``backtest.py`` reads it, and the "Save configuration"
button downloads it as JSON. Loading a JSON file validates every field and falls back to
the default (with a warning) for anything missing or out of range, so a hand-edited or
old file never crashes the app.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

from model_registry import CATALOG, DEFAULT_SELECTION

CONFIG_VERSION = 1
TRANSFORMS = ["none", "log", "boxcox"]
RANK_METRICS = ["MASE", "MAE", "RMSE", "MAPE", "sMAPE"]
SCALERS = ["robust", "standard", "minmax", "identity"]


@dataclass
class RunConfig:
    # Data
    date_col: Optional[str] = None
    target_col: Optional[str] = None
    id_col: Optional[str] = None
    missing: str = "interpolate"
    freq: Optional[str] = None          # None = infer
    season_length: Optional[int] = None  # None = from frequency
    last_n: int = 0                     # 0 = use all the history

    # Back-test
    h: int = 12
    n_windows: int = 3
    step_size: int = 12
    levels: List[int] = field(default_factory=lambda: [80, 95])
    rank_by: str = "MASE"
    transform: str = "none"

    # Models
    models: List[str] = field(default_factory=lambda: list(DEFAULT_SELECTION))
    arima_order: Tuple[int, int, int] = (1, 1, 1)
    arima_seasonal_order: Tuple[int, int, int] = (0, 1, 1)

    # MLForecast features
    ml_lags: List[int] = field(default_factory=lambda: [1, 2, 3, 12])
    ml_rolling_window: int = 12
    ml_date_features: List[str] = field(default_factory=lambda: ["month"])
    ml_difference: bool = True

    # NeuralForecast training
    nn_max_steps: int = 300
    nn_learning_rate: float = 1e-3
    nn_scaler: str = "robust"
    nn_input_size: int = 0              # 0 = automatic
    nn_seed: int = 42
    nn_refit: bool = False

    # ------------------------------------------------------------------ helpers
    def to_json(self) -> str:
        d = asdict(self)
        d["arima_order"] = list(self.arima_order)
        d["arima_seasonal_order"] = list(self.arima_seasonal_order)
        return json.dumps({"app": "nixtla-forecast-studio", "version": CONFIG_VERSION, "config": d}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> Tuple["RunConfig", List[str]]:
        """Parse and validate. Returns (config, warnings). Raises ValueError if it is not JSON."""
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"The file is not valid JSON ({e.msg}, line {e.lineno}).") from e
        if not isinstance(payload, dict):
            raise ValueError("The configuration must be a JSON object.")
        data = payload.get("config", payload)
        default = cls()
        warns: List[str] = []
        kwargs: Dict[str, Any] = {}
        known = {f.name for f in fields(cls)}
        for key in data:
            if key not in known:
                warns.append(f"Ignored unknown setting '{key}'.")
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            ok, value = _validate(f.name, value)
            if ok:
                kwargs[f.name] = value
            else:
                warns.append(f"'{f.name}' = {data[f.name]!r} is not valid; using the default "
                             f"{getattr(default, f.name)!r}.")
        cfg = cls(**kwargs)
        unknown_models = [m for m in cfg.models if m not in CATALOG]
        if unknown_models:
            warns.append(f"Unknown model(s) skipped: {', '.join(unknown_models)}.")
            cfg.models = [m for m in cfg.models if m in CATALOG]
        return cfg, warns


def _validate(name: str, v: Any) -> Tuple[bool, Any]:
    """Type and range checks for one field. Returns (ok, cleaned value)."""
    try:
        if name in ("date_col", "target_col", "id_col", "freq"):
            return (v is None or isinstance(v, str)), v
        if name == "missing":
            return v in ("interpolate", "ffill", "zero", "drop"), v
        if name in ("season_length",):
            return (v is None or (int(v) >= 1)), (None if v is None else int(v))
        if name in ("h", "n_windows", "step_size"):
            return 1 <= int(v) <= 1000, int(v)
        if name in ("last_n", "nn_input_size"):
            return int(v) >= 0, int(v)
        if name == "levels":
            vals = sorted({int(x) for x in v})
            return all(50 <= x <= 99 for x in vals), vals
        if name == "rank_by":
            return v in RANK_METRICS, v
        if name == "transform":
            return v in TRANSFORMS, v
        if name == "models":
            return isinstance(v, list) and all(isinstance(x, str) for x in v), list(v)
        if name in ("arima_order", "arima_seasonal_order"):
            t = tuple(int(x) for x in v)
            return len(t) == 3 and all(0 <= x <= 5 for x in t), t
        if name == "ml_lags":
            vals = sorted({int(x) for x in v})
            return len(vals) > 0 and all(x >= 1 for x in vals), vals
        if name == "ml_rolling_window":
            return int(v) >= 0, int(v)
        if name == "ml_date_features":
            return isinstance(v, list), [str(x) for x in v]
        if name in ("ml_difference", "nn_refit"):
            return isinstance(v, bool), v
        if name == "nn_max_steps":
            return 10 <= int(v) <= 5000, int(v)
        if name == "nn_learning_rate":
            return 1e-6 <= float(v) <= 1.0, float(v)
        if name == "nn_scaler":
            return v in SCALERS, v
        if name == "nn_seed":
            return int(v) >= 0, int(v)
    except (TypeError, ValueError):
        return False, v
    return False, v
