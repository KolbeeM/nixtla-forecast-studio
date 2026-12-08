"""
data_loading.py
Reading, validating and cleaning a user's CSV into Nixtla's long format.

Every Nixtla library wants the same three columns: ``unique_id`` (which series),
``ds`` (the timestamp) and ``y`` (the target). This module turns whatever the user
uploads into that frame, or raises a ``DataError`` whose message is written for the
person using the app, not for a developer.

Steps, in order (each one is reported back so the UI can show what happened):
1. Read the CSV (delimiter sniffed, two encodings tried).
2. Parse the date column, coerce the target to numbers.
3. Sort by time; average duplicate timestamps.
4. Infer the frequency and fill gaps in the calendar so the series is regular.
5. Fill missing values with the method the user picked (drop, ffill, interpolate, zero).
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

MISSING_METHODS = {
    "interpolate": "Linear interpolation between neighbours",
    "ffill": "Carry the last value forward",
    "zero": "Fill with 0 (for counts, e.g. sales)",
    "drop": "Drop the rows (then the calendar has gaps)",
}

# Base pandas offset -> (season length, readable name)
_SEASONALITY = {
    "h": (24, "Hourly"),
    "D": (7, "Daily"),
    "B": (5, "Business daily"),
    "W": (52, "Weekly"),
    "MS": (12, "Monthly"),
    "ME": (12, "Monthly"),
    "M": (12, "Monthly"),
    "QS": (4, "Quarterly"),
    "QE": (4, "Quarterly"),
    "Q": (4, "Quarterly"),
    "YS": (1, "Yearly"),
    "YE": (1, "Yearly"),
    "Y": (1, "Yearly"),
    "min": (60, "Minutely"),
}

FREQUENCY_CHOICES = {
    "Hourly": "h",
    "Daily": "D",
    "Business daily": "B",
    "Weekly": "W-SUN",
    "Monthly (start)": "MS",
    "Monthly (end)": "ME",
    "Quarterly (start)": "QS",
    "Quarterly (end)": "QE",
    "Yearly (start)": "YS",
    "Yearly (end)": "YE",
}


class DataError(ValueError):
    """A problem with the user's data, with a message meant for the user."""


@dataclass
class PreparedData:
    """The cleaned long frame plus everything the UI needs to describe it."""

    df: pd.DataFrame                    # columns: unique_id, ds, y
    freq: str                           # pandas offset alias, e.g. 'MS'
    season_length: int
    freq_label: str
    notes: List[str] = field(default_factory=list)   # what was done to the data

    @property
    def n_series(self) -> int:
        return self.df["unique_id"].nunique()

    @property
    def min_series_length(self) -> int:
        return int(self.df.groupby("unique_id").size().min())


# --------------------------------------------------------------------------- reading
def read_csv_safely(source) -> pd.DataFrame:
    """Read an uploaded file (or path / bytes) into a DataFrame.

    Sniffs the delimiter (comma, semicolon, tab) and falls back from UTF-8 to
    Latin-1. Raises DataError with a readable message instead of a parser trace.
    """
    if hasattr(source, "getvalue"):
        raw = source.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    else:
        with open(source, "rb") as fh:
            raw = fh.read()

    if not raw or not raw.strip():
        raise DataError("The file is empty.")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as e:
            last_error = e
            continue
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as e:  # pandas raises several types for broken files
            last_error = e
            continue
        df.columns = [str(c).strip() for c in df.columns]
        if df.empty:
            raise DataError("The file has a header but no rows of data.")
        if df.shape[1] < 2:
            raise DataError(
                "Only one column was found. The file needs at least a date column and a "
                "numeric column, separated by commas, semicolons or tabs."
            )
        return df

    raise DataError(
        "This file could not be read as a CSV. Check that it is a plain-text CSV "
        f"(not an Excel file renamed to .csv). Details: {last_error}"
    )


# --------------------------------------------------------------------------- column detection
def _date_parse_rate(s: pd.Series) -> float:
    """Share of non-empty values that parse as dates."""
    s = s.dropna()
    if s.empty:
        return 0.0
    if pd.api.types.is_datetime64_any_dtype(s):
        return 1.0
    if pd.api.types.is_numeric_dtype(s):
        # Plain numbers are only dates if they look like years (e.g. 1990..2100)
        if s.between(1800, 2200).all() and (s % 1 == 0).all():
            return 1.0
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s.astype(str), errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def detect_date_columns(df: pd.DataFrame, threshold: float = 0.9) -> List[str]:
    """Columns where at least `threshold` of the values parse as dates. Best guess first."""
    scored = [(c, _date_parse_rate(df[c])) for c in df.columns]
    hits = [c for c, r in scored if r >= threshold]
    # Prefer names that look like dates
    keywords = ("date", "time", "ds", "month", "period", "day", "week", "year")
    hits.sort(key=lambda c: (not any(k in c.lower() for k in keywords)))
    return hits


def detect_numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Columns where at least 90% of the values are numbers (after removing , $ % signs)."""
    exclude = set(exclude or [])
    out = []
    for c in df.columns:
        if c in exclude:
            continue
        num = _to_numeric(df[c])
        nonnull = df[c].notna().sum()
        if nonnull and num.notna().sum() / nonnull >= 0.9:
            out.append(c)
    return out


def detect_id_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Text-like columns with a handful of repeated values: candidates for unique_id."""
    exclude = set(exclude or [])
    out = []
    for c in df.columns:
        if c in exclude:
            continue
        n = df[c].nunique(dropna=True)
        if 1 < n <= max(2, len(df) // 4) and not pd.api.types.is_float_dtype(df[c]):
            out.append(c)
    return out


def _to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = s.astype(str).str.replace(r"[,\s$%€£]", "", regex=True).replace({"": np.nan, "nan": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s.astype("Int64").astype(str), format="%Y", errors="coerce")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(s.astype(str), errors="coerce", format="mixed")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out


# --------------------------------------------------------------------------- frequency
def infer_frequency(ds: pd.Series) -> Optional[str]:
    """Guess the pandas frequency of a sorted, unique date series.

    Tries pandas' own infer_freq on the whole series, then on its last 50 dates,
    then falls back to the most common spacing between dates.
    """
    ds = pd.Series(pd.to_datetime(ds)).drop_duplicates().sort_values().reset_index(drop=True)
    if len(ds) < 3:
        return None
    for chunk in (ds, ds.iloc[-50:]):
        try:
            f = pd.infer_freq(chunk)
        except (ValueError, TypeError):
            f = None
        if f:
            return _normalise_freq(f)
    days = ds.diff().dropna().dt.total_seconds().mode().iloc[0] / 86400
    if days < 1:
        return "h"
    if 0.9 <= days <= 1.1 and (ds.dt.weekday >= 5).mean() < 0.01:
        return "B"  # weekdays only (e.g. stock prices): business days, holidays become gaps
    for lo, hi, f in ((0.9, 1.1, "D"), (6.5, 7.5, "W-SUN"), (27, 32, "MS"), (88, 93, "QS"), (360, 370, "YS")):
        if lo <= days <= hi:
            if f == "MS" and (ds.dt.is_month_end.mean() > 0.8):
                return "ME"
            return f
    return None


def _normalise_freq(freq: str) -> str:
    """Map legacy aliases (M, Q, A, H, T) to the names pandas >= 2.2 expects."""
    mapping = {"M": "ME", "Q": "QE", "A": "YE", "Y": "YE", "H": "h", "T": "min", "AS": "YS"}
    base, _, anchor = freq.partition("-")
    base = mapping.get(base, base)
    return f"{base}-{anchor}" if anchor else base


def season_length_for(freq: str) -> Tuple[int, str]:
    """Default season length and a readable label for a frequency alias."""
    base = freq.split("-")[0].lstrip("0123456789") or freq
    return _SEASONALITY.get(base, (1, freq))


# --------------------------------------------------------------------------- the main entry point
def prepare_series(
    raw: pd.DataFrame,
    date_col: str,
    target_col: str,
    id_col: Optional[str] = None,
    missing: str = "interpolate",
    freq: Optional[str] = None,
) -> PreparedData:
    """Turn the user's frame into a clean Nixtla long frame [unique_id, ds, y].

    Parameters
    ----------
    raw : the uploaded DataFrame
    date_col, target_col : the columns the user picked
    id_col : optional column that identifies several series (for global models)
    missing : one of MISSING_METHODS
    freq : force a frequency; None infers it

    Raises
    ------
    DataError with a user-facing message when the data cannot be used.
    """
    notes: List[str] = []
    for col, role in ((date_col, "date"), (target_col, "target")):
        if col not in raw.columns:
            raise DataError(f"The {role} column '{col}' is not in the file.")
    if date_col == target_col:
        raise DataError("The date column and the target column must be different.")
    if missing not in MISSING_METHODS:
        raise DataError(f"Unknown missing-value method '{missing}'.")

    ds = _to_datetime(raw[date_col])
    bad_dates = int(ds.isna().sum() - raw[date_col].isna().sum())
    if ds.notna().mean() < 0.5:
        raise DataError(
            f"'{date_col}' does not look like a date column: most of its values could not "
            "be read as dates (for example '2024-01-31' or '01/31/2024')."
        )
    y = _to_numeric(raw[target_col])
    nonnull = raw[target_col].notna().sum()
    if nonnull == 0 or y.notna().sum() / max(nonnull, 1) < 0.5:
        example = raw[target_col].dropna().astype(str).head(3).tolist()
        raise DataError(
            f"'{target_col}' is not numeric (values look like {example}). Pick a column "
            "of numbers as the target."
        )
    text_vals = int(y.isna().sum() - raw[target_col].isna().sum())
    if text_vals > 0:
        notes.append(f"{text_vals} non-numeric value(s) in '{target_col}' were treated as missing.")

    df = pd.DataFrame({
        "unique_id": raw[id_col].astype(str) if id_col else "series_1",
        "ds": ds,
        "y": y,
    })
    if bad_dates > 0:
        notes.append(f"Dropped {bad_dates} row(s) whose date could not be read.")
    df = df.dropna(subset=["ds"])

    # Duplicated timestamps -> average them (common when the CSV has several rows per day)
    dup = int(df.duplicated(["unique_id", "ds"]).sum())
    if dup:
        df = df.groupby(["unique_id", "ds"], as_index=False)["y"].mean()
        notes.append(f"Averaged {dup} duplicated timestamp(s).")
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Frequency
    if freq is None:
        longest = df.groupby("unique_id").size().idxmax()
        freq = infer_frequency(df.loc[df["unique_id"] == longest, "ds"])
        if freq is None:
            raise DataError(
                "The time step between rows could not be worked out (the dates are irregular). "
                "Pick the frequency by hand in the sidebar."
            )
        notes.append(f"Detected frequency: {freq}.")
    else:
        freq = _normalise_freq(freq)

    # Snap dates onto the frequency grid, then fill calendar gaps so every series is regular
    df = _regularise(df, freq, notes)

    # Missing values
    n_missing = int(df["y"].isna().sum())
    if n_missing:
        df = _fill_missing(df, missing)
        notes.append(f"{n_missing} missing value(s): {MISSING_METHODS[missing].lower()}.")
    df = df.dropna(subset=["y"]).reset_index(drop=True)

    if df.empty:
        raise DataError("No usable rows are left after cleaning.")
    if not np.isfinite(df["y"]).all():
        raise DataError(f"'{target_col}' contains infinite values.")
    if df.groupby("unique_id")["y"].nunique().max() <= 1:
        raise DataError(f"'{target_col}' is constant: there is nothing to forecast.")

    season_length, label = season_length_for(freq)
    return PreparedData(df=df, freq=freq, season_length=season_length, freq_label=label, notes=notes)


def _regularise(df: pd.DataFrame, freq: str, notes: List[str]) -> pd.DataFrame:
    """Put every series on a complete, regular calendar (missing dates get y = NaN)."""
    offset = pd.tseries.frequencies.to_offset(freq)
    pieces = []
    snapped_total = 0
    for uid, g in df.groupby("unique_id", sort=False):
        # Snap e.g. 2024-01-15 onto 2024-01-01 for 'MS' so dates line up with the grid
        snapped = g["ds"].dt.to_period(offset).dt.to_timestamp(how="start") if _is_period_like(freq) else g["ds"]
        if _is_period_like(freq) and freq.startswith(("ME", "QE", "YE")):
            snapped = g["ds"].dt.to_period(offset).dt.to_timestamp(how="end").dt.normalize()
        snapped_total += int((snapped != g["ds"]).sum())
        g = g.assign(ds=snapped).groupby("ds", as_index=False)["y"].mean()
        full = pd.date_range(g["ds"].min(), g["ds"].max(), freq=freq)
        if len(full) > 50 * max(len(g), 1):
            raise DataError(
                f"With frequency '{freq}' the series would need {len(full):,} timestamps for "
                f"{len(g):,} rows. The frequency is probably wrong: pick it in the sidebar."
            )
        g = g.set_index("ds").reindex(full).rename_axis("ds").reset_index()
        g.insert(0, "unique_id", uid)
        pieces.append(g)
    out = pd.concat(pieces, ignore_index=True)
    added = len(out) - len(df)
    if snapped_total:
        notes.append(f"Aligned {snapped_total} date(s) to the {freq} calendar.")
    if added > 0:
        why = " (on trading-day data these are market holidays)" if freq == "B" else ""
        notes.append(f"Added {added} missing date(s) to make the calendar regular{why}.")
    return out


def _is_period_like(freq: str) -> bool:
    return freq.split("-")[0] in {"MS", "ME", "QS", "QE", "YS", "YE"}


def _fill_missing(df: pd.DataFrame, method: str) -> pd.DataFrame:
    g = df.groupby("unique_id", group_keys=False)["y"]
    if method == "interpolate":
        df["y"] = g.transform(lambda s: s.interpolate(limit_direction="both"))
    elif method == "ffill":
        df["y"] = g.transform(lambda s: s.ffill().bfill())
    elif method == "zero":
        df["y"] = df["y"].fillna(0.0)
    elif method == "drop":
        df = df.dropna(subset=["y"])
    return df


def filter_last_n(df: pd.DataFrame, last_n: Optional[int]) -> pd.DataFrame:
    """Keep the last N periods of every series (None or 0 keeps everything)."""
    if not last_n:
        return df
    return df.groupby("unique_id", group_keys=False).tail(int(last_n)).reset_index(drop=True)


def check_backtest_feasible(
    df: pd.DataFrame, h: int, n_windows: int, step_size: int, min_train: int
) -> None:
    """Raise DataError if the shortest series is too short for the requested back-test.

    The first back-test window needs at least `min_train` points of history before its cutoff,
    and the windows together cover h + (n_windows - 1) * step_size points at the end.
    """
    shortest = int(df.groupby("unique_id").size().min())
    needed = min_train + h + (n_windows - 1) * step_size
    if shortest < needed:
        max_windows = (shortest - min_train - h) // step_size + 1
        max_h = shortest - min_train
        if max_windows >= 1:
            hint = f"Try {max_windows} window(s) or a shorter horizon."
        elif max_h >= 1:
            hint = f"Try 1 window with a horizon of at most {max_h}."
        else:
            hint = (f"This series is too short to back-test: upload at least {min_train + h} "
                    f"observations, or use a shorter horizon.")
        raise DataError(
            f"Not enough data: the shortest series has {shortest} points but this back-test needs "
            f"{needed} ({min_train} to train on before the first window + horizon {h} + "
            f"{n_windows - 1} more window(s) of {step_size}). {hint}"
        )
