"""
plots.py
Every chart in the app, as Plotly figures. No Streamlit in here, so the figures can also be
used from a notebook.

Colour rules (kept the same everywhere so a model is recognisable across charts):
- actual values: near-black; training history: grey
- each model gets a fixed colour from an 8-colour, colour-blind-checked palette, assigned by
  the model's position in the catalogue, so filtering never repaints a model
- prediction intervals: the model's colour, translucent (95% lighter than 80%)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model_registry import CATALOG

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL = "#191919"
HISTORY = "#9c9c9c"
NEUTRAL = "#b5b5b5"
GRID = "rgba(128,128,128,0.18)"
BENCH = "#7a7a7a"
SURFACE = "white"   # outline around markers: the page background

_LIGHT = dict(PALETTE=list(PALETTE), ACTUAL=ACTUAL, BENCH=BENCH, SURFACE=SURFACE)
# Dark theme: near-white actuals, and the two darkest palette colours lifted so they read on black
_DARK = dict(PALETTE=["#3d8ef0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#3cb54a", "#8f78f0", "#ec4647"],
             ACTUAL="#e6e6e6", BENCH="#9a9a9a", SURFACE="#0e1117")


def set_theme(dark: bool) -> None:
    """Switch chart colours to match the app's light or dark theme (called once per rerun)."""
    globals().update(_DARK if dark else _LIGHT)
    globals()["PALETTE"] = list(globals()["PALETTE"])
FONT = dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13)


def color_map(models: List[str]) -> Dict[str, str]:
    """Fixed colour per model. Benchmarks are grey; the rest take palette slots in catalogue order."""
    order = [m for m in CATALOG if m in models] + [m for m in models if m not in CATALOG]
    out, slot = {}, 0
    for m in order:
        if m in ("SeasonalNaive", "Naive"):
            out[m] = BENCH
        else:
            out[m] = PALETTE[slot % len(PALETTE)] if slot < len(PALETTE) else NEUTRAL
            slot += 1
    return out


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _layout(fig: go.Figure, title: str = "", height: int = 420, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=FONT,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, title=x_title, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, title=y_title, zeroline=False)
    return fig


def _band(fig, x, lo, hi, color, alpha, name, legend_group, show_legend=False, row=None, col=None):
    """A filled interval band: upper edge, then lower edge filled up to it."""
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False, legendgroup=legend_group), **kw)
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=_rgba(color, alpha), name=name, hoverinfo="skip",
                             showlegend=show_legend, legendgroup=legend_group), **kw)


# --------------------------------------------------------------------------- data
def series_plot(df: pd.DataFrame, uids: Optional[List[str]] = None, title: str = "Your series") -> go.Figure:
    """The cleaned series (several series overlaid if there is a unique_id column)."""
    fig = go.Figure()
    uids = uids or list(df["unique_id"].unique())
    many = len(uids) > 1
    for i, uid in enumerate(uids[:8]):
        g = df[df["unique_id"] == uid]
        fig.add_trace(go.Scatter(x=g["ds"], y=g["y"], mode="lines", name=uid,
                                 line=dict(color=PALETTE[i] if many else ACTUAL, width=2)))
    fig.update_layout(showlegend=many)
    return _layout(fig, title)


# --------------------------------------------------------------------------- back-test
def backtest_plot(
    cv: pd.DataFrame,
    history: pd.DataFrame,
    models: List[str],
    colors: Dict[str, str],
    uid: str,
    level: Optional[int] = None,
    title: str = "Back-test: actual vs forecast in every window",
) -> go.Figure:
    """History, the actuals and each model's forecast in every back-test window.

    Windows are separated by dotted lines at the cutoffs. The interval band is drawn for the
    first model in `models` only, so the chart stays readable.
    """
    g = cv[cv["unique_id"] == uid]
    h = history[history["unique_id"] == uid]
    start = g["ds"].min()
    span = g["ds"].max() - start
    h = h[h["ds"] >= start - span * 1.5]   # some context before the first window
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["ds"], y=h["y"], mode="lines", name="Actual",
                             line=dict(color=ACTUAL, width=2)))
    for i, m in enumerate(models):
        first = True
        for cutoff, w in g.groupby("cutoff"):
            if i == 0 and level and f"{m}-lo-{level}" in w:
                _band(fig, w["ds"], w[f"{m}-lo-{level}"], w[f"{m}-hi-{level}"], colors[m], 0.18,
                      f"{m} {level}% interval", m + "band", show_legend=first)
            fig.add_trace(go.Scatter(
                x=w["ds"], y=w[m], mode="lines+markers", name=m, legendgroup=m, showlegend=first,
                line=dict(color=colors[m], width=2, dash="solid" if i == 0 else "dash"),
                marker=dict(size=5),
                hovertemplate=f"{m}: %{{y:,.2f}}<extra></extra>",
            ))
            first = False
    for cutoff in sorted(g["cutoff"].unique()):
        fig.add_vline(x=pd.Timestamp(cutoff), line=dict(color=HISTORY, width=1, dash="dot"))
    return _layout(fig, title, height=460)


def leaderboard_bar(lb: pd.DataFrame, metric: str, benchmark: Optional[str]) -> go.Figure:
    """Horizontal bars of the ranking metric; the benchmark is grey, a dashed line marks it."""
    d = lb.sort_values(metric, ascending=False)
    colors = [BENCH if m == benchmark else PALETTE[0] for m in d["Model"]]
    err = d.get(f"{metric} std")
    fig = go.Figure(go.Bar(
        x=d[metric], y=d["Model"], orientation="h", marker=dict(color=colors, cornerradius=4),
        error_x=dict(type="data", array=err, color=HISTORY, thickness=1) if err is not None else None,
        text=[f"{v:,.3f}" for v in d[metric]], textposition="inside", insidetextanchor="start",
        textfont=dict(color="white"),
        hovertemplate="%{y}: %{x:,.3f}<extra></extra>",
    ))
    if benchmark and benchmark in set(d["Model"]):
        fig.add_vline(x=float(lb.loc[lb["Model"] == benchmark, metric].iloc[0]),
                      line=dict(color=BENCH, dash="dash", width=1))
    fig.update_layout(hovermode="closest", bargap=0.35)
    return _layout(fig, f"Mean {metric} over all windows (bars: ± 1 std across windows)",
                   height=max(260, 42 * len(d) + 80))


def window_strip(wm: pd.DataFrame, metric: str, colors: Dict[str, str], order: List[str]) -> go.Figure:
    """One dot per window per model: shows whether a model is consistently good or got lucky once."""
    fig = go.Figure()
    for m in order:
        d = wm[wm["model"] == m]
        fig.add_trace(go.Scatter(
            x=d[metric], y=[m] * len(d), mode="markers", name=m, showlegend=False,
            marker=dict(color=colors.get(m, NEUTRAL), size=11, line=dict(color=SURFACE, width=2)),
            customdata=d["cutoff"].astype(str),
            hovertemplate=f"{m}<br>window from %{{customdata}}<br>{metric}: %{{x:,.3f}}<extra></extra>",
        ))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(order)), showgrid=False)
    fig.update_xaxes(gridcolor=GRID, showgrid=True)
    return _layout(fig, f"{metric} in each window", height=max(240, 38 * len(order) + 80))


def horizon_plot(mbh: pd.DataFrame, colors: Dict[str, str], metric: str) -> go.Figure:
    """Error by steps ahead: how quickly each model's accuracy decays over the horizon."""
    fig = go.Figure()
    for m in mbh.columns:
        fig.add_trace(go.Scatter(x=mbh.index, y=mbh[m], mode="lines+markers", name=m,
                                 line=dict(color=colors.get(m, NEUTRAL), width=2), marker=dict(size=6)))
    fig = _layout(fig, f"{metric} by steps ahead", height=380, x_title="Steps ahead", y_title=metric)
    fig.update_xaxes(dtick=1 if len(mbh) <= 24 else None)
    return fig


# --------------------------------------------------------------------------- future forecast
def future_plot(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    models: List[str],
    colors: Dict[str, str],
    uid: str,
    levels: List[int],
    show_last: Optional[int] = None,
    title: str = "Forecast",
) -> go.Figure:
    """History plus each model's forecast past the end of the data, with 80/95% bands."""
    h = history[history["unique_id"] == uid]
    if show_last:
        h = h.tail(show_last)
    f = forecast[forecast["unique_id"] == uid]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["ds"], y=h["y"], mode="lines", name="Actual", line=dict(color=ACTUAL, width=2)))
    for m in models:
        if m not in f:
            continue
        for lv, alpha in sorted(((lv, 0.12 if lv >= 95 else 0.24) for lv in levels), reverse=True):
            if f"{m}-lo-{lv}" in f:
                _band(fig, f["ds"], f[f"{m}-lo-{lv}"], f[f"{m}-hi-{lv}"], colors[m], alpha,
                      f"{m} {lv}%", m, show_legend=False)
        # connect the forecast to the last actual so there is no visual gap
        x = pd.concat([h["ds"].tail(1), f["ds"]])
        y = pd.concat([h["y"].tail(1), f[m]])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=m, legendgroup=m,
                                 line=dict(color=colors[m], width=2.5),
                                 hovertemplate=f"{m}: %{{y:,.2f}}<extra></extra>"))
    fig.add_vline(x=h["ds"].max(), line=dict(color=HISTORY, width=1, dash="dot"))
    return _layout(fig, title, height=460)


# --------------------------------------------------------------------------- EDA
def decomposition_plot(dec: pd.DataFrame, ds: pd.Series) -> go.Figure:
    parts = ["observed", "trend", "seasonal", "remainder"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[p.capitalize() for p in parts])
    for i, p in enumerate(parts, start=1):
        kind = go.Bar if p == "remainder" else go.Scatter
        kw = dict(marker=dict(color=HISTORY)) if p == "remainder" else dict(mode="lines", line=dict(color=ACTUAL if p == "observed" else PALETTE[0], width=1.8))
        fig.add_trace(kind(x=ds, y=dec[p], name=p, showlegend=False, **kw), row=i, col=1)
    fig = _layout(fig, "STL decomposition", height=620)
    fig.update_layout(hovermode="x")
    for a in fig.layout.annotations:
        a.update(x=0, xanchor="left", font=dict(size=12))
    return fig


def correlogram(acf_df: pd.DataFrame, bound: float, which: str = "acf", season_length: int = 0) -> go.Figure:
    """ACF or PACF stems with the 95% significance band. Seasonal lags are highlighted."""
    d = acf_df[acf_df["lag"] > 0]
    sig = d[which].abs() > bound
    seasonal = (season_length > 1) & (d["lag"] % max(season_length, 1) == 0)
    colors = np.where(seasonal, PALETTE[1], np.where(sig, PALETTE[0], NEUTRAL))
    fig = go.Figure(go.Bar(x=d["lag"], y=d[which], marker=dict(color=colors, cornerradius=2), width=0.35,
                           hovertemplate="lag %{x}: %{y:.3f}<extra></extra>"))
    fig.add_hrect(y0=-bound, y1=bound, fillcolor="rgba(128,128,128,0.15)", line_width=0)
    fig.update_layout(hovermode="closest")
    name = "ACF (autocorrelation)" if which == "acf" else "PACF (partial autocorrelation)"
    return _layout(fig, name, height=300, x_title="Lag")


def before_after_plot(ds: pd.Series, before: np.ndarray, after: np.ndarray, label: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Original", label], horizontal_spacing=0.08)
    fig.add_trace(go.Scatter(x=ds, y=before, mode="lines", line=dict(color=ACTUAL, width=1.6), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=ds, y=after, mode="lines", line=dict(color=PALETTE[0], width=1.6), showlegend=False), 1, 2)
    fig = _layout(fig, "", height=320)
    for a in fig.layout.annotations:
        a.update(x=a.x - 0.2 if a.x < 0.5 else a.x - 0.2, xanchor="left", font=dict(size=12))
    return fig


# --------------------------------------------------------------------------- residuals
def residual_plots(res: pd.DataFrame, acf_df: pd.DataFrame, bound: float, color: str) -> go.Figure:
    """Residuals over time, their histogram and their ACF, side by side."""
    fig = make_subplots(rows=1, cols=3, column_widths=[0.45, 0.2, 0.35], horizontal_spacing=0.06,
                        subplot_titles=["Residuals over time", "Distribution", "ACF of residuals"])
    fig.add_trace(go.Scatter(x=res["ds"], y=res["residual"], mode="lines+markers", marker=dict(size=4),
                             line=dict(color=color, width=1.2), showlegend=False), 1, 1)
    fig.add_hline(y=0, line=dict(color=HISTORY, dash="dot", width=1), row=1, col=1)
    fig.add_trace(go.Histogram(y=res["residual"], marker=dict(color=color), showlegend=False, nbinsy=25), 1, 2)
    d = acf_df[acf_df["lag"] > 0]
    fig.add_trace(go.Bar(x=d["lag"], y=d["acf"], width=0.35, showlegend=False,
                         marker=dict(color=np.where(d["acf"].abs() > bound, PALETTE[7], NEUTRAL))), 1, 3)
    fig.add_hrect(y0=-bound, y1=bound, fillcolor="rgba(128,128,128,0.15)", line_width=0, row=1, col=3)
    fig = _layout(fig, "", height=330)
    fig.update_layout(hovermode="closest")
    for a in fig.layout.annotations:
        a.update(font=dict(size=12))
    return fig


def seed_plot(seed_scores: pd.DataFrame, metric: str, color: str, reference: Optional[Dict[str, float]] = None) -> go.Figure:
    """One dot per seed, with lines for the other models' scores as reference."""
    fig = go.Figure(go.Scatter(
        x=seed_scores[metric], y=["seeds"] * len(seed_scores), mode="markers",
        marker=dict(size=14, color=color, line=dict(color=SURFACE, width=2)),
        customdata=seed_scores["seed"], hovertemplate="seed %{customdata}: %{x:,.3f}<extra></extra>",
        showlegend=False,
    ))
    for name, val in (reference or {}).items():
        fig.add_vline(x=val, line=dict(color=HISTORY, dash="dot", width=1),
                      annotation_text=name, annotation_position="top", annotation_font_size=11)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title=f"Mean {metric} over windows")
    return _layout(fig, "", height=220)
