"""
narrative.py
"Explain these results" in plain language.

Two versions:
1. ``rule_based_summary``: always available, no API key, deterministic. Reads the leaderboard,
   the benchmark comparison, the window-to-window spread and the interval coverage, and turns
   them into sentences.
2. ``ai_summary``: optional. Sends the same numbers (never the raw data) to Claude and asks for
   a short write-up. The API key is read by the app from ``st.secrets["ANTHROPIC_API_KEY"]``
   and passed in here; it is never stored in code or in the repository.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

AI_MODEL = "claude-opus-5-5"


def _fmt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:,.2f}" if abs(v) < 1e4 else f"{v:,.0f}"


def results_facts(lb: pd.DataFrame, coverage: pd.DataFrame, benchmark: Optional[str],
                  rank_by: str, h: int, n_windows: int, freq_label: str,
                  descriptions: Optional[Dict[str, str]] = None) -> Dict:
    """The numbers both summaries are built from (also what is sent to the AI model)."""
    facts = {
        "ranking_metric": rank_by,
        "horizon": h,
        "windows": n_windows,
        "frequency": freq_label,
        "benchmark": benchmark,
        "leaderboard": lb[["Rank", "Model", "Library", "MAE", "RMSE", "MAPE", "sMAPE", "MASE",
                           f"{rank_by} std", "Wins"] + (["vs benchmark"] if "vs benchmark" in lb else [])]
        .round(3).to_dict("records"),
        "fitted_models": descriptions or {},
    }
    if not coverage.empty:
        facts["interval_coverage"] = coverage.round(1).to_dict("records")
    return facts


def rule_based_summary(lb: pd.DataFrame, coverage: pd.DataFrame, benchmark: Optional[str],
                       rank_by: str, h: int, n_windows: int, freq_label: str,
                       descriptions: Optional[Dict[str, str]] = None) -> List[str]:
    """A handful of plain-language bullet points about the back-test."""
    out: List[str] = []
    if lb.empty:
        return ["No results to explain yet."]
    best = lb.iloc[0]
    unit = "%" if rank_by in ("MAPE", "sMAPE") else ""
    out.append(
        f"**{best['Model']}** ({best.get('Library', '')}) ranked first on {rank_by} "
        f"({_fmt(best[rank_by])}{unit}) averaged over {n_windows} back-test window(s) of "
        f"{h} {freq_label.lower()} periods."
    )
    if np.isfinite(best.get("MAPE", np.nan)):
        out.append(f"In everyday terms: its forecasts were off by about {best['MAPE']:.1f}% on average "
                   f"(MAE {_fmt(best['MAE'])} in the units of your data).")

    if benchmark and "vs benchmark" in lb and benchmark in set(lb["Model"]):
        beat = lb[(lb["vs benchmark"] > 0) & (lb["Model"] != benchmark)]
        total = len(lb) - 1
        if best["Model"] == benchmark:
            out.append(f"The simple benchmark **{benchmark}** came out on top: none of the more complex "
                       "models earned its complexity on this data. That is a real finding, not a failure.")
        else:
            out.append(f"{len(beat)} of {total} models beat the **{benchmark}** benchmark; the winner "
                       f"cut the error by {best['vs benchmark']:.0f}%.")
        worse = lb[(lb["vs benchmark"] < 0)]["Model"].tolist()
        if worse:
            out.append(f"Did worse than the benchmark: {', '.join(worse)}. Those models add complexity "
                       "without adding accuracy here.")

    if len(lb) > 1:
        second = lb.iloc[1]
        gap = (second[rank_by] - best[rank_by]) / best[rank_by] * 100 if best[rank_by] else np.nan
        spread = best.get(f"{rank_by} std", np.nan)
        if np.isfinite(gap) and np.isfinite(spread) and second[rank_by] - best[rank_by] < spread:
            out.append(f"The lead over **{second['Model']}** ({gap:.0f}%) is smaller than the winner's "
                       f"own window-to-window spread (std {_fmt(spread)}), so treat the top two as a tie.")
        elif np.isfinite(gap):
            out.append(f"Runner-up **{second['Model']}** is {gap:.0f}% behind.")
    if "Wins" in lb and n_windows > 1:
        if best["Wins"] == 0:
            out.append(f"{best['Model']} was never the single best model in any one window, yet it has the best "
                       "average: it is consistently good rather than occasionally brilliant.")
        elif best["Wins"] < n_windows / 2:
            out.append(f"{best['Model']} won {int(best['Wins'])} of {n_windows} windows outright: it is "
                       "consistently good rather than always best.")

    libs = lb.groupby("Library")[rank_by].min().sort_values() if "Library" in lb else pd.Series(dtype=float)
    if len(libs) > 1:
        out.append("Best model per library: " + "; ".join(
            f"{lib} {_fmt(v)}" for lib, v in libs.items()) + ".")

    if not coverage.empty:
        msgs = []
        for _, r in coverage.iterrows():
            for col in [c for c in coverage.columns if c.endswith("coverage")]:
                lv = int(col.split("%")[0])
                if np.isfinite(r[col]) and r[col] < lv - 15:
                    msgs.append(f"{r['Model']}'s {lv}% band caught only {r[col]:.0f}% of actuals (over-confident)")
        if msgs:
            out.append("Intervals: " + "; ".join(msgs[:3]) + ".")
        else:
            out.append("The prediction intervals were roughly calibrated: actuals fell inside them about as "
                       "often as the nominal level promises.")
    for name, spec in (descriptions or {}).items():
        out.append(f"{name} settled on **{spec}**.")
    return out


def ai_summary(facts: Dict, api_key: str) -> str:
    """Ask Claude for a short, plain-language interpretation of the back-test numbers.

    Only summary numbers are sent (the leaderboard and coverage table), not the user's data.
    Raises RuntimeError with a readable message on any failure.
    """
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("The 'anthropic' package is not installed (pip install anthropic).") from e
    import json

    client = anthropic.Anthropic(api_key=api_key)
    prompt = (
        "You are a forecasting instructor reviewing a student's back-test. Below are the results of a "
        "rolling-origin back-test of several univariate forecasting models (from StatsForecast, MLForecast "
        "and NeuralForecast). Write 4 short paragraphs for a non-technical manager: (1) which model to "
        "trust and why, in plain words; (2) how much better it is than the naive benchmark and whether "
        "the difference is meaningful given the spread across windows; (3) what the prediction-interval "
        "coverage says about how much to trust the uncertainty bands; (4) one concrete next step to "
        "improve the forecast. Use only the numbers given; do not invent any. No headings, under 250 words.\n\n"
        f"Results (JSON):\n{json.dumps(facts, default=str)}"
    )
    try:
        response = client.beta.messages.create(
            model=AI_MODEL,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError as e:
        raise RuntimeError("The API key was rejected. Check ANTHROPIC_API_KEY in your Streamlit secrets.") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Rate limited by the API. Try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the API (network problem).") from e

    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer this request.")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise RuntimeError("The model returned an empty answer.")
    return text
