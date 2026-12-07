# 10-minute walkthrough (no slides)

Have open: the live app, the GitHub repo, and a backup screen recording.
Before class: open the app once so it is warm (Streamlit Cloud sleeps), and run the default back-test once.

| Time | Show | Say |
|---|---|---|
| 0:00–0:45 | README top | One sentence: "Upload a series, back-test 3 families of models on the same windows, forecast with the winner." Why: a single train/test split lies; comparing libraries fairly is the hard part. |
| 0:45–2:00 | **Data** tab with `messy_airpassengers.csv` | Semicolons, US dates, blanks, missing months: open "What was done to clean the data". Then pick `bad_text_target.csv` → clear message, no crash. |
| 2:00–3:15 | **Explore** | Trend and seasonal strength both ≈ 1.0. ADF/KPSS: "Not stationary". Toggle log + seasonal diff → "mixed"; add the first difference → "Stationary" (that is the airline model's d = 1, D = 1). Point out that the seasonal swing grows with the level → motivates the log transform. |
| 3:15–4:30 | **Models** | Five defaults: SeasonalNaive is the benchmark, 2 stats, LightGBM, NHITS. Explain the back-test: 3 windows × 12 months, same cutoffs in all libraries. Open "Show me the code". Run. |
| 4:30–6:30 | **Results** | Leaderboard: MASE < 1 beats naive; "vs benchmark" column. Dots per window: who is consistent. The "lead smaller than spread → tie" sentence. Coverage: the 80% bands of stats models catch only ~50–55% → over-confident. Error by steps ahead. |
| 6:30–7:15 | Results → seeds | Run NHITS with 5 seeds: the spread is part of the answer. |
| 7:15–8:00 | **Forecast** | Re-fit the top 3, show the bands, Ljung-Box on residuals. |
| 8:00–9:30 | GitHub | `streamlit_app.py` is UI only; `backtest.py` joins the three `cross_validation` outputs on (unique_id, ds, cutoff); the template's `df_*.py` were extended rather than replaced (`build_models` reuses `_create_model`). Tests + CI. |
| 9:30–10:00 | Sidebar | Save settings → JSON; load `sample_configs/airpassengers_log_arima.json` → log transform + ARIMA(0,1,1)(0,1,1) (the airline model) takes first place (MASE ≈ 0.60, ~60% better than SeasonalNaive). |

## Likely questions
- **Why does LightGBM need differencing?** Trees predict averages of leaves seen in training, so they can't exceed
  the training range; modelling the change lets them follow the trend.
- **Why do the networks train once?** Speed, and it is still honest: they never see the windows they are scored on.
  Re-training per window is a checkbox.
- **Why MASE as the default ranking?** Scale-free, defined when y = 0, and < 1 has a meaning (beats naive).
- **Why are the intervals too narrow?** They assume the model is right; model and parameter uncertainty are not in
  the analytic bands. Coverage measures this instead of assuming it.
- **Is the winner significant?** Look at the std and Wins columns: if the gap is smaller than the spread, call it a tie.
