# 📈 Nixtla Forecast Studio

**Upload a time series, back-test statistical, machine-learning and deep-learning models on the same rolling
windows, see which one actually wins, and forecast the future with prediction intervals.**

Built on Nixtla's three forecasting libraries: [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast),
[MLForecast](https://nixtlaverse.nixtla.io/mlforecast) and [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast).
Final project for Deep Forecasting (Track 2: Advanced Nixtla App), extending the course's Nixtla + Streamlit template.

**Live app:** `https://<your-app>.streamlit.app` (see [Deploy](#deploy-to-streamlit-community-cloud))

![Results tab: leaderboard, per-window scores and the top models' back-test forecasts](docs/img/results.jpg)

---

## What it does

| Step | Tab | Highlights |
|---|---|---|
| Load | **Data** | CSV upload (delimiter and encoding sniffed), 5 sample datasets, or **live stock prices** by ticker (Yahoo Finance) · date, target and optional series-id pickers with auto-detection · frequency inference · gap filling · 4 missing-value methods · "last N periods" filter · a list of everything that was done to the data |
| Understand | **Explore** | STL decomposition with trend/seasonal strength · ACF and PACF · ADF + KPSS with a plain-language verdict · log / Box-Cox / differencing toggles shown before and after |
| Configure | **Models** | 18 models from the 3 libraries, each with a description and a docs link · custom ARIMA (p,d,q)(P,D,Q) next to AutoARIMA · ML feature settings · network training settings · back-test design · **show me the code** |
| Compare | **Results** | Leaderboard averaged over the back-test windows (MAE, RMSE, MAPE, sMAPE, MASE, spread, wins, % vs benchmark) · combined plot of the top models · error by steps ahead · interval coverage · **explain these results** · network seed variability · CSV downloads |
| Forecast | **Forecast** | Winners re-fit on all the data · 80/95% bands · residual diagnostics (residual plot, histogram, ACF, Ljung-Box) |
| — | Sidebar | **Save / load all settings as JSON** |

### The required features and where they live

| Requirement (Track 2) | Implementation |
|---|---|
| ≥ 2 StatsForecast, ≥ 1 MLForecast, ≥ 1 NeuralForecast, ≥ 4 in one run | Default run: SeasonalNaive, AutoARIMA, AutoETS, LightGBM, NHITS. Any combination of the 18 models (`full_pipeline/model_registry.py`) |
| Rolling back-tests with `cross_validation`, averaged and ranked | `backtest.run_backtest` calls each library's `cross_validation` with the same `h`, `n_windows`, `step_size` and joins them; `evaluation.leaderboard` ranks |
| Metrics for every model, averaged over windows | MAE, RMSE, MAPE **+ sMAPE and MASE**, per window then averaged (`evaluation.window_metrics`) |
| Combined plot of the top 2–3 models | Results tab, "Top models: actual vs forecast" (`plots.backtest_plot`) |
| Save and reload a configuration | Sidebar; `config.RunConfig.to_json / from_json` with validation; example in `sample_configs/` |
| Graceful bad input | Broken CSV, no date column, text target, too few rows, constant series, non-positive values with log/Box-Cox, irregular dates: all become readable messages. Try the `bad_*.csv` demo files in the app |
| Deployed | Streamlit Community Cloud (instructions below) |

### Creativity menu: what's included
Tabs · EDA (decomposition, ACF/PACF, ADF/KPSS verdict) · transformations with before/after · custom ARIMA ·
prediction intervals **and their empirical coverage** · residual diagnostics with Ljung-Box · docs links and
"show me the code" · AI narrative (rule-based always, Claude optional, key in `st.secrets`) · many series with a
`unique_id` column and global models · network variability over several seeds · live stock prices for up
to 5 tickers at once.

---

## Architecture

```
nixtla-forecast-studio/
├── streamlit_app.py          # UI only: tabs, widgets, calls into full_pipeline
├── ABOUT.md                  # the in-app About page (dataset, models, split, how to read metrics)
├── full_pipeline/
│   ├── df_statsforecast.py   # course template + build_models / cross_validate / forecast_future
│   ├── df_mlforecast.py      # course template + shared features / cross_validate (conformal intervals)
│   ├── df_neuralforecast.py  # course template + quantile-loss intervals / cross_validate / seed_variability
│   ├── backtest.py           # orchestrates the three libraries on the same windows; transforms; final fit
│   ├── evaluation.py         # metrics, leaderboard, error by horizon, interval coverage, Ljung-Box
│   ├── data_loading.py       # CSV reading, column detection, cleaning, frequency, feasibility checks
│   ├── stock_data.py         # stock prices from Yahoo Finance (yfinance) in the same raw shape as a CSV
│   ├── eda.py                # decomposition, ACF/PACF, ADF/KPSS verdict, Box-Cox/log/differencing
│   ├── model_registry.py     # the catalogue: model → library, description, docs link
│   ├── config.py             # RunConfig dataclass, JSON save/load with validation
│   ├── plots.py              # every Plotly chart (fixed colour per model)
│   ├── narrative.py          # "explain these results": rule-based + optional Claude
│   ├── codegen.py            # "show me the code": standalone script for the current settings
│   └── sample_data.py        # course sample datasets + a 3-store multi-series set
├── data/                     # demo CSVs, including bad_*.csv for the robustness demo
├── sample_configs/           # a saved configuration to load
└── tests/                    # pytest: core logic, every sample dataset, headless UI tests
```

### How the three Nixtla packages fit together

```mermaid
flowchart LR
    CSV[CSV upload] --> DL[data_loading<br/>clean · regular calendar<br/>unique_id, ds, y]
    DL --> BT[backtest.run_backtest]
    BT --> SF[StatsForecast.cross_validation<br/>AutoARIMA · AutoETS · SeasonalNaive …]
    BT --> MLF[MLForecast.cross_validation<br/>LightGBM · XGBoost · RF …]
    BT --> NF[NeuralForecast.cross_validation<br/>NHITS · LSTM · NBEATS …]
    SF & MLF & NF --> J[join on unique_id, ds, cutoff]
    J --> EV[evaluation<br/>metrics per window → leaderboard]
    EV --> UI[Results tab]
    UI --> FF[run_final_forecast<br/>re-fit winners on all data]
```

All three libraries take the same long format (`unique_id`, `ds`, `y`) and their `cross_validation` methods define
windows the same way: given `h`, `n_windows` and `step_size`, the cutoffs are the same dates. So each library
back-tests its own models and the three result frames join on `(unique_id, ds, cutoff)`. After that join a model
is just a column, and the evaluation code does not care which library produced it. If one library fails (for
example PyTorch is missing), its error is shown and the others still run.

They differ in **how they produce h steps**, the "three horizons" from class:

| Library | Strategy here | Intervals |
|---|---|---|
| StatsForecast | recursive (the fitted model is iterated) | analytic, from the model's error variance |
| MLForecast | recursive (one model, its prediction becomes the next lag) | conformal (errors on calibration windows) |
| NeuralForecast | multi-output (the network emits all h values at once) | quantile loss (`MQLoss`) |

### Modelling choices
- **Benchmark:** SeasonalNaive (Naive for non-seasonal data). The leaderboard reports each model's % improvement
  over it, and MASE < 1 means beating it on the training data.
- **Honest evaluation:** every window trains only on data before its cutoff. Box-Cox λ is estimated before the
  first window. MASE uses only pre-cutoff history. StatsForecast/MLForecast re-fit at every window; the networks
  train once before the first window (switch on re-training for full refits).
- **ML features:** lags 1–3 and one season, a rolling mean from lag 1, calendar features, and first differencing
  by default, because tree models cannot extrapolate a trend.
- **Transformations:** log or Box-Cox applied before modelling and inverted after, so metrics stay in original units.

---

## Run it locally

Python 3.12 recommended (3.10–3.13 work).

```bash
git clone https://github.com/<you>/nixtla-forecast-studio.git
cd nixtla-forecast-studio
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Or, with the course's conda environment: `conda activate nixtla`, then `pip install -r requirements.txt` and
`streamlit run streamlit_app.py`.

**Mac notes** (handled in code, from the course README): the networks run on the CPU (`accelerator="cpu"` when
Apple's MPS is present) and PyTorch uses one thread to avoid an OpenMP clash with LightGBM/XGBoost. If XGBoost or
LightGBM fail to import, `brew install libomp`.

**NVIDIA GPU:** delete the `--extra-index-url` line in `requirements.txt` (it pins the CPU-only PyTorch build).

Tests (about 2 minutes; they train small networks):

```bash
python -m pytest tests -q
```

Optional AI summary: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add an Anthropic API
key. Without it, the rule-based summary still works. The key is never in the code or the repository.

---

## Deploy to Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, main
   file `streamlit_app.py`.
3. **Advanced settings** → Python **3.12**. Optionally paste `ANTHROPIC_API_KEY = "..."` into **Secrets**.
4. Deploy. The first build takes a few minutes (PyTorch). Put the `*.streamlit.app` link at the top of this README.

If the build fails while resolving packages from the PyTorch index, remove the `--extra-index-url` line from
`requirements.txt` and redeploy. That installs the larger default PyTorch build.

Resource tips for the free tier (about 2.7 GB RAM): keep training steps ≤ 500 and run 1–2 networks at a time.
Re-running identical settings is instant (results are cached per session).

---

## Data format

Any CSV with a date column and a numeric column. Optional: a column naming several series (e.g. `store`), for a
global model across series. Examples in `data/`:

| File | What it shows |
|---|---|
| `airpassengers.csv` | the classic monthly series |
| `store_sales.csv` | 3 stores in one file (`store` = series id) |
| `messy_airpassengers.csv` | semicolons, US dates, thousands separators, blanks and missing months: all handled |
| `bad_*.csv` | broken quoting, no date column, text target, too short: each gives a clear message |

## Stock prices

Pick **Stock prices** in the sidebar and type up to 5 ticker symbols (`AAPL, MSFT`, `^GSPC` for the S&P 500,
`BTC-USD`). Choose the history (6 months to all available), bar size (daily, weekly, monthly) and price field.
Prices come from Yahoo Finance through `yfinance`, adjusted for splits and dividends, and are cached for an hour.

- Daily bars exist only on trading days, so the frequency is business days (`B`); market holidays are added
  as gaps and filled. Partial weekly/monthly bars for the current period are dropped.
- Several tickers become several series and one global model, like the 3-store dataset.
- Season length defaults to 1 and the benchmark switches to **Naive** (tomorrow = today) plus random walk with
  drift. Prices are close to a random walk, so expect few models to beat it by much. That is the honest result.
- Yahoo sometimes rate-limits shared hosts such as Streamlit Cloud. The app then says so; wait a minute, or
  download the prices as CSV and use **Upload CSV**.

## Credits
Course template (`df_*.py`, `sample_data.py`) by Dr. Pedram Jahangiry, Deep Forecasting course, extended here.
Libraries by [Nixtla](https://github.com/Nixtla).
