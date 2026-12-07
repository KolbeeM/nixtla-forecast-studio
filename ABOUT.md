## About this app

**Nixtla Forecast Studio** compares statistical, machine-learning and deep-learning forecasting models on *your*
time series, using one fair test for all of them, and then forecasts the future with the winners.

### The workflow
1. **Data**: upload a CSV (or pick a sample), choose the date column and the numeric target. Optional: a series-id
   column, to fit one *global* model on several related series. The app sorts by date, averages duplicate dates,
   detects the frequency, adds any missing dates, and fills missing values the way you choose (interpolate,
   carry forward, zero, or drop). Everything it did is listed under the chart.
2. **Explore**: STL decomposition with trend and seasonal *strength*, ACF/PACF, the ADF and KPSS stationarity tests
   with a plain-language verdict, and log / Box-Cox / differencing toggles showing the series before and after.
3. **Models**: pick models from the three Nixtla libraries, set the horizon and the back-test windows.
4. **Results**: leaderboard, plots of the top models, error by steps ahead, interval coverage and an
   "explain these results" panel.
5. **Forecast**: re-fit the chosen models on all the data and forecast past the end, with 80% and 95% bands and
   residual diagnostics.

### The models
| Library | Models | How they forecast h steps |
|---|---|---|
| **StatsForecast** | SeasonalNaive, Naive, RWDrift (benchmarks); AutoARIMA, AutoETS, AutoTheta, ARIMA with your own (p,d,q)(P,D,Q) | Recursive: the fitted equation is iterated forward |
| **MLForecast** | LightGBM, XGBoost, RandomForest, LinearRegression on lag, rolling-mean and calendar features | Recursive: one model predicts one step, the prediction becomes the next input |
| **NeuralForecast** | NHITS, NBEATS, MLP, LSTM, GRU, RNN, TCN | Multi-output: the network outputs all h values at once |

**SeasonalNaive** ("same as one season ago") is the benchmark. A model that cannot beat it is not worth its
complexity, and the leaderboard says so.

### How the data is split: a rolling-origin back-test
One train/test split gives one number that can be lucky. Instead the app uses Nixtla's `cross_validation` with
several **windows**:

```
window 1: [======= train =======][ test h ]
window 2: [========= train =========][ test h ]
window 3: [=========== train ===========][ test h ]
```

Each window trains only on data before its cutoff and forecasts the next *h* periods: no model ever sees the
future it is scored on. All three libraries use **exactly the same cutoffs**, so the comparison is fair.
Statistical and ML models are re-fit at every cutoff. The networks are trained once, before the first window, and
then slid forward (you can switch on re-training in the Models tab). Metrics are computed per window and averaged.

### Reading the metrics
| Metric | Meaning | Good value |
|---|---|---|
| **MAE** | average size of the error, in your units | lower; compare with the level of the series |
| **RMSE** | like MAE but punishes big misses more | lower; RMSE much bigger than MAE means a few large misses |
| **MAPE** | average error in percent of the actual | lower; undefined when actuals are 0 |
| **sMAPE** | symmetric percent error, 0 to 200 | lower; safer than MAPE near zero |
| **MASE** | MAE divided by the naive-seasonal error on the training data | **below 1 beats the naive rule** |

- **std** next to the ranking metric: how much the score moves between windows. If two models differ by less
  than this, call it a tie.
- **Wins**: in how many windows the model was the single best one.
- **vs benchmark**: percent less error than SeasonalNaive. Negative means worse.
- **Coverage**: how often the actual value fell inside the 80% / 95% band. An honest 80% band catches about 80%.

### Reading the plots
- *Back-test plot*: the black line is what happened; coloured lines are each model's forecasts in each window
  (dotted vertical lines are the cutoffs). The shaded band is the first model's interval.
- *Error by steps ahead*: how fast each model degrades as it forecasts further out.
- *Dots per window*: one dot per window; a tight cluster means a consistent model.
- *Residual diagnostics*: residuals should look like noise: centred on 0, no pattern, ACF bars inside the
  grey band, Ljung-Box p above 0.05.

### Extras
- Save and reload all settings as JSON (sidebar).
- "Show me the code" prints a standalone script that reproduces the run with the Nixtla libraries.
- Every model's checkbox has a description and a link to its documentation.
- Network variability: re-run a network with several random seeds and see the spread of its score.
- Optional AI summary written by Claude from the leaderboard numbers (needs an API key in Streamlit secrets).

Built with StatsForecast, MLForecast, NeuralForecast and utilsforecast by [Nixtla](https://nixtlaverse.nixtla.io),
on top of the Deep Forecasting course template.
