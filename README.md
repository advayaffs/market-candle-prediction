# Market Candle Prediction Research Framework

This is a modular, leakage-aware Python project for researching whether completed OHLCV candles contain out-of-sample information about the next candle.

It predicts:

- the probability the next candle is green (`close[t+1] > open[t+1]`);
- the complementary probability it is red;
- the expected return from `close[t]` to `close[t+1]`;
- a residual-bootstrap prediction interval; and
- a deliberately modest Low/Medium/High confidence label.

It is a research framework, not trading advice or a claim that markets can be reliably predicted. Financial data is noisy, non-stationary, and vulnerable to data-snooping. A good-looking backtest is a hypothesis to challenge, not evidence of a durable edge.

## Result on real data: daily Nifty 50

**Question.** Do 645 technical features from past daily candles predict whether the next Nifty candle closes above its open?

**Answer.** No. On 716 untouched test days from January 2024 to December 2026, the model was right 50.6% of the time. Always guessing red was right 52.9% of the time. Its ROC-AUC was 0.504, with a 95% bootstrap interval of 0.465 to 0.545, so it cannot be told apart from no skill.

| Forecast | Accuracy | Brier score (lower is better) |
|---|---:|---:|
| Model (logistic regression, top 30 features) | 50.6% | 0.2511 |
| Always the majority colour | 52.9% | 0.2491 |
| Coin flip | 50.0% | 0.2500 |

The threshold strategy built on the forecasts lost 15.9% over the test period after 5 bps costs, with a Sharpe ratio of -1.0. The model was fitted on May 2012 to November 2021, calibrated on November 2021 to January 2024, and tested once on the rest. Full output is in `results/nifty_daily/`.

This is the expected result for an index this liquid: if a free daily candle pattern worked, it would already be traded away. The value of the project is the pipeline that makes this kind of negative result trustworthy.

```bash
python fetch_nifty.py
python main.py train --data data/nifty50_daily.csv --config configs/nifty_daily.yaml --output-dir results/nifty_daily
python compare_baselines.py results/nifty_daily/test_predictions.csv
```

**Two bugs found by running it on real data (December 2026):**

- **Every row was dropped.** NSE files carry extra, mostly empty columns such as P/E. The loader kept them, the feature step lagged them, and dropping rows with gaps removed all 3,653 days. The loader now keeps only OHLCV.
- **Calibration crashed on current scikit-learn.** Version 1.6 replaced `cv="prefit"` with `FrozenEstimator`, and later versions reject the old form. The code now uses whichever the installed version supports.

The original tests never ran training end to end, so neither bug was caught. `tests/test_training.py` now does, and both of its bug tests fail on the old code.

## Architecture

```text
CSV/API adapter → OHLCV validation → causal features → future targets
                                              ↓
                                chronological feature screen
                                              ↓
      train → later calibration → final untouched test → backtest/report
```

The source tree is intentionally organised by research responsibility:

```text
src/
├── data/           # CSV/API-adapter ingestion and OHLCV checks
├── features/       # indicators, causal market structure, targets, selection
├── models/         # model factory, blends, calibration, intervals
├── training/       # chronological orchestration, metrics, Optuna helper
├── validation/     # embargoed splits and feature-drift diagnostics
├── inference/      # latest-candle prediction and explanation formatting
├── backtesting/    # transparent threshold strategy accounting
├── visualization/  # matplotlib and Plotly diagnostics
└── utils/          # config, reproducibility, persistence, reports
```

## Setup

Use Python 3.10 or newer in an isolated environment.

```bash
cd market-candle-prediction
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For the lean core, install only the dependencies declared in `pyproject.toml`. XGBoost, LightGBM, CatBoost, SHAP, Optuna, and MLflow are optional extras; their functions fail with clear installation guidance when unavailable.

## Input data

The CSV must contain one **completed** candle per row with these columns (capitalisation is accepted):

```csv
timestamp,open,high,low,close,volume
2024-01-01 00:00:00,42000,42120,41950,42080,123.4
```

The loader validates positive OHLC prices, non-negative volume, no duplicate timestamps, and `low ≤ open/close ≤ high`. It sorts timestamps before rolling calculations. Use `OHLCVLoader.from_api(your_fetch_function, ...)` to connect an exchange/broker adapter that returns this same DataFrame schema; API credentials and pagination remain outside the modelling package.

## Run an experiment

```bash
python main.py train --data data/your_ohlcv.csv --config configs/default.yaml --output-dir results/btc_hourly
```

The command writes a model artifact, final test predictions, cost-aware backtest ledger, Markdown report, PNG diagnostic charts, and a Plotly dashboard. To forecast using only completed fresh history:

```bash
python main.py predict --artifact results/btc_hourly/model.joblib --data data/latest_ohlcv.csv
```

Example output:

```text
Predicted Next Candle

Green Probability: 52.31%
Red Probability: 47.69%
Expected Return: +0.018%
Confidence Interval: -0.421% to +0.457%
Prediction Confidence: Low
```

The numbers above are illustrative. The confidence label measures model separation from 50% and historical residual width; it is not a probability of profit.

## Features

`FeatureEngineer` creates causal price anatomy, returns/log returns, SMA/EMA/Hull MA, MACD, ADX, Supertrend, RSI, stochastic, ROC, CCI, Williams %R, ATR, Bollinger measures, historical volatility, OBV, CMF, MFI, rolling VWAP and relative volume. It also includes rolling highs/lows, skew, kurtosis, z-scores, entropy, a simple rescaled-range Hurst estimate, Katz fractal dimension, and lags.

Market structure needs special care. A local swing cannot be known at its turning candle without seeing later prices. This project confirms a candidate swing only after `lookback` future-in-calendar candles have elapsed and records the signal at confirmation time. That delayed signal is valid at prediction time; an instantaneous centred rolling-pivot label is not.

## Targets and chronology

- Classification is `1` for a green next candle and `0` for red. Doji next candles are excluded rather than mislabeled as red.
- Regression is `100 * (close[t+1] / close[t] - 1)`.
- Features at row `t` use data through the completed close at `t` only.
- Feature warm-up rows and the final unknown target are dropped—not backfilled.
- The trainer uses `train → one-bar embargo → calibration → one-bar embargo → final test`.
- Calibration is Platt scaling (`sigmoid`) by default; isotonic is available when the calibration sample is large enough.
- Walk-forward helpers use expanding training windows and a one-bar `TimeSeriesSplit` gap.

The one-bar embargo prevents a next-candle label at the end of one partition from including the close that belongs to the next partition.

## Models and feature selection

Available classifiers: logistic regression, random forest, gradient boosting, neural network, XGBoost, LightGBM, and CatBoost. Available return regressors: linear regression, Ridge, Lasso, Elastic Net, random forest, gradient boosting, XGBoost, LightGBM, and CatBoost. `BlendedClassifier` and `BlendedRegressor` support weighted ensemble experiments.

The default trainer correlation-filters then ranks features by mutual information using only the training partition and trains the top 30. `src/features/selection.py` also exposes RFE, held-out permutation importance, and optional SHAP rankings. Run all selection methods inside each training fold; the code deliberately does not use the final test period to decide a feature set.

`src/training/optimisation.py` offers an optional Optuna search with chronological folds. Keep its optimisation period separate from the final test window.

## Evaluation and backtesting

The final untouched test period reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, RMSE, MAE, R², MAPE, directional accuracy/hit rate, and prediction/return correlation. Charts include feature importance, confusion/ROC/PR/calibration curves, residuals, prediction-vs-actual, rolling accuracy/RMSE, equity, drawdown, and an interactive probability/interval dashboard.

The simple backtest is intentionally explicit:

- Long when `P(green) > threshold`; short when `P(red) > threshold`; otherwise flat.
- Hold from current close to next close—the exact return target.
- Charge configurable one-way costs in basis points, including two turns when flipping short to long.
- Report Sharpe, Sortino, max drawdown, win rate, profit factor, expectancy, average trade, CAGR, and the equity curve.

It does **not** model bid-ask spread, slippage, impact, latency, funding, borrow, partial fills, liquidity constraints, or exchange outages. Do not treat it as execution-ready.

## Common beginner mistakes

- Randomly shuffling candles before splitting: this lets the model learn from tomorrow.
- Scaling or selecting features on the entire dataset: fit every transformer on the training slice only.
- Backfilling rolling indicator warm-up values: this writes future information into early rows.
- Using centred windows for swing highs/lows without delaying confirmation.
- Picking the threshold, model, or features after repeatedly looking at final test metrics.
- Treating raw accuracy as profitability; calibration, costs, turnover, drawdown, and regime stability matter.
- Annualising intraday metrics with a daily constant. Set `periods_per_year` and volatility annualisation to the actual timeframe.
- Assuming a narrow historical bootstrap interval protects against a new volatility regime. Check `feature_drift_report` before trusting stale models.

## Tests

```bash
pytest -q
```

The tests include a causal-feature check: changing the final candle must not alter any earlier feature row. Add tests whenever you introduce a new feature, target, or execution assumption.
