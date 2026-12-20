"""End-to-end checks that would have caught the two bugs fixed in December 2026."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import OHLCVLoader
from src.features.engineering import FeatureEngineer
from src.features.targets import add_next_candle_targets
from src.models.calibration import calibrate_prefit_classifier
from src.training.trainer import CandleModelTrainer
from src.utils.config import load_config


def _long_series(observations: int = 700) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, observations)))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, observations))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0001, 0.006, observations))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0001, 0.006, observations))
    return pd.DataFrame(
        {"timestamp": pd.date_range("2020-01-01", periods=observations, freq="D"),
         "open": open_, "high": high, "low": low, "close": close,
         "volume": rng.integers(100, 1_000, observations)}
    )


def test_loader_drops_extra_columns(tmp_path) -> None:
    frame = _long_series(60)
    frame["P/E"] = np.nan          # NSE files carry mostly empty extra columns
    frame["Series"] = ""
    path = tmp_path / "ohlcv.csv"
    frame.to_csv(path, index=False)
    loaded = OHLCVLoader().from_csv(path)
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]


def test_calibration_runs_on_installed_scikit_learn() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    y = pd.Series((x["a"] + rng.normal(size=200) > 0).astype(int))
    model = LogisticRegression().fit(x[:120], y[:120])
    calibrated = calibrate_prefit_classifier(model, x[120:], y[120:])
    probabilities = calibrated.predict_proba(x[120:])[:, 1]
    assert np.all((probabilities > 0) & (probabilities < 1))


def test_training_pipeline_runs_end_to_end(tmp_path) -> None:
    path = tmp_path / "ohlcv.csv"
    _long_series().to_csv(path, index=False)
    raw = OHLCVLoader().from_csv(path)
    labelled = add_next_candle_targets(FeatureEngineer().transform(raw))
    config = load_config("configs/nifty_daily.yaml")
    result = CandleModelTrainer(config.training, top_n_features=10).fit(labelled)
    predictions = result.test_predictions
    assert len(predictions) > 50
    assert predictions["probability_green"].between(0, 1).all()
    # The final test window must come after everything used for fitting.
    assert predictions.index.min() > labelled.index[int(len(labelled) * 0.6)]
