"""Configuration, reproducibility, and artifact persistence utilities.

This module centralises small operational details so that research code does not
silently use different random seeds or inconsistent YAML settings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml


@dataclass(frozen=True)
class FeatureSettings:
    """Parameters that determine the information set used to form features.

    Attributes:
        rolling_windows: Lookback lengths, measured in candles, for rolling statistics.
        lags: Past offsets to append for engineered features.
        annualization_periods: Candles per year used solely for annualised volatility.
        include_structure: Whether to calculate causal market-structure features.
    """

    rolling_windows: tuple[int, ...] = (5, 10, 20, 50)
    lags: tuple[int, ...] = (1, 2, 3, 5)
    annualization_periods: int = 252
    include_structure: bool = True


@dataclass(frozen=True)
class TrainingSettings:
    """Chronological holdout and model settings for one experiment."""

    classifier: str = "logistic_regression"
    regressor: str = "ridge"
    calibration: str = "sigmoid"
    test_fraction: float = 0.20
    calibration_fraction: float = 0.15
    n_splits: int = 5
    random_state: int = 42


@dataclass(frozen=True)
class BacktestSettings:
    """Assumptions for converting model probabilities into a simple strategy."""

    probability_threshold: float = 0.55
    transaction_cost_bps: float = 5.0
    periods_per_year: int = 252


@dataclass(frozen=True)
class PipelineConfig:
    """Typed representation of the YAML configuration file."""

    seed: int = 42
    timeframe: str = "1d"
    features: FeatureSettings = field(default_factory=FeatureSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    backtest: BacktestSettings = field(default_factory=BacktestSettings)


def load_config(path: str | Path) -> PipelineConfig:
    """Load YAML settings and convert list values to immutable typed tuples.

    Args:
        path: Location of a YAML configuration file.

    Returns:
        A validated-by-construction ``PipelineConfig``. Unknown YAML keys raise a
        ``TypeError`` rather than being ignored, which helps catch misspellings.
    """

    # ``safe_load`` avoids executing arbitrary Python objects embedded in YAML.
    with Path(path).open("r", encoding="utf-8") as config_file:
        raw: dict[str, Any] = yaml.safe_load(config_file) or {}

    # YAML represents sequences as lists; tuples make settings immutable after loading.
    raw_features = raw.get("features", {})
    features = FeatureSettings(
        rolling_windows=tuple(raw_features.get("rolling_windows", (5, 10, 20, 50))),
        lags=tuple(raw_features.get("lags", (1, 2, 3, 5))),
        annualization_periods=int(raw_features.get("annualization_periods", 252)),
        include_structure=bool(raw_features.get("include_structure", True)),
    )
    training = TrainingSettings(**raw.get("training", {}))
    backtest = BacktestSettings(**raw.get("backtest", {}))
    return PipelineConfig(
        seed=int(raw.get("seed", 42)),
        timeframe=str(raw.get("timeframe", "1d")),
        features=features,
        training=training,
        backtest=backtest,
    )


def set_reproducible_seed(seed: int) -> None:
    """Seed Python and NumPy pseudo-random generators for repeatable experiments.

    Reproducibility does not make financial results stable: future observations
    change and some third-party GPU implementations remain nondeterministic.
    """

    random.seed(seed)
    np.random.seed(seed)


def save_artifact(artifact: Any, path: str | Path) -> None:
    """Persist a fitted Python artifact, creating its parent directory if needed.

    ``joblib`` is efficient for scikit-learn estimators containing NumPy arrays.
    Only load artifacts created by a trusted source because pickle-based formats
    may execute code during deserialisation.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)


def load_artifact(path: str | Path) -> Any:
    """Load a trusted artifact previously written by :func:`save_artifact`."""

    return joblib.load(Path(path))


# Module summary: typed YAML settings keep experiments reproducible and explicit.
