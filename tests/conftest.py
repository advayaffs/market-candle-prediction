"""Shared deterministic synthetic OHLCV fixtures for unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_ohlcv() -> pd.DataFrame:
    """Create a plausible completed OHLCV series without downloading market data."""

    generator = np.random.default_rng(7)
    observations = 220
    close = 100.0 * np.exp(np.cumsum(generator.normal(0.0001, 0.008, observations)))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + generator.normal(0.0, 0.001, observations))
    high = np.maximum(open_, close) * (1.0 + generator.uniform(0.0001, 0.005, observations))
    low = np.minimum(open_, close) * (1.0 - generator.uniform(0.0001, 0.005, observations))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": generator.integers(100, 1_000, observations)},
        index=pd.date_range("2024-01-01", periods=observations, freq="h", name="timestamp"),
    )
