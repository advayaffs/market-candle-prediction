"""Tests for chronological embargoes and basic strategy accounting."""

from __future__ import annotations

import pandas as pd

from src.backtesting.engine import BacktestConfig, ProbabilityBacktester
from src.validation.splits import chronological_holdout


def test_temporal_holdout_has_embargo_between_partitions() -> None:
    """Ensure next-candle labels cannot bridge train/calibration/test boundaries."""

    split = chronological_holdout(200, test_fraction=0.2, calibration_fraction=0.15, gap=1)
    assert split.train.max() + 1 < split.calibration.min()
    assert split.calibration.max() + 1 < split.test.min()


def test_backtester_charges_cost_when_entering_position() -> None:
    """Verify one-way transaction cost is deducted from a long next-close trade."""

    predictions = pd.DataFrame(
        {"probability_green": [0.70, 0.50], "actual_return_pct": [1.0, 0.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    result = ProbabilityBacktester(BacktestConfig(probability_threshold=0.55, transaction_cost_bps=10.0)).run(predictions)
    assert result.ledger.iloc[0]["position"] == 1.0
    assert result.ledger.iloc[0]["net_return"] == 0.01 - 0.001
    assert result.metrics["trade_periods"] == 1.0
