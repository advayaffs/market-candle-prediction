"""Tests for causal feature and target construction."""

from __future__ import annotations

import pandas as pd

from src.features.engineering import FeatureConfig, FeatureEngineer
from src.features.targets import add_next_candle_targets


def test_features_do_not_change_before_a_future_edit(synthetic_ohlcv: pd.DataFrame) -> None:
    """Changing the final candle must not rewrite any feature known before it."""

    engineer = FeatureEngineer(FeatureConfig(rolling_windows=(5, 10), lags=(1,), include_structure=True))
    baseline = engineer.transform(synthetic_ohlcv)
    revised_source = synthetic_ohlcv.copy()
    # This is future information relative to every earlier row.
    revised_source.iloc[-1, revised_source.columns.get_loc("close")] *= 1.2
    revised_source.iloc[-1, revised_source.columns.get_loc("high")] *= 1.2
    revised = engineer.transform(revised_source)
    pd.testing.assert_frame_equal(baseline.iloc[:-1], revised.iloc[:-1])


def test_next_targets_refer_to_following_candle() -> None:
    """Verify that colour and return labels have the intended one-candle shift."""

    frame = pd.DataFrame({"open": [10.0, 11.0, 10.0], "close": [10.5, 10.0, 12.0]})
    targets = add_next_candle_targets(frame)
    assert targets.loc[0, "target_next_green"] == 0.0  # Next candle close 10 < open 11.
    assert targets.loc[1, "target_next_green"] == 1.0  # Next candle close 12 > open 10.
    assert round(targets.loc[0, "target_next_return_pct"], 6) == round(100.0 * (10.0 / 10.5 - 1.0), 6)
    assert pd.isna(targets.loc[2, "target_next_return_pct"])
