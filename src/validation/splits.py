"""Leakage-aware chronological splits for time-series machine learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from sklearn.model_selection import TimeSeriesSplit


@dataclass(frozen=True)
class TemporalHoldout:
    """Indices for train, calibration, and final test periods in temporal order."""

    train: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def chronological_holdout(
    n_observations: int,
    test_fraction: float = 0.20,
    calibration_fraction: float = 0.15,
    gap: int = 1,
) -> TemporalHoldout:
    """Create one expanding train/calibration/test split with an embargo gap.

    A next-candle target at row ``t`` includes information from row ``t+1``.
    Leaving ``gap=1`` observation between adjacent partitions purges this target
    overlap. This small sacrifice is much safer than accidental label leakage.
    """

    if not 0.0 < test_fraction < 0.5 or not 0.0 < calibration_fraction < 0.5:
        raise ValueError("Test and calibration fractions must lie in (0, 0.5).")
    if gap < 0:
        raise ValueError("gap cannot be negative.")
    test_size = max(1, int(n_observations * test_fraction))
    calibration_size = max(1, int(n_observations * calibration_fraction))
    test_start = n_observations - test_size
    calibration_end = test_start - gap
    calibration_start = calibration_end - calibration_size
    train_end = calibration_start - gap
    if train_end < 10:
        raise ValueError("Not enough observations after split fractions and embargo gap.")
    return TemporalHoldout(
        train=np.arange(0, train_end),
        calibration=np.arange(calibration_start, calibration_end),
        test=np.arange(test_start, n_observations),
    )


def time_series_splits(n_splits: int = 5, gap: int = 1) -> TimeSeriesSplit:
    """Return scikit-learn's expanding TimeSeriesSplit with a target-overlap gap."""

    if n_splits < 2:
        raise ValueError("At least two splits are required for cross-validation.")
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


@dataclass(frozen=True)
class ExpandingWindowSplitter:
    """An explicit expanding-window generator for walk-forward validation."""

    initial_train_size: int
    test_size: int
    step_size: int | None = None
    gap: int = 1

    def split(self, n_observations: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield expanding train and later test indices until data is exhausted.

        Each iteration refits on all previously available observations. Set
        ``step_size`` equal to ``test_size`` for non-overlapping walk-forward
        tests, or smaller to obtain overlapping diagnostic windows.
        """

        if self.initial_train_size < 2 or self.test_size < 1 or self.gap < 0:
            raise ValueError("Invalid expanding-window sizes.")
        step = self.step_size or self.test_size
        if step < 1:
            raise ValueError("step_size must be positive.")
        train_end = self.initial_train_size
        while train_end + self.gap + self.test_size <= n_observations:
            test_start = train_end + self.gap
            yield np.arange(train_end), np.arange(test_start, test_start + self.test_size)
            train_end += step


def assert_strictly_chronological(train: np.ndarray, test: np.ndarray) -> None:
    """Raise if a proposed split has train observations at/after test observations."""

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Train and test splits must both contain observations.")
    if train.max() >= test.min():
        raise ValueError("Temporal leakage: training indices overlap or follow test indices.")


# Module summary: these splitters emulate the only direction available in reality—past data before future data.
