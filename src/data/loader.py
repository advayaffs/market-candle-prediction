"""Validated CSV and API-style OHLCV loading with causal resampling.

Every downstream calculation assumes that each row is one completed candle and
that the index is a strictly increasing timestamp. This module enforces those
assumptions at the boundary of the research pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd


REQUIRED_OHLCV_COLUMNS = frozenset({"open", "high", "low", "close", "volume"})
TIMEFRAME_TO_PANDAS_RULE = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "1d": "1D",
}


class OHLCVLoader:
    """Load, validate, and optionally resample completed OHLCV candles.

    An API is represented as an injected callable rather than hard-coding a data
    vendor. This keeps credentials and vendor-specific pagination outside the
    research package while providing one normalised internal schema.
    """

    def from_csv(self, path: str | Path, timestamp_column: str = "timestamp") -> pd.DataFrame:
        """Read OHLCV data from a CSV, normalise its schema, and validate it.

        Args:
            path: CSV file containing timestamp plus open, high, low, close, volume.
            timestamp_column: Source name for the candle-open timestamp.

        Returns:
            A sorted DataFrame indexed by a timezone-aware or timezone-naive
            ``DatetimeIndex``; the loader preserves the CSV's chosen timezone.
        """

        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"OHLCV CSV does not exist: {source}")

        # Reading is O(n) in rows; parsing dates here prevents string ordering bugs.
        frame = pd.read_csv(source)
        return self.validate(frame, timestamp_column=timestamp_column)

    def from_api(
        self,
        fetcher: Callable[..., pd.DataFrame],
        *args: object,
        timestamp_column: str = "timestamp",
        **kwargs: object,
    ) -> pd.DataFrame:
        """Fetch OHLCV through a user-supplied API adapter and validate the result.

        The callable must return a DataFrame. Keeping network access outside this
        method lets callers implement exchanges, brokers, cached data, and rate
        limiting without changing modelling code.
        """

        frame = fetcher(*args, **kwargs)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("The API fetcher must return a pandas DataFrame.")
        return self.validate(frame, timestamp_column=timestamp_column)

    def validate(self, frame: pd.DataFrame, timestamp_column: str = "timestamp") -> pd.DataFrame:
        """Return an ordered numerical OHLCV frame or raise a clear schema error.

        Assumptions: each row represents one *completed* candle; prices are
        positive; and volume is non-negative. Incomplete current candles should
        be excluded by the data provider before modelling.
        """

        # Lower-casing tolerates common CSV variants such as ``Open`` or ``VOLUME``.
        normalised = frame.rename(columns={column: column.lower() for column in frame.columns}).copy()
        timestamp_column = timestamp_column.lower()
        if timestamp_column not in normalised.columns:
            raise ValueError(f"Missing timestamp column '{timestamp_column}'.")

        missing = REQUIRED_OHLCV_COLUMNS.difference(normalised.columns)
        if missing:
            raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")

        # Coercion identifies malformed values as NaN instead of silently comparing strings.
        normalised[timestamp_column] = pd.to_datetime(normalised[timestamp_column], errors="coerce")
        normalised = normalised.set_index(timestamp_column)
        for column in REQUIRED_OHLCV_COLUMNS:
            normalised[column] = pd.to_numeric(normalised[column], errors="coerce")

        if normalised.index.isna().any() or normalised[list(REQUIRED_OHLCV_COLUMNS)].isna().any().any():
            raise ValueError("OHLCV data contains missing or non-numeric timestamps/prices/volume.")
        if normalised.index.has_duplicates:
            raise ValueError("Duplicate timestamps must be resolved before modelling.")

        # Extra columns (P/E, delivery data and so on) are often empty in part.
        # Keeping them would add lagged copies whose gaps make dropna remove every row.
        normalised = normalised[["open", "high", "low", "close", "volume"]]
        # Sorting costs O(n log n); it is essential because rolling windows use row order.
        normalised = normalised.sort_index()
        if (normalised[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError("OHLC prices must be strictly positive.")
        if (normalised["volume"] < 0).any():
            raise ValueError("Volume must be non-negative.")
        if (normalised["high"] < normalised[["open", "close", "low"]].max(axis=1)).any():
            raise ValueError("Each high must be at least open, close, and low.")
        if (normalised["low"] > normalised[["open", "close", "high"]].min(axis=1)).any():
            raise ValueError("Each low must be at most open, close, and high.")
        return normalised

    def resample(self, frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Aggregate smaller completed candles into one supported timeframe.

        Open is the first tradeable price, high/low are extrema, close is the last
        price, and volume adds across child candles. These aggregation rules are
        the OHLCV definitions, not arbitrary feature choices.
        """

        if timeframe not in TIMEFRAME_TO_PANDAS_RULE:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Use {list(TIMEFRAME_TO_PANDAS_RULE)}.")
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise TypeError("Resampling requires a DatetimeIndex.")

        rule = TIMEFRAME_TO_PANDAS_RULE[timeframe]
        # Resampling is O(n); drop partial/empty bins rather than fabricating prices.
        aggregated = frame.resample(rule, label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        )
        return aggregated.dropna(subset=["open", "high", "low", "close"])


# Module summary: this boundary layer converts heterogeneous OHLCV input into one trusted schema.
