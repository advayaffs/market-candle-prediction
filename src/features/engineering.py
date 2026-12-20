"""Causal OHLCV feature engineering for next-candle prediction.

All features at row ``t`` use only candles at or before ``t``. This is the most
important modelling contract in the repository: a feature that sees even one
future high/low can turn a weak strategy into a misleadingly excellent one.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


RAW_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class FeatureConfig:
    """Settings controlling the breadth and computational cost of features.

    More windows and lags can expose longer patterns but increase dimensionality
    roughly linearly. With limited observations, this raises overfitting risk.
    """

    rolling_windows: tuple[int, ...] = (5, 10, 20, 50)
    lags: tuple[int, ...] = (1, 2, 3, 5)
    annualization_periods: int = 252
    include_structure: bool = True


def _safe_divide(numerator: pd.Series, denominator: pd.Series | float) -> pd.Series:
    """Divide while turning zero denominators into missing values, never infinity."""

    if isinstance(denominator, pd.Series):
        denominator = denominator.replace(0.0, np.nan)
    elif denominator == 0.0:
        denominator = np.nan
    return numerator / denominator


def _true_range(frame: pd.DataFrame) -> pd.Series:
    """Calculate true range, including gaps from the previous close.

    ``TR[t] = max(high-low, |high-prev_close|, |low-prev_close|)``. It measures
    the full price excursion relevant to a holder across adjacent candles.
    """

    previous_close = frame["close"].shift(1)
    components = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    )
    return components.max(axis=1)


def _weighted_moving_average(series: pd.Series, period: int) -> pd.Series:
    """Compute a linearly weighted moving average in O(n * period) time.

    Recent observations receive weights ``1, ..., period``. It is intentionally
    written transparently rather than relying on a technical-analysis library.
    """

    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period, min_periods=period).apply(
        lambda values: float(np.dot(values, weights) / weights.sum()), raw=True
    )


def _hull_moving_average(series: pd.Series, period: int) -> pd.Series:
    """Calculate Hull MA: WMA(2*WMA(n/2) - WMA(n), sqrt(n)).

    Hull MA reduces the lag of a conventional moving average at the cost of a
    more reactive (and sometimes noisier) trend estimate.
    """

    half_period = max(1, period // 2)
    root_period = max(1, int(sqrt(period)))
    intermediate = 2.0 * _weighted_moving_average(series, half_period) - _weighted_moving_average(
        series, period
    )
    return _weighted_moving_average(intermediate, root_period)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder-style Relative Strength Index from exponentially smoothed moves."""

    change = close.diff()
    gains = change.clip(lower=0.0)
    losses = -change.clip(upper=0.0)
    # Wilder's alpha=1/n is a causal exponential average of prior price changes.
    average_gain = gains.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    average_loss = losses.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    relative_strength = _safe_divide(average_gain, average_loss)
    return 100.0 - 100.0 / (1.0 + relative_strength)


def _adx(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average Directional Index, a direction-agnostic trend-strength score."""

    upward_move = frame["high"].diff()
    downward_move = -frame["low"].diff()
    plus_dm = upward_move.where((upward_move > downward_move) & (upward_move > 0.0), 0.0)
    minus_dm = downward_move.where((downward_move > upward_move) & (downward_move > 0.0), 0.0)
    alpha = 1.0 / period
    atr = _true_range(frame).ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * _safe_divide(plus_dm.ewm(alpha=alpha, adjust=False).mean(), atr)
    minus_di = 100.0 * _safe_divide(minus_dm.ewm(alpha=alpha, adjust=False).mean(), atr)
    dx = 100.0 * _safe_divide((plus_di - minus_di).abs(), plus_di + minus_di)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()


def _supertrend(frame: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.Series:
    """Calculate a causal Supertrend direction feature in O(n) after ATR calculation.

    The band is based on the current midpoint plus/minus ATR. Direction flips only
    when the close crosses the prior final band, making the recursive state causal.
    """

    atr = _true_range(frame).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    midpoint = (frame["high"] + frame["low"]) / 2.0
    upper_basic, lower_basic = midpoint + multiplier * atr, midpoint - multiplier * atr
    upper_final, lower_final = upper_basic.copy(), lower_basic.copy()
    direction = pd.Series(np.nan, index=frame.index, dtype=float)

    # A Python loop is clearer for this recursive indicator; its cost is O(n).
    for position in range(1, len(frame)):
        if pd.isna(atr.iloc[position]):
            continue
        previous = position - 1
        upper_final.iloc[position] = (
            upper_basic.iloc[position]
            if upper_basic.iloc[position] < upper_final.iloc[previous]
            or frame["close"].iloc[previous] > upper_final.iloc[previous]
            else upper_final.iloc[previous]
        )
        lower_final.iloc[position] = (
            lower_basic.iloc[position]
            if lower_basic.iloc[position] > lower_final.iloc[previous]
            or frame["close"].iloc[previous] < lower_final.iloc[previous]
            else lower_final.iloc[previous]
        )
        previous_direction = direction.iloc[previous] if not pd.isna(direction.iloc[previous]) else 1.0
        if frame["close"].iloc[position] > upper_final.iloc[previous]:
            direction.iloc[position] = 1.0
        elif frame["close"].iloc[position] < lower_final.iloc[previous]:
            direction.iloc[position] = -1.0
        else:
            direction.iloc[position] = previous_direction
    return direction


def _rolling_entropy(values: np.ndarray, bins: int = 10) -> float:
    """Estimate Shannon entropy of returns in one rolling window.

    Entropy is ``-sum(p log p)``. Higher values indicate a more dispersed return
    histogram, although this simple plug-in estimate is noisy for short windows.
    """

    finite = values[np.isfinite(values)]
    if len(finite) < 2 or np.ptp(finite) == 0.0:
        return 0.0
    counts, _ = np.histogram(finite, bins=bins)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def _hurst_exponent(values: np.ndarray) -> float:
    """Estimate a one-scale rescaled-range Hurst exponent for a rolling window.

    Values above roughly 0.5 suggest persistence and below 0.5 anti-persistence,
    but this small-sample estimator is descriptive—not proof of a tradable trend.
    """

    finite = values[np.isfinite(values)]
    # Four observations are the minimum for this deliberately rough small-window
    # statistic; requiring eight would make a configured 5-bar Hurst feature all
    # missing and discard every training row during warm-up removal.
    if len(finite) < 4:
        return np.nan
    centered = finite - finite.mean()
    cumulative = np.cumsum(centered)
    rescaled_range = np.ptp(cumulative) / np.std(finite, ddof=1)
    return np.nan if rescaled_range <= 0.0 else float(np.log(rescaled_range) / np.log(len(finite)))


def _katz_fractal_dimension(values: np.ndarray) -> float:
    """Estimate Katz fractal dimension, a rough path-complexity measure.

    A higher value indicates a more jagged trajectory. It is scale-sensitive and
    should be evaluated out of sample rather than interpreted in isolation.
    """

    finite = values[np.isfinite(values)]
    if len(finite) < 3:
        return np.nan
    path_length = np.abs(np.diff(finite)).sum()
    diameter = np.abs(finite - finite[0]).max()
    if path_length == 0.0 or diameter == 0.0:
        return 1.0
    count = len(finite)
    denominator = np.log10(diameter / path_length) + np.log10(count)
    return np.nan if denominator == 0.0 else float(np.log10(count) / denominator)


def _confirmed_structure(frame: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Create delayed, causal swing and break-of-structure features.

    A swing at ``t-lookback`` is confirmed only at ``t`` after observing the
    subsequent ``lookback`` candles. The delay prevents the classic mistake of
    labelling pivots with future data then pretending they were known instantly.
    """

    high, low, close = frame["high"], frame["low"], frame["close"]
    candidate_high, candidate_low = high.shift(lookback), low.shift(lookback)
    earlier_high = high.shift(lookback + 1).rolling(lookback, min_periods=lookback).max()
    earlier_low = low.shift(lookback + 1).rolling(lookback, min_periods=lookback).min()
    later_high = high.rolling(lookback, min_periods=lookback).max()
    later_low = low.rolling(lookback, min_periods=lookback).min()
    swing_high = candidate_high.where((candidate_high > earlier_high) & (candidate_high >= later_high))
    swing_low = candidate_low.where((candidate_low < earlier_low) & (candidate_low <= later_low))
    previous_high = swing_high.ffill().shift(1)
    previous_low = swing_low.ffill().shift(1)
    last_high, last_low = swing_high.ffill(), swing_low.ffill()
    break_up, break_down = (close > last_high).astype(float), (close < last_low).astype(float)
    previous_break_direction = np.where(break_up.shift(1).fillna(0.0) == 1.0, 1.0, -1.0)

    return pd.DataFrame(
        {
            "confirmed_swing_high": swing_high.notna().astype(float),
            "confirmed_swing_low": swing_low.notna().astype(float),
            "higher_high": (swing_high > previous_high).astype(float),
            "lower_low": (swing_low < previous_low).astype(float),
            "break_of_structure_up": break_up,
            "break_of_structure_down": break_down,
            "change_of_character_up": ((break_up == 1.0) & (previous_break_direction < 0.0)).astype(float),
            "change_of_character_down": ((break_down == 1.0) & (previous_break_direction > 0.0)).astype(float),
        },
        index=frame.index,
    )


class FeatureEngineer:
    """Generate a transparent, extensible set of numerical OHLCV features."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        """Store feature settings, using conservative daily-data defaults when absent."""

        self.config = config or FeatureConfig()

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return OHLCV data plus causal engineered features.

        Complexity is approximately O(n * (W + F*L)), where ``n`` is candles,
        ``W`` reflects rolling statistics, ``F`` engineered features, and ``L``
        requested lags. HMA and rolling distribution statistics are the costly
        components, so start with modest windows when working with minute data.
        """

        missing = set(RAW_OHLCV_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"Feature generation requires OHLCV columns: {sorted(missing)}")
        if not frame.index.is_monotonic_increasing:
            raise ValueError("Input must be sorted chronologically before feature generation.")

        result = frame.copy()
        open_, high, low, close, volume = (result[column] for column in RAW_OHLCV_COLUMNS)
        candle_range = (high - low).replace(0.0, np.nan)
        typical_price = (high + low + close) / 3.0
        returns = close.pct_change()
        log_returns = np.log(close).diff()

        # Price anatomy expresses the candle's shape independently of price level.
        result["return_1"] = returns
        result["log_return_1"] = log_returns
        result["candle_body"] = close - open_
        result["candle_body_pct"] = _safe_divide(close - open_, open_)
        result["upper_wick"] = high - pd.concat([open_, close], axis=1).max(axis=1)
        result["lower_wick"] = pd.concat([open_, close], axis=1).min(axis=1) - low
        result["candle_body_to_range"] = _safe_divide((close - open_).abs(), candle_range)
        result["close_position_in_range"] = _safe_divide(close - low, candle_range)
        result["gap_pct"] = _safe_divide(open_ - close.shift(1), close.shift(1))

        # Trend, momentum, volatility, and volume indicators use completed bar t only.
        result["ema_12"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
        result["ema_26"] = close.ewm(span=26, adjust=False, min_periods=26).mean()
        result["macd"] = result["ema_12"] - result["ema_26"]
        result["macd_signal"] = result["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
        result["macd_histogram"] = result["macd"] - result["macd_signal"]
        result["rsi_14"] = _rsi(close)
        result["adx_14"] = _adx(result)
        result["supertrend_direction"] = _supertrend(result)
        true_range = _true_range(result)
        result["atr_14"] = true_range.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()

        # OBV adds signed volume; its level is arbitrary, while changes contain information.
        direction = np.sign(close.diff()).fillna(0.0)
        result["obv"] = (direction * volume).cumsum()
        money_flow_multiplier = _safe_divide((2.0 * close - high - low), candle_range)
        result["cmf_20"] = _safe_divide(
            (money_flow_multiplier * volume).rolling(20, min_periods=20).sum(),
            volume.rolling(20, min_periods=20).sum(),
        )
        raw_money_flow = typical_price * volume
        positive_flow = raw_money_flow.where(typical_price.diff() > 0.0, 0.0)
        negative_flow = raw_money_flow.where(typical_price.diff() < 0.0, 0.0)
        money_ratio = _safe_divide(
            positive_flow.rolling(14, min_periods=14).sum(), negative_flow.rolling(14, min_periods=14).sum()
        )
        result["mfi_14"] = 100.0 - 100.0 / (1.0 + money_ratio)

        for window in self.config.rolling_windows:
            if window < 2:
                raise ValueError("All rolling windows must be at least two candles.")
            rolling_high = high.rolling(window, min_periods=window).max()
            rolling_low = low.rolling(window, min_periods=window).min()
            rolling_mean = close.rolling(window, min_periods=window).mean()
            rolling_std = close.rolling(window, min_periods=window).std(ddof=1)

            result[f"sma_{window}"] = rolling_mean
            result[f"ema_{window}"] = close.ewm(span=window, adjust=False, min_periods=window).mean()
            result[f"hma_{window}"] = _hull_moving_average(close, window)
            result[f"rolling_high_{window}"] = rolling_high
            result[f"rolling_low_{window}"] = rolling_low
            result[f"distance_to_high_{window}"] = _safe_divide(close - rolling_high, rolling_high)
            result[f"distance_to_low_{window}"] = _safe_divide(close - rolling_low, rolling_low)
            result[f"rolling_volatility_{window}"] = returns.rolling(window, min_periods=window).std(ddof=1)
            result[f"historical_volatility_{window}"] = (
                result[f"rolling_volatility_{window}"] * sqrt(self.config.annualization_periods)
            )
            result[f"zscore_{window}"] = _safe_divide(close - rolling_mean, rolling_std)
            result[f"rolling_skew_{window}"] = returns.rolling(window, min_periods=window).apply(
                lambda values: float(skew(values, bias=False, nan_policy="omit")), raw=True
            )
            result[f"rolling_kurtosis_{window}"] = returns.rolling(window, min_periods=window).apply(
                lambda values: float(kurtosis(values, bias=False, nan_policy="omit")), raw=True
            )
            result[f"entropy_{window}"] = returns.rolling(window, min_periods=window).apply(
                _rolling_entropy, raw=True
            )
            result[f"hurst_{window}"] = returns.rolling(window, min_periods=window).apply(
                _hurst_exponent, raw=True
            )
            result[f"fractal_dimension_{window}"] = close.rolling(window, min_periods=window).apply(
                _katz_fractal_dimension, raw=True
            )
            result[f"vwap_{window}"] = _safe_divide(
                (typical_price * volume).rolling(window, min_periods=window).sum(),
                volume.rolling(window, min_periods=window).sum(),
            )
            result[f"vwap_distance_{window}"] = _safe_divide(close - result[f"vwap_{window}"], result[f"vwap_{window}"])
            result[f"relative_volume_{window}"] = _safe_divide(volume, volume.rolling(window, min_periods=window).mean())
            result[f"stochastic_k_{window}"] = 100.0 * _safe_divide(close - rolling_low, rolling_high - rolling_low)
            result[f"roc_{window}"] = close.pct_change(window)
            mean_deviation = typical_price.rolling(window, min_periods=window).apply(
                lambda values: float(np.mean(np.abs(values - values.mean()))), raw=True
            )
            result[f"cci_{window}"] = _safe_divide(typical_price - typical_price.rolling(window).mean(), 0.015 * mean_deviation)
            result[f"williams_r_{window}"] = -100.0 * _safe_divide(rolling_high - close, rolling_high - rolling_low)
            result[f"bollinger_upper_{window}"] = rolling_mean + 2.0 * rolling_std
            result[f"bollinger_lower_{window}"] = rolling_mean - 2.0 * rolling_std
            result[f"bollinger_width_{window}"] = _safe_divide(4.0 * rolling_std, rolling_mean)

        if self.config.include_structure:
            result = result.join(_confirmed_structure(result))

        # Lags expose recent feature trajectories. Shift is causal: lag 1 at t is value t-1.
        engineered_columns = [column for column in result.columns if column not in RAW_OHLCV_COLUMNS]
        if any(lag < 1 for lag in self.config.lags):
            raise ValueError("Feature lags must be positive integers.")
        # Build all lagged columns at once; adding them one by one fragments the frame.
        lagged = [
            result[engineered_columns].shift(lag).add_suffix(f"_lag_{lag}") for lag in self.config.lags
        ]
        result = pd.concat([result, *lagged], axis=1)

        # Replacing infinities is safe; later code drops warm-up/missing rows chronologically.
        return result.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def feature_columns(frame: pd.DataFrame) -> list[str]:
        """Return numeric predictor columns while excluding raw prices and known targets.

        Raw price levels are omitted because they are non-stationary and can cause
        models to learn price scale rather than market state. Derived ratios and
        returns retain comparable information in a more stable form.
        """

        excluded = set(RAW_OHLCV_COLUMNS) | {"target_next_green", "target_next_return_pct"}
        return [
            column
            for column in frame.columns
            if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
        ]


# Module summary: FeatureEngineer creates price, trend, momentum, volatility, volume, structure, statistical, and lagged features without future leakage.
