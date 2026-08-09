"""Definition of strictly future targets for next-candle research."""

from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMNS = ("target_next_green", "target_next_return_pct")


def add_next_candle_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Append next-candle colour and return targets without altering features.

    ``target_next_green`` is one when candle ``t+1`` closes above its own open,
    zero when it closes below, and missing for a doji. ``target_next_return_pct``
    is ``100 * (close[t+1] / close[t] - 1)``: the return to a trader who enters
    at the present candle's close and exits at the next close.

    The final row is necessarily missing because its future is not known. Target
    columns must never be passed to the feature matrix; they exist only during
    supervised training/evaluation.
    """

    required = {"open", "close"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Target construction requires {sorted(required)}.")

    labelled = frame.copy()
    next_open = labelled["open"].shift(-1)
    next_close = labelled["close"].shift(-1)

    # A doji has neither the requested green nor red label, so exclude it from
    # the binary task instead of incorrectly treating it as a red candle.
    labelled["target_next_green"] = np.select(
        [next_close > next_open, next_close < next_open], [1.0, 0.0], default=np.nan
    )
    labelled["target_next_return_pct"] = 100.0 * (next_close / labelled["close"] - 1.0)
    return labelled


def supervised_rows(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Remove rows lacking a feature or target, never backfilling information.

    Dropping early warm-up rows and the final unknown target is conservative. A
    beginner mistake is ``bfill``: it fills a past feature with a future value,
    creating look-ahead bias and deceptively strong backtests.
    """

    required = list(feature_columns) + list(TARGET_COLUMNS)
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Frame lacks requested training columns: {sorted(missing)}")
    return frame.dropna(subset=required).copy()


# Module summary: targets encode future outcomes while preserving a clean separation from predictor inputs.
