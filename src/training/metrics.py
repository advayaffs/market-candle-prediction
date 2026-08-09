"""Out-of-sample classification and regression metrics for candle forecasts."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(actual: np.ndarray, probability_green: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Calculate out-of-sample classification, ranking, and calibration metrics.

    ROC-AUC estimates ranking ability and Brier score estimates probability
    accuracy. Accuracy alone is insufficient, especially with imbalanced candle
    colours or a strategy that trades only above a high probability threshold.
    """

    y_true = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probability_green, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
    }
    # A tiny test segment may contain one class, in which case ROC-AUC is undefined.
    metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else np.nan
    return metrics


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate magnitude, direction, and association metrics for percent returns.

    MAPE is unstable near zero, which is common for candle returns, so it is
    reported with a small denominator floor and should never be used alone.
    Directional accuracy answers a different question than RMSE: whether signs
    match even if return magnitudes are poorly estimated.
    """

    y_true = np.asarray(actual, dtype=float)
    forecasts = np.asarray(predicted, dtype=float)
    direction_match = np.sign(y_true) == np.sign(forecasts)
    denominator = np.maximum(np.abs(y_true), 1e-6)
    correlation = np.corrcoef(y_true, forecasts)[0, 1] if np.std(y_true) and np.std(forecasts) else np.nan
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, forecasts))),
        "mae": float(mean_absolute_error(y_true, forecasts)),
        "r2": float(r2_score(y_true, forecasts)),
        "mape_pct": float(100.0 * np.mean(np.abs((y_true - forecasts) / denominator))),
        "directional_accuracy": float(np.mean(direction_match)),
        "hit_rate": float(np.mean(direction_match)),
        "correlation": float(correlation),
    }


# Module summary: compare probability quality, return magnitude, and directional usefulness on data the model never fitted.
