"""Professional static visual diagnostics for out-of-sample research results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def _finish(figure: plt.Figure, path: str | Path | None) -> plt.Figure:
    """Tighten layout and optionally save a figure without opening a GUI window."""

    figure.tight_layout()
    if path is not None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=160, bbox_inches="tight")
    return figure


def plot_feature_importance(ranking: pd.DataFrame, path: str | Path | None = None, top_n: int = 30) -> plt.Figure:
    """Plot the top native/permutation/SHAP importance table as a horizontal bar chart."""

    value_column = next((name for name in ("importance", "importance_mean", "mean_abs_shap", "mutual_information") if name in ranking), None)
    if value_column is None or "feature" not in ranking:
        raise ValueError("Ranking needs 'feature' and an importance-like numeric column.")
    subset = ranking.head(top_n).sort_values(value_column)
    figure, axis = plt.subplots(figsize=(9, max(4, 0.28 * len(subset))))
    axis.barh(subset["feature"], subset[value_column], color="#266DD3")
    axis.set(title="Top Feature Importance", xlabel=value_column.replace("_", " "))
    return _finish(figure, path)


def plot_classification_diagnostics(
    actual: np.ndarray, probability_green: np.ndarray, path: str | Path | None = None
) -> plt.Figure:
    """Plot confusion matrix, ROC curve, PR curve, and calibration curve together."""

    y_true = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probability_green, dtype=float)
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    ConfusionMatrixDisplay.from_predictions(y_true, probabilities >= 0.5, ax=axes[0, 0], colorbar=False)
    axes[0, 0].set_title("Confusion Matrix")
    if len(np.unique(y_true)) == 2:
        RocCurveDisplay.from_predictions(y_true, probabilities, ax=axes[0, 1])
        PrecisionRecallDisplay.from_predictions(y_true, probabilities, ax=axes[1, 0])
    else:
        axes[0, 1].text(0.5, 0.5, "ROC undefined: one class", ha="center")
        axes[1, 0].text(0.5, 0.5, "PR curve undefined: one class", ha="center")
    observed, predicted = calibration_curve(y_true, probabilities, n_bins=min(10, len(y_true)), strategy="quantile")
    axes[1, 1].plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    axes[1, 1].plot(predicted, observed, "o-", label="Model")
    axes[1, 1].set(title="Calibration Curve", xlabel="Mean predicted probability", ylabel="Observed green frequency")
    axes[1, 1].legend()
    return _finish(figure, path)


def plot_regression_diagnostics(predictions: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """Plot prediction-vs-actual and residuals for next-candle return forecasts."""

    required = {"actual_return_pct", "predicted_return_pct"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Predictions require columns {sorted(required)}.")
    actual, predicted = predictions["actual_return_pct"], predictions["predicted_return_pct"]
    residuals = actual - predicted
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axes[0].scatter(actual, predicted, alpha=0.65)
    axes[0].plot(limits, limits, "--", color="black")
    axes[0].set(title="Prediction vs Actual", xlabel="Actual return (%)", ylabel="Predicted return (%)")
    axes[1].scatter(predicted, residuals, alpha=0.65)
    axes[1].axhline(0.0, linestyle="--", color="black")
    axes[1].set(title="Residuals", xlabel="Predicted return (%)", ylabel="Actual - predicted (%)")
    return _finish(figure, path)


def plot_rolling_metrics(predictions: pd.DataFrame, window: int = 50, path: str | Path | None = None) -> plt.Figure:
    """Plot rolling probability accuracy and return RMSE to reveal regime instability."""

    required = {"actual_green", "probability_green", "actual_return_pct", "predicted_return_pct"}
    if not required.issubset(predictions.columns) or window < 2:
        raise ValueError("Provide required prediction columns and a rolling window of at least two.")
    accuracy = ((predictions["probability_green"] >= 0.5).astype(int) == predictions["actual_green"]).rolling(window).mean()
    rmse = ((predictions["actual_return_pct"] - predictions["predicted_return_pct"]) ** 2).rolling(window).mean() ** 0.5
    figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(accuracy, label=f"{window}-bar accuracy")
    axes[0].axhline(0.5, linestyle="--", color="grey")
    axes[0].legend()
    axes[1].plot(rmse, color="#D64045", label=f"{window}-bar RMSE")
    axes[1].legend()
    axes[1].set_xlabel("Timestamp")
    return _finish(figure, path)


def plot_equity_curve(ledger: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """Plot the compounded strategy equity curve and its drawdown."""

    if not {"equity_curve", "drawdown"}.issubset(ledger.columns):
        raise ValueError("Ledger must contain equity_curve and drawdown.")
    figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(ledger["equity_curve"], color="#266DD3")
    axes[0].set(title="Equity Curve", ylabel="Equity")
    axes[1].fill_between(ledger.index, ledger["drawdown"], 0.0, color="#D64045", alpha=0.45)
    axes[1].set(title="Drawdown", ylabel="Drawdown", xlabel="Timestamp")
    return _finish(figure, path)


# Module summary: plots are diagnostics for testing assumptions and stability, not marketing graphics for a strategy.
