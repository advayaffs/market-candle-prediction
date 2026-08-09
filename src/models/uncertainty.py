"""Residual-bootstrap prediction intervals and human-readable uncertainty labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ResidualBootstrapInterval:
    """Empirical residual bootstrap for a next-return point forecast.

    The method assumes future residuals are exchangeable with past out-of-sample
    residuals. Financial residuals often cluster in volatility, so this is a
    baseline interval—not a guaranteed coverage statement in regime changes.
    """

    residuals: np.ndarray | None = None

    def fit(self, actual: np.ndarray, predicted: np.ndarray) -> "ResidualBootstrapInterval":
        """Store finite held-out residuals defined as actual return minus forecast."""

        residuals = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
        self.residuals = residuals[np.isfinite(residuals)]
        if len(self.residuals) < 20:
            raise ValueError("At least 20 finite held-out residuals are needed for bootstrap intervals.")
        return self

    def predict_interval(
        self, predicted: np.ndarray, alpha: float = 0.10, n_simulations: int = 2_000, random_state: int = 42
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate forecast-plus-residual outcomes and return a two-sided interval.

        For each forecast, sampled historical residuals approximate the unknown
        error distribution. Runtime and memory are O(n * n_simulations), so use a
        moderate count for bulk backtests and more only for a final forecast.
        """

        if self.residuals is None:
            raise RuntimeError("Call fit on held-out residuals before predicting intervals.")
        if not 0.0 < alpha < 1.0 or n_simulations < 100:
            raise ValueError("alpha must be in (0, 1) and n_simulations at least 100.")
        forecasts = np.asarray(predicted, dtype=float)
        generator = np.random.default_rng(random_state)
        sampled = generator.choice(self.residuals, size=(len(forecasts), n_simulations), replace=True)
        scenarios = forecasts[:, None] + sampled
        return (
            np.quantile(scenarios, alpha / 2.0, axis=1),
            np.quantile(scenarios, 1.0 - alpha / 2.0, axis=1),
        )

    def half_width(self, alpha: float = 0.10) -> float:
        """Return the historical residual half-width as a scalar uncertainty proxy."""

        if self.residuals is None:
            raise RuntimeError("Call fit before requesting uncertainty.")
        return float((np.quantile(self.residuals, 1.0 - alpha / 2.0) - np.quantile(self.residuals, alpha / 2.0)) / 2.0)


def confidence_label(probability_green: float, interval_half_width: float, reference_half_width: float) -> str:
    """Map probability separation and return uncertainty to Low/Medium/High.

    Confidence describes model decisiveness, not the likelihood of profit. A
    forecast near 50% or an unusually wide interval is labelled low confidence.
    """

    separation = abs(probability_green - 0.5)
    if separation >= 0.20 and interval_half_width <= reference_half_width:
        return "High"
    if separation >= 0.08 and interval_half_width <= 1.5 * reference_half_width:
        return "Medium"
    return "Low"


# Module summary: bootstrap intervals express empirical forecast error rather than pretending point predictions are certain.
