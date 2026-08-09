"""Convert fitted artifacts and latest OHLCV data into an interpretable forecast."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.engineering import FeatureEngineer
from src.models.factory import feature_importance
from src.models.uncertainty import confidence_label
from src.training.trainer import TrainingResult


@dataclass(frozen=True)
class CandlePrediction:
    """One next-candle prediction with calibrated probability and return uncertainty."""

    timestamp: pd.Timestamp
    probability_green: float
    probability_red: float
    expected_return_pct: float
    interval_lower_pct: float
    interval_upper_pct: float
    prediction_confidence: str
    top_features: list[tuple[str, float]]

    def as_text(self) -> str:
        """Format the forecast in a concise human-readable research report."""

        feature_lines = "\n".join(
            f"{rank}. {name} ({score:.4f})" for rank, (name, score) in enumerate(self.top_features, start=1)
        ) or "No native feature importance is available for this model."
        return (
            "Predicted Next Candle\n\n"
            f"Green Probability: {100.0 * self.probability_green:.2f}%\n"
            f"Red Probability: {100.0 * self.probability_red:.2f}%\n"
            f"Expected Return: {self.expected_return_pct:+.3f}%\n"
            f"Confidence Interval: {self.interval_lower_pct:+.3f}% to {self.interval_upper_pct:+.3f}%\n"
            f"Prediction Confidence: {self.prediction_confidence}\n\n"
            "Top Features Influencing Prediction (global/native importance):\n"
            f"{feature_lines}"
        )


class CandlePredictor:
    """Run inference using exactly the feature definition used during training."""

    def __init__(self, training_result: TrainingResult, feature_engineer: FeatureEngineer) -> None:
        """Store fitted artifacts and the matching causal feature transformer."""

        self.training_result = training_result
        self.feature_engineer = feature_engineer

    def predict(self, ohlcv: pd.DataFrame) -> CandlePrediction:
        """Produce one forecast from the latest fully completed candle.

        The caller supplies history including the latest completed bar. The method
        does not create targets, because a production prediction must not rely on
        a future outcome. Missing warm-up values signal insufficient history.
        """

        featured = self.feature_engineer.transform(ohlcv)
        selected = self.training_result.feature_columns
        missing = set(selected).difference(featured.columns)
        if missing:
            raise ValueError(f"Feature definition does not match fitted model: {sorted(missing)}")
        latest = featured.iloc[[-1]][selected]
        if latest.isna().any().any():
            raise ValueError("Latest row has feature warm-up NaNs; provide more completed history.")

        probability_green = float(self.training_result.calibrated_classifier.predict_proba(latest)[0, 1])
        expected_return = float(self.training_result.regressor.predict(latest)[0])
        lower, upper = self.training_result.interval_model.predict_interval(np.array([expected_return]))
        half_width = float((upper[0] - lower[0]) / 2.0)
        reference_width = self.training_result.interval_model.half_width()
        importance = self._local_or_native_importance(latest).head(5)
        features = [(row.feature, float(row.importance)) for row in importance.itertuples(index=False)]
        return CandlePrediction(
            timestamp=pd.Timestamp(featured.index[-1]),
            probability_green=probability_green,
            probability_red=1.0 - probability_green,
            expected_return_pct=expected_return,
            interval_lower_pct=float(lower[0]),
            interval_upper_pct=float(upper[0]),
            prediction_confidence=confidence_label(probability_green, half_width, reference_width),
            top_features=features,
        )

    def _local_or_native_importance(self, latest: pd.DataFrame) -> pd.DataFrame:
        """Prefer local linear contributions, otherwise return fitted native importance.

        For a scaled linear classifier, each contribution is ``coefficient ×
        z-scored feature`` at this candle. Tree importances are global rather than
        local; SHAP can provide local tree explanations through the optional module.
        """

        classifier = self.training_result.classifier
        if isinstance(classifier, Pipeline) and hasattr(classifier.named_steps["model"], "coef_"):
            scaled = classifier.named_steps["scale"].transform(latest)
            coefficients = np.asarray(classifier.named_steps["model"].coef_).reshape(-1)
            return (
                pd.DataFrame(
                    {"feature": latest.columns, "importance": np.abs(scaled.reshape(-1) * coefficients)}
                )
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        return feature_importance(classifier, self.training_result.feature_columns)


def prediction_from_artifact(artifact: dict[str, Any], ohlcv: pd.DataFrame) -> CandlePrediction:
    """Convenience wrapper for artifacts saved by the command-line training flow."""

    if "training_result" not in artifact or "feature_engineer" not in artifact:
        raise ValueError("Artifact must contain 'training_result' and 'feature_engineer'.")
    return CandlePredictor(artifact["training_result"], artifact["feature_engineer"]).predict(ohlcv)


# Module summary: inference recomputes only causal current information and reports a probability, expected return, interval, and interpretable drivers.
