"""End-to-end chronological training for next-candle classification and regression."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.features.engineering import FeatureEngineer
from src.features.selection import correlation_filter, mutual_information_ranking, permutation_ranking
from src.features.targets import supervised_rows
from src.models.calibration import calibrate_prefit_classifier
from src.models.factory import build_classifier, build_regressor, feature_importance
from src.models.uncertainty import ResidualBootstrapInterval
from src.training.metrics import classification_metrics, regression_metrics
from src.utils.config import TrainingSettings
from src.validation.splits import ExpandingWindowSplitter, TemporalHoldout, chronological_holdout


LOGGER = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Fitted artifacts and genuinely out-of-sample diagnostics from one experiment."""

    classifier: Any
    regressor: Any
    calibrated_classifier: Any
    interval_model: ResidualBootstrapInterval
    feature_columns: list[str]
    split: TemporalHoldout
    classification_test_metrics: dict[str, float]
    regression_test_metrics: dict[str, float]
    feature_ranking: pd.DataFrame
    permutation_importance: pd.DataFrame
    test_predictions: pd.DataFrame


class CandleModelTrainer:
    """Fit separate probability and return models using an embargoed time split.

    Separation is deliberate: green/red candle colour and next-close return are
    related but not identical targets. A classifier optimises probability quality,
    while a regressor optimises conditional expected return.
    """

    def __init__(
        self, settings: TrainingSettings,
        top_n_features: int = 30,
        correlation_threshold: float = 0.95,
        n_jobs: int = -1,
    ) -> None:
        """Save immutable experimental choices used by :meth:`fit`.

        ``top_n_features`` is a regularisation choice, not a magic number. Test
        it by walk-forward validation; a top-30 screen is convenient for teaching
        and interpretation when the engineered set contains many correlated lags.
        """

        if top_n_features < 1 or not 0.0 < correlation_threshold < 1.0:
            raise ValueError("top_n_features must be positive and correlation_threshold in (0, 1).")
        self.settings = settings
        self.top_n_features = top_n_features
        self.correlation_threshold = correlation_threshold
        self.n_jobs = n_jobs

    def fit(self, labelled_features: pd.DataFrame) -> TrainingResult:
        """Fit models on past data, calibrate later, and evaluate once on final test data.

        The input must already contain causal features and next-candle targets.
        The final test period is touched only for reported diagnostics, never for
        selecting features, scaling, fitting, calibration, or interval residuals.
        """

        candidate_features = FeatureEngineer.feature_columns(labelled_features)
        dataset = supervised_rows(labelled_features, candidate_features)
        split = chronological_holdout(
            len(dataset),
            test_fraction=self.settings.test_fraction,
            calibration_fraction=self.settings.calibration_fraction,
            gap=1,
        )
        train, calibration, test = (dataset.iloc[split.train], dataset.iloc[split.calibration], dataset.iloc[split.test])
        train_features = train[candidate_features]

        # Both correlation and mutual information are fitted only on the earliest period.
        uncorrelated = correlation_filter(train_features, threshold=self.correlation_threshold)
        mi_ranking = mutual_information_ranking(
            train[uncorrelated], train["target_next_green"], task="classification", random_state=self.settings.random_state
        )
        selected = mi_ranking["feature"].head(min(self.top_n_features, len(mi_ranking))).tolist()
        if not selected:
            raise RuntimeError("Feature screen selected no predictors.")
        LOGGER.info("Selected %d/%d features using in-fold correlation and mutual information.", len(selected), len(candidate_features))

        classifier = build_classifier(self.settings.classifier, self.settings.random_state, self.n_jobs)
        regressor = build_regressor(self.settings.regressor, self.settings.random_state, self.n_jobs)
        classifier.fit(train[selected], train["target_next_green"].astype(int))
        regressor.fit(train[selected], train["target_next_return_pct"])

        # Calibration samples occur after base-model fitting and before the untouched test period.
        calibrated = self._fit_calibrator(classifier, calibration[selected], calibration["target_next_green"].astype(int))
        calibration_return_prediction = regressor.predict(calibration[selected])
        interval_model = ResidualBootstrapInterval().fit(
            calibration["target_next_return_pct"].to_numpy(), calibration_return_prediction
        )

        probability_green = calibrated.predict_proba(test[selected])[:, 1]
        predicted_return = regressor.predict(test[selected])
        lower, upper = interval_model.predict_interval(predicted_return)
        class_metrics = classification_metrics(test["target_next_green"].to_numpy(), probability_green)
        reg_metrics = regression_metrics(test["target_next_return_pct"].to_numpy(), predicted_return)
        native_ranking = feature_importance(classifier, selected)
        permutation = permutation_ranking(
            calibrated,
            test[selected],
            test["target_next_green"].astype(int),
            scoring="neg_brier_score",
            random_state=self.settings.random_state,
        )
        prediction_frame = pd.DataFrame(
            {
                "actual_green": test["target_next_green"],
                "probability_green": probability_green,
                "actual_return_pct": test["target_next_return_pct"],
                "predicted_return_pct": predicted_return,
                "return_interval_lower_pct": lower,
                "return_interval_upper_pct": upper,
            },
            index=test.index,
        )
        return TrainingResult(
            classifier=classifier,
            regressor=regressor,
            calibrated_classifier=calibrated,
            interval_model=interval_model,
            feature_columns=selected,
            split=split,
            classification_test_metrics=class_metrics,
            regression_test_metrics=reg_metrics,
            feature_ranking=native_ranking,
            permutation_importance=permutation,
            test_predictions=prediction_frame,
        )

    def _fit_calibrator(self, classifier: Any, features: pd.DataFrame, target: pd.Series) -> Any:
        """Fit Platt/isotonic calibration or safely retain raw probabilities.

        A calibration period with a single class cannot estimate a probability map.
        Returning the base model is more honest than fitting a broken calibrator;
        the log warning makes this diagnostic visible in an experiment report.
        """

        if target.nunique() < 2 or len(features) < 30:
            LOGGER.warning("Calibration skipped: need >=30 observations and both candle colours.")
            return classifier
        return calibrate_prefit_classifier(classifier, features, target, method=self.settings.calibration)

    def walk_forward_validation(
        self, labelled_features: pd.DataFrame, splitter: ExpandingWindowSplitter
    ) -> pd.DataFrame:
        """Refit a classifier and regressor across expanding windows and aggregate metrics.

        Feature screening repeats inside every training fold. This costs more than
        screening once, but is necessary because future-fold associations cannot
        be known at the time an earlier model would have been selected.
        """

        candidate_features = FeatureEngineer.feature_columns(labelled_features)
        dataset = supervised_rows(labelled_features, candidate_features)
        rows: list[dict[str, float]] = []
        for fold, (train_index, test_index) in enumerate(splitter.split(len(dataset))):
            train, test = dataset.iloc[train_index], dataset.iloc[test_index]
            kept = correlation_filter(train[candidate_features], self.correlation_threshold)
            ranking = mutual_information_ranking(
                train[kept], train["target_next_green"], "classification", self.settings.random_state
            )
            selected = ranking["feature"].head(min(self.top_n_features, len(ranking))).tolist()
            classifier = build_classifier(self.settings.classifier, self.settings.random_state + fold, self.n_jobs)
            regressor = build_regressor(self.settings.regressor, self.settings.random_state + fold, self.n_jobs)
            classifier.fit(train[selected], train["target_next_green"].astype(int))
            regressor.fit(train[selected], train["target_next_return_pct"])
            class_result = classification_metrics(
                test["target_next_green"].to_numpy(), classifier.predict_proba(test[selected])[:, 1]
            )
            reg_result = regression_metrics(test["target_next_return_pct"].to_numpy(), regressor.predict(test[selected]))
            rows.append({"fold": float(fold), **class_result, **reg_result, "n_features": float(len(selected))})
        if not rows:
            raise ValueError("The splitter produced no folds; reduce initial train size or test size.")
        return pd.DataFrame(rows)


# Module summary: trainer enforces chronology from feature selection through calibration, uncertainty estimation, and final metrics.
