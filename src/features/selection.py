"""Feature-screening methods applied only inside training folds.

Feature selection itself can leak information: calculating importance on the full
dataset lets test-period relationships influence the training feature set. Call
these functions on a training fold, then reuse the selected column names on its
validation/test fold.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance


TaskType = Literal["classification", "regression"]


def correlation_filter(features: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Keep one feature from each highly correlated group.

    Pearson correlation is O(p²n) for ``p`` features and ``n`` samples. The
    earlier column is retained deterministically; for production research, one
    may instead retain the member with higher in-fold predictive importance.
    """

    if not 0.0 < threshold < 1.0:
        raise ValueError("Correlation threshold must lie strictly between zero and one.")
    correlations = features.corr(numeric_only=True).abs()
    kept: list[str] = []
    for column in correlations.columns:
        # Only compare against already accepted columns to produce a stable subset.
        if all(correlations.loc[column, earlier] < threshold for earlier in kept):
            kept.append(column)
    return kept


def mutual_information_ranking(
    features: pd.DataFrame, target: pd.Series, task: TaskType, random_state: int = 42
) -> pd.DataFrame:
    """Rank features by non-linear dependence with a target.

    Mutual information is zero only under independence. Unlike correlation, it
    can detect non-linear associations, but estimates are noisy with few samples
    and must be computed strictly in sample.
    """

    if features.empty:
        raise ValueError("Cannot rank an empty feature matrix.")
    scorer = mutual_info_classif if task == "classification" else mutual_info_regression
    scores = scorer(features, target, random_state=random_state)
    return (
        pd.DataFrame({"feature": features.columns, "mutual_information": scores})
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )


def recursive_feature_elimination(
    estimator: object, features: pd.DataFrame, target: pd.Series, n_features: int = 30
) -> pd.DataFrame:
    """Select features through recursive feature elimination (RFE).

    RFE repeatedly fits an estimator, removes its weakest feature(s), then fits
    again. It can cost O(p) model fits, so it is expensive with many lagged
    features. The estimator must expose ``coef_`` or ``feature_importances_``.
    """

    if not 1 <= n_features <= features.shape[1]:
        raise ValueError("n_features must be between one and the number of columns.")
    selector = RFE(estimator=estimator, n_features_to_select=n_features, step=1)
    selector.fit(features, target)
    return (
        pd.DataFrame({"feature": features.columns, "selected": selector.support_, "ranking": selector.ranking_})
        .sort_values(["selected", "ranking"], ascending=[False, True])
        .reset_index(drop=True)
    )


def permutation_ranking(
    estimator: object,
    features: pd.DataFrame,
    target: pd.Series,
    scoring: str,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Measure out-of-sample importance by shuffling each feature.

    A feature is important when randomly permuting it degrades a fitted model's
    validation score. Complexity is approximately O(p * repeats) prediction
    passes. Use held-out data only—training-set permutation importances are rosy.
    """

    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    importance = permutation_importance(
        estimator, features, target, scoring=scoring, n_repeats=n_repeats, random_state=random_state
    )
    return (
        pd.DataFrame(
            {
                "feature": features.columns,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def shap_ranking(estimator: object, features: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    """Compute mean absolute SHAP rankings when the optional SHAP package exists.

    SHAP attributes model outputs to features relative to a background dataset.
    It is an explanation of the fitted model, not causal evidence that a feature
    moves markets. Sampling bounds the often high computational cost.
    """

    try:
        import shap  # Imported lazily so core installation does not require SHAP.
    except ImportError as error:
        raise ImportError("Install the 'research' extra to use SHAP explanations.") from error

    sample = features.iloc[:max_rows]
    explainer = shap.Explainer(estimator, sample)
    shap_values = explainer(sample)
    values = shap_values.values
    # Binary classifiers may expose an extra class dimension; average it as well.
    while values.ndim > 2:
        values = values.mean(axis=-1)
    return (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def top_features(ranking: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    """Return at most the requested top features from an already sorted ranking."""

    if n < 1:
        raise ValueError("n must be positive.")
    return ranking.head(n).copy()


# Module summary: use several in-fold screens, then compare their out-of-sample utility rather than trusting one ranking.
