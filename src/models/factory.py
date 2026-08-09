"""Factories for baseline, tree, boosting, neural-network, and blended models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


Task = Literal["classification", "regression"]


def _optional_model(package: str, model_name: str) -> Any:
    """Load one optional gradient-boosting implementation with an actionable error."""

    try:
        if package == "xgboost":
            import xgboost

            return xgboost
        if package == "lightgbm":
            import lightgbm

            return lightgbm
        if package == "catboost":
            import catboost

            return catboost
    except ImportError as error:
        raise ImportError(
            f"'{model_name}' requires optional package '{package}'. Run: pip install -e .[boosting]"
        ) from error
    raise ValueError(f"Unknown optional package: {package}")


def _scaled(estimator: BaseEstimator) -> Pipeline:
    """Wrap scale-sensitive estimators in a pipeline fitted only on training data.

    Scaling makes coefficient penalties and neural optimisation comparable across
    features. A Pipeline prevents a beginner mistake: fitting ``StandardScaler``
    on all data, which lets test-period feature distributions leak backwards.
    """

    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def build_classifier(name: str, random_state: int = 42, n_jobs: int = -1) -> BaseEstimator:
    """Construct one requested classifier with reproducible, conservative defaults.

    The factory does not fit models; cross-validation should choose hyperparameters
    within historical training data. Tree models capture interactions, while
    logistic regression remains a useful calibrated baseline.
    """

    name = name.lower()
    if name == "logistic_regression":
        return _scaled(LogisticRegression(max_iter=2_000, random_state=random_state))
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, n_jobs=n_jobs, random_state=random_state, class_weight="balanced"
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=2, random_state=random_state)
    if name == "neural_network":
        return _scaled(
            MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=random_state
            )
        )
    if name == "xgboost":
        xgb = _optional_model("xgboost", name)
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", n_jobs=n_jobs, random_state=random_state,
        )
    if name == "lightgbm":
        lgb = _optional_model("lightgbm", name)
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, subsample=0.8, colsample_bytree=0.8,
            n_jobs=n_jobs, random_state=random_state, verbosity=-1,
        )
    if name == "catboost":
        cat = _optional_model("catboost", name)
        return cat.CatBoostClassifier(
            iterations=300, depth=5, learning_rate=0.03, loss_function="Logloss", verbose=False,
            random_seed=random_state, thread_count=n_jobs,
        )
    supported = "logistic_regression, random_forest, gradient_boosting, neural_network, xgboost, lightgbm, catboost"
    raise ValueError(f"Unknown classifier '{name}'. Supported: {supported}")


def build_regressor(name: str, random_state: int = 42, n_jobs: int = -1) -> BaseEstimator:
    """Construct one requested next-return regressor with reproducible defaults."""

    name = name.lower()
    if name == "linear_regression":
        return _scaled(LinearRegression(n_jobs=n_jobs))
    if name == "ridge":
        return _scaled(Ridge(alpha=1.0, random_state=random_state))
    if name == "lasso":
        return _scaled(Lasso(alpha=1e-3, max_iter=10_000, random_state=random_state))
    if name == "elastic_net":
        return _scaled(ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=10_000, random_state=random_state))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, n_jobs=n_jobs, random_state=random_state)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=2, random_state=random_state)
    if name == "xgboost":
        xgb = _optional_model("xgboost", name)
        return xgb.XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            n_jobs=n_jobs, random_state=random_state, objective="reg:squarederror",
        )
    if name == "lightgbm":
        lgb = _optional_model("lightgbm", name)
        return lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=15, subsample=0.8, colsample_bytree=0.8,
            n_jobs=n_jobs, random_state=random_state, verbosity=-1,
        )
    if name == "catboost":
        cat = _optional_model("catboost", name)
        return cat.CatBoostRegressor(
            iterations=300, depth=5, learning_rate=0.03, loss_function="RMSE", verbose=False,
            random_seed=random_state, thread_count=n_jobs,
        )
    supported = "linear_regression, ridge, lasso, elastic_net, random_forest, gradient_boosting, xgboost, lightgbm, catboost"
    raise ValueError(f"Unknown regressor '{name}'. Supported: {supported}")


class BlendedClassifier(ClassifierMixin, BaseEstimator):
    """Average probabilities from independently fitted classifier clones.

    Soft blending reduces idiosyncratic model error when component models have
    genuinely diverse out-of-sample behaviour. It does not guarantee improvement,
    so blend weights belong in a walk-forward model-selection experiment.
    """

    def __init__(self, estimators: Sequence[BaseEstimator], weights: Sequence[float] | None = None) -> None:
        """Store unfitted estimators and optional non-negative blending weights."""

        self.estimators = estimators
        self.weights = weights

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "BlendedClassifier":
        """Clone and fit every component model on the same chronological train set."""

        if not self.estimators:
            raise ValueError("A blend needs at least one estimator.")
        self.estimators_ = [clone(estimator).fit(features, target) for estimator in self.estimators]
        self.classes_ = np.array([0, 1])
        self.weights_ = self._normalised_weights(len(self.estimators_))
        return self

    def _normalised_weights(self, count: int) -> np.ndarray:
        """Validate and normalise weights so probability averaging sums to one."""

        weights = np.ones(count, dtype=float) if self.weights is None else np.asarray(self.weights, dtype=float)
        if len(weights) != count or (weights < 0.0).any() or weights.sum() == 0.0:
            raise ValueError("Blend weights must be non-negative, non-zero, and match estimator count.")
        return weights / weights.sum()

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return the weighted average class-probability matrix."""

        probabilities = np.stack([estimator.predict_proba(features) for estimator in self.estimators_])
        return np.average(probabilities, axis=0, weights=self.weights_)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Classify green when blended green probability is at least one half."""

        return (self.predict_proba(features)[:, 1] >= 0.5).astype(int)


class BlendedRegressor(RegressorMixin, BaseEstimator):
    """Average several fitted regression forecasts with fixed non-negative weights."""

    def __init__(self, estimators: Sequence[BaseEstimator], weights: Sequence[float] | None = None) -> None:
        """Store unfitted regressors and optional blending weights."""

        self.estimators = estimators
        self.weights = weights

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "BlendedRegressor":
        """Clone and fit every component model without modifying caller estimators."""

        if not self.estimators:
            raise ValueError("A blend needs at least one estimator.")
        self.estimators_ = [clone(estimator).fit(features, target) for estimator in self.estimators]
        weights = np.ones(len(self.estimators_), dtype=float) if self.weights is None else np.asarray(self.weights, dtype=float)
        if len(weights) != len(self.estimators_) or (weights < 0.0).any() or weights.sum() == 0.0:
            raise ValueError("Blend weights must be non-negative, non-zero, and match estimator count.")
        self.weights_ = weights / weights.sum()
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return the weighted mean forecast from each component model."""

        predictions = np.stack([estimator.predict(features) for estimator in self.estimators_])
        return np.average(predictions, axis=0, weights=self.weights_)


def feature_importance(estimator: BaseEstimator, columns: list[str]) -> pd.DataFrame:
    """Extract a transparent native importance ranking when a model exposes one.

    Coefficient magnitude is only comparable after scaling, which the linear
    pipelines above provide. Tree impurity importance can favour high-cardinality
    variables; validate it with permutation importance before drawing conclusions.
    """

    fitted = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    if hasattr(fitted, "feature_importances_"):
        values = np.asarray(fitted.feature_importances_)
    elif hasattr(fitted, "coef_"):
        values = np.abs(np.asarray(fitted.coef_))
        if values.ndim > 1:
            values = values.mean(axis=0)
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": columns, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# Module summary: factories make model choice explicit, while simple blending supports empirical ensemble experiments.
