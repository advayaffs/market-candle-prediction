"""Optional Optuna hyperparameter search using time-series cross-validation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from src.models.factory import build_classifier, build_regressor
from src.validation.splits import time_series_splits


def optimise_gradient_boosting(
    features: pd.DataFrame,
    target: pd.Series,
    task: Literal["classification", "regression"],
    n_trials: int = 30,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Tune sklearn gradient boosting with expanding TimeSeriesSplit folds.

    Optuna samples depth, learning rate, and tree count, evaluates only later
    folds, then returns best parameters. It does *not* evaluate the final test
    period; keep that period outside this function to avoid model-selection bias.
    """

    try:
        import optuna
    except ImportError as error:
        raise ImportError("Install the 'research' extra to run Optuna optimisation.") from error
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")
    splitter = time_series_splits(n_splits=n_splits, gap=1)

    def objective(trial: "optuna.Trial") -> float:
        """Fit one parameter candidate across chronological folds and return mean score."""

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 4),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
        }
        scores: list[float] = []
        for train_index, validation_index in splitter.split(features):
            model = build_classifier("gradient_boosting", random_state) if task == "classification" else build_regressor("gradient_boosting", random_state)
            model.set_params(**params)
            model.fit(features.iloc[train_index], target.iloc[train_index])
            if task == "classification":
                actual = target.iloc[validation_index]
                if actual.nunique() == 2:
                    scores.append(float(roc_auc_score(actual, model.predict_proba(features.iloc[validation_index])[:, 1])))
            else:
                prediction = model.predict(features.iloc[validation_index])
                scores.append(float(-np.sqrt(mean_squared_error(target.iloc[validation_index], prediction))))
        return float(np.mean(scores)) if scores else -np.inf

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    return {name: float(value) for name, value in study.best_params.items()}


# Module summary: Optuna search is useful only when its chronological validation remains isolated from the final test period.
