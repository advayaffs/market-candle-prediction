"""Probability calibration on a chronologically later validation period."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV


def calibrate_prefit_classifier(
    classifier: BaseEstimator, features: pd.DataFrame, target: pd.Series, method: str = "sigmoid"
) -> CalibratedClassifierCV:
    """Calibrate an already fitted classifier using untouched later observations.

    ``sigmoid`` implements Platt scaling, fitting a logistic map from raw score to
    probability. ``isotonic`` is more flexible but can overfit small calibration
    samples. Never calibrate on the same samples used to fit the base classifier.
    """

    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("Calibration method must be 'sigmoid' (Platt) or 'isotonic'.")
    if len(features) < 30:
        raise ValueError("Calibration needs at least 30 chronological observations.")
    # ``cv='prefit'`` means fit only the calibrator; classifier has already seen train data.
    calibrator = CalibratedClassifierCV(estimator=classifier, method=method, cv="prefit")
    return calibrator.fit(features, target)


# Module summary: calibration converts scores into probabilities that better match observed long-run frequencies.
