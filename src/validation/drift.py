"""Feature-distribution drift diagnostics for train-versus-live research checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI between a reference and current feature distribution.

    PSI sums ``(current - reference) * log(current/reference)`` across bins.
    Rules of thumb (0.1/0.25) are heuristics, not statistical guarantees. Bins are
    derived from reference quantiles to make "expected" frequencies comparable.
    """

    expected = reference.dropna().to_numpy(dtype=float)
    observed = current.dropna().to_numpy(dtype=float)
    if len(expected) < bins or len(observed) < bins:
        return np.nan
    edges = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    expected_count, _ = np.histogram(expected, bins=edges)
    observed_count, _ = np.histogram(observed, bins=edges)
    # A small floor avoids log(0); it contributes minimally to non-empty bins.
    expected_pct = np.maximum(expected_count / len(expected), 1e-6)
    observed_pct = np.maximum(observed_count / len(observed), 1e-6)
    return float(np.sum((observed_pct - expected_pct) * np.log(observed_pct / expected_pct)))


def feature_drift_report(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Return PSI and Kolmogorov-Smirnov tests for shared numerical features.

    KS p-values test an idealised iid null and many features create multiple-
    testing issues, so use the report as an investigation trigger, not an automatic
    model-retraining decision.
    """

    shared = [column for column in reference.columns if column in current and pd.api.types.is_numeric_dtype(reference[column])]
    rows: list[dict[str, float | str]] = []
    for column in shared:
        expected, observed = reference[column].dropna(), current[column].dropna()
        if len(expected) < 2 or len(observed) < 2:
            continue
        statistic, p_value = ks_2samp(expected, observed)
        rows.append(
            {
                "feature": column,
                "psi": population_stability_index(expected, observed, bins=bins),
                "ks_statistic": float(statistic),
                "ks_pvalue": float(p_value),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)


# Module summary: drift checks compare present market regimes to the training distribution before trusting stale models.
