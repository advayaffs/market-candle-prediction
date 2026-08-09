"""Minimal automatic Markdown report generation for a reproducible experiment."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from src.backtesting.engine import BacktestResult
    from src.training.trainer import TrainingResult


def _metric_table(metrics: dict[str, float]) -> str:
    """Render scalar metrics as a compact Markdown table with stable precision."""

    rows = ["| Metric | Value |", "|---|---:|"]
    for name, value in metrics.items():
        rows.append(f"| {name} | {value:.6f} |")
    return "\n".join(rows)


def _dataframe_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as Markdown without adding a third-party table dependency."""

    if frame.empty:
        return "No feature-importance values were available."
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    rows = [
        "| " + " | ".join(f"{value:.6f}" if isinstance(value, float) else str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def build_experiment_report(training: "TrainingResult", backtest: "BacktestResult | None" = None) -> str:
    """Build a Markdown report from final test diagnostics and optional backtest.

    The report intentionally frames results as one empirical sample. It does not
    claim that any historical fit will persist in future markets.
    """

    importance = _dataframe_table(training.permutation_importance.head(30))
    sections = [
        "# Next-Candle Research Report",
        "## Classification: final untouched test period",
        _metric_table(training.classification_test_metrics),
        "## Regression: final untouched test period",
        _metric_table(training.regression_test_metrics),
        "## Top 30 permutation importances (final test; interpret cautiously)",
        importance,
        "## Limitations",
        "- This is historical research, not a reliable market-prediction claim.",
        "- Costs are simplified and may materially understate live implementation costs.",
        "- Regime change can invalidate feature relationships and bootstrap intervals.",
    ]
    if backtest is not None:
        sections.extend(["## Threshold-strategy backtest", _metric_table(backtest.metrics)])
    return "\n\n".join(sections) + "\n"


def write_experiment_report(content: str, path: str | Path) -> Path:
    """Write a Markdown report, creating the requested report directory if necessary."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


# Module summary: reports collect the reproducible facts needed to assess an experiment without overstating them.
