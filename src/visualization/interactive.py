"""Interactive Plotly charts for exploring out-of-sample forecast behaviour."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def prediction_dashboard(predictions: pd.DataFrame, path: str | Path | None = None) -> go.Figure:
    """Create an interactive probability, return, and uncertainty dashboard.

    The table must contain the prediction columns produced by ``CandleModelTrainer``.
    Saving to HTML preserves hover/zoom interactions for a research report.
    """

    required = {
        "probability_green",
        "actual_green",
        "predicted_return_pct",
        "actual_return_pct",
        "return_interval_lower_pct",
        "return_interval_upper_pct",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction dashboard needs columns: {sorted(missing)}")
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Green Probability", "Next-Candle Return (%)"))
    figure.add_trace(go.Scatter(x=predictions.index, y=predictions["probability_green"], name="P(green)"), row=1, col=1)
    figure.add_trace(go.Scatter(x=predictions.index, y=predictions["actual_green"], name="Actual green", mode="markers"), row=1, col=1)
    figure.add_trace(go.Scatter(x=predictions.index, y=predictions["predicted_return_pct"], name="Predicted return"), row=2, col=1)
    figure.add_trace(go.Scatter(x=predictions.index, y=predictions["actual_return_pct"], name="Actual return"), row=2, col=1)
    figure.add_trace(
        go.Scatter(
            x=list(predictions.index) + list(predictions.index[::-1]),
            y=list(predictions["return_interval_upper_pct"]) + list(predictions["return_interval_lower_pct"][::-1]),
            fill="toself", fillcolor="rgba(38,109,211,0.18)", line={"color": "rgba(0,0,0,0)"},
            name="90% bootstrap interval",
        ),
        row=2,
        col=1,
    )
    figure.update_layout(template="plotly_white", height=700, title="Out-of-Sample Next-Candle Diagnostics")
    if path is not None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(destination, include_plotlyjs="cdn")
    return figure


# Module summary: Plotly output supports visual investigation of calibration, return forecasts, and changing uncertainty over time.
