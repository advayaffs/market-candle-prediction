"""A transparent vectorised research backtester for probability-threshold signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    """Trading assumptions for a simple next-close strategy simulation."""

    probability_threshold: float = 0.55
    transaction_cost_bps: float = 5.0
    periods_per_year: int = 252


@dataclass
class BacktestResult:
    """Per-period strategy ledger and summary statistics from one backtest."""

    ledger: pd.DataFrame
    metrics: dict[str, float]


class ProbabilityBacktester:
    """Trade long/short only when calibrated class probability exceeds a threshold.

    The engine holds a position from a candle close to the next close, matching
    ``target_next_return_pct``. It is intentionally a research baseline—not an
    execution simulator: it omits spread dynamics, latency, funding, borrow costs,
    market impact, partial fills, and the feasibility of shorting the instrument.
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        """Store explicit cost, threshold, and annualisation assumptions."""

        self.config = config or BacktestConfig()
        if not 0.5 <= self.config.probability_threshold < 1.0:
            raise ValueError("Probability threshold must lie in [0.5, 1).")
        if self.config.transaction_cost_bps < 0.0 or self.config.periods_per_year < 1:
            raise ValueError("Costs must be non-negative and periods_per_year positive.")

    def run(self, predictions: pd.DataFrame) -> BacktestResult:
        """Backtest out-of-sample predictions with realised next-candle returns.

        Required columns are ``probability_green`` and ``actual_return_pct``.
        A switch from short to long has turnover two and therefore incurs two
        one-way transaction costs. Vectorisation makes ledger construction O(n).
        """

        required = {"probability_green", "actual_return_pct"}
        missing = required.difference(predictions.columns)
        if missing:
            raise ValueError(f"Backtest needs columns: {sorted(missing)}")
        ledger = predictions.loc[:, list(required)].copy()
        probability_green = ledger["probability_green"].clip(0.0, 1.0)
        probability_red = 1.0 - probability_green
        threshold = self.config.probability_threshold
        ledger["position"] = np.select(
            [probability_green > threshold, probability_red > threshold], [1.0, -1.0], default=0.0
        )
        # Return values are percent, so divide by 100 to construct simple decimal P&L.
        ledger["gross_return"] = ledger["position"] * ledger["actual_return_pct"] / 100.0
        ledger["turnover"] = ledger["position"].diff().abs().fillna(ledger["position"].abs())
        ledger["cost"] = ledger["turnover"] * self.config.transaction_cost_bps / 10_000.0
        ledger["net_return"] = ledger["gross_return"] - ledger["cost"]
        ledger["equity_curve"] = (1.0 + ledger["net_return"]).cumprod()
        ledger["drawdown"] = ledger["equity_curve"] / ledger["equity_curve"].cummax() - 1.0
        return BacktestResult(ledger=ledger, metrics=self._metrics(ledger))

    def _metrics(self, ledger: pd.DataFrame) -> dict[str, float]:
        """Calculate standard strategy metrics from the executable ledger.

        Sharpe/Sortino annualisation assumes independent equally spaced returns;
        that approximation is weaker for overlapping holding periods or strongly
        autocorrelated intraday strategies, so report the raw return series too.
        """

        returns = ledger["net_return"]
        traded = ledger.loc[ledger["position"] != 0.0, "net_return"]
        mean_return, volatility = returns.mean(), returns.std(ddof=1)
        sharpe = np.nan if volatility == 0.0 or np.isnan(volatility) else mean_return / volatility * np.sqrt(self.config.periods_per_year)
        downside = returns[returns < 0.0].std(ddof=1)
        sortino = np.nan if downside == 0.0 or np.isnan(downside) else mean_return / downside * np.sqrt(self.config.periods_per_year)
        gross_profit = traded[traded > 0.0].sum()
        gross_loss = -traded[traded < 0.0].sum()
        profit_factor = np.nan if gross_loss == 0.0 else gross_profit / gross_loss
        periods = max(1, len(ledger))
        ending_equity = float(ledger["equity_curve"].iloc[-1]) if periods else 1.0
        cagr = ending_equity ** (self.config.periods_per_year / periods) - 1.0
        return {
            "total_return_pct": float(100.0 * (ending_equity - 1.0)),
            "sharpe": float(sharpe),
            "sortino": float(sortino),
            "max_drawdown_pct": float(100.0 * ledger["drawdown"].min()),
            "win_rate": float((traded > 0.0).mean()) if len(traded) else np.nan,
            "profit_factor": float(profit_factor),
            "expectancy": float(traded.mean()) if len(traded) else np.nan,
            "average_trade": float(traded.mean()) if len(traded) else np.nan,
            "cagr": float(cagr),
            "trade_periods": float(len(traded)),
        }


# Module summary: the backtester converts validated out-of-sample probabilities into a cost-aware, auditable equity curve.
