"""Command-line entry point for leakage-aware OHLCV model research."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.backtesting.engine import BacktestConfig, ProbabilityBacktester
from src.data.loader import OHLCVLoader
from src.features.engineering import FeatureConfig, FeatureEngineer
from src.features.targets import add_next_candle_targets
from src.inference.predictor import prediction_from_artifact
from src.training.trainer import CandleModelTrainer
from src.utils.config import load_artifact, load_config, save_artifact, set_reproducible_seed
from src.utils.reporting import build_experiment_report, write_experiment_report
from src.visualization.interactive import prediction_dashboard
from src.visualization.plots import (
    plot_classification_diagnostics,
    plot_equity_curve,
    plot_feature_importance,
    plot_regression_diagnostics,
    plot_rolling_metrics,
)


def _feature_engineer_from_config(config_path: str) -> FeatureEngineer:
    """Load YAML and construct the exact feature transformer specified by it."""

    config = load_config(config_path)
    settings = config.features
    return FeatureEngineer(
        FeatureConfig(
            rolling_windows=settings.rolling_windows,
            lags=settings.lags,
            annualization_periods=settings.annualization_periods,
            include_structure=settings.include_structure,
        )
    )


def train_command(args: argparse.Namespace) -> None:
    """Train, calibrate, evaluate, backtest, and save one reproducible experiment."""

    config = load_config(args.config)
    set_reproducible_seed(config.seed)
    loader = OHLCVLoader()
    raw = loader.from_csv(args.data, timestamp_column=args.timestamp_column)
    # Only resample when requested; callers must know the source data is lower frequency.
    if args.resample:
        raw = loader.resample(raw, args.resample)
    engineer = _feature_engineer_from_config(args.config)
    labelled = add_next_candle_targets(engineer.transform(raw))
    trainer = CandleModelTrainer(config.training, top_n_features=args.top_features)
    result = trainer.fit(labelled)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_artifact({"training_result": result, "feature_engineer": engineer, "config": config}, output / "model.joblib")
    result.test_predictions.to_csv(output / "test_predictions.csv")

    backtest = ProbabilityBacktester(
        BacktestConfig(
            probability_threshold=config.backtest.probability_threshold,
            transaction_cost_bps=config.backtest.transaction_cost_bps,
            periods_per_year=config.backtest.periods_per_year,
        )
    ).run(result.test_predictions)
    backtest.ledger.to_csv(output / "backtest_ledger.csv")
    write_experiment_report(build_experiment_report(result, backtest), output / "research_report.md")

    # Saved diagnostics make it easy to inspect the same untouched test observations later.
    plot_feature_importance(result.permutation_importance, output / "feature_importance.png")
    plot_classification_diagnostics(
        result.test_predictions["actual_green"].to_numpy(), result.test_predictions["probability_green"].to_numpy(), output / "classification.png"
    )
    plot_regression_diagnostics(result.test_predictions, output / "regression.png")
    plot_rolling_metrics(result.test_predictions, path=output / "rolling_metrics.png")
    plot_equity_curve(backtest.ledger, output / "equity_curve.png")
    prediction_dashboard(result.test_predictions, output / "prediction_dashboard.html")
    print("Classification test metrics:", result.classification_test_metrics)
    print("Regression test metrics:", result.regression_test_metrics)
    print("Backtest metrics:", backtest.metrics)
    print(f"Saved artifact and diagnostics to {output.resolve()}")


def predict_command(args: argparse.Namespace) -> None:
    """Load a fitted artifact and print one next-candle prediction from fresh OHLCV data."""

    artifact = load_artifact(args.artifact)
    raw = OHLCVLoader().from_csv(args.data, timestamp_column=args.timestamp_column)
    prediction = prediction_from_artifact(artifact, raw)
    print(prediction.as_text())


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface with explicit train and predict subcommands."""

    parser = argparse.ArgumentParser(description="Leakage-aware next-candle OHLCV research framework.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser("train", help="Train/evaluate models from an OHLCV CSV.")
    train.add_argument("--data", required=True, help="CSV containing timestamp, open, high, low, close, volume.")
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--output-dir", default="results/latest")
    train.add_argument("--timestamp-column", default="timestamp")
    train.add_argument("--resample", choices=["1m", "5m", "15m", "1h", "1d"])
    train.add_argument("--top-features", type=int, default=30)
    train.set_defaults(handler=train_command)
    predict = subcommands.add_parser("predict", help="Predict from a saved artifact and recent OHLCV CSV.")
    predict.add_argument("--artifact", required=True)
    predict.add_argument("--data", required=True)
    predict.add_argument("--timestamp-column", default="timestamp")
    predict.set_defaults(handler=predict_command)
    return parser


def main() -> None:
    """Parse command-line arguments, configure logging, and dispatch the selected action."""

    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.handler(args)


if __name__ == "__main__":
    # Guard keeps imports side-effect free, which matters for tests and notebooks.
    main()


# Module summary: the CLI provides a reproducible path from raw CSV to saved model, diagnostics, report, and one live-style forecast.
