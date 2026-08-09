"""Leakage-aware tools for empirical next-candle prediction research.

The modules are deliberately small and composable: raw OHLCV data is validated,
features and targets are built chronologically, models are fitted only on past
observations, and evaluation/backtesting consume out-of-sample predictions.
"""
