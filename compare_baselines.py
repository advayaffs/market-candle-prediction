"""Compare a saved model's test predictions with naive forecasts.

Run: python compare_baselines.py results/nifty_daily/test_predictions.csv
The base rate comes from the test period itself, which flatters the baseline
slightly; even so it is the bar a useful model has to clear.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

path = sys.argv[1] if len(sys.argv) > 1 else "results/nifty_daily/test_predictions.csv"
t = pd.read_csv(path, index_col=0)
y = t["actual_green"].to_numpy()
p = t["probability_green"].to_numpy()
rate = y.mean()

rng = np.random.default_rng(0)
aucs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if 0 < y[i].sum() < len(i):
        aucs.append(roc_auc_score(y[i], p[i]))
lo, hi = np.percentile(aucs, [2.5, 97.5])

print(f"Test candles: {len(y)}, {t.index[0]} to {t.index[-1]}; green share {rate:.1%}")
print(f"{'Forecast':28} {'Accuracy':>9} {'Brier':>8}")
print(f"{'Model':28} {np.mean((p >= 0.5) == y):9.1%} {np.mean((p - y) ** 2):8.4f}")
print(f"{'Always the majority colour':28} {max(rate, 1 - rate):9.1%} {np.mean((rate - y) ** 2):8.4f}")
print(f"{'Coin flip (0.5)':28} {'50.0%':>9} {0.25:8.4f}")
print(f"Model ROC-AUC {roc_auc_score(y, p):.3f}, 95% bootstrap interval {lo:.3f} to {hi:.3f}")
